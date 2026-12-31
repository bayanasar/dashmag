//! The member program, run as the host runs it: a process of its own with `MAG_START` naming its
//! start file, ended by SIGTERM. A member is run first against a stand-in coordinator, which takes
//! its control channel and records what it says, or fails to answer as a test needs; then against
//! the program itself as coordinator, whose ledger the tests read and replay; and last, the
//! coordinator's door, asked by `mag-mar door` as a process of its own.
//!
//! In a build without a backend feature, whose members offer every device listed for them: the
//! pool here gives the server two. A member built for a backend runs on one device of it, and
//! refuses this pool as it starts; how it starts is `tests/backend.rs`.

#![cfg(all(
    unix,
    not(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))
))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{
    Announced, Arrangement, Asks, Backend, CONTROL, Change, Control, Description, DeviceId,
    DeviceKind, DoorAnswer, DoorRefusal, Dtype, Event, Fetch, Holding, InputItems, Ledger, Member,
    Offer, PROBE, Peer, Place, Record, Refused, Removal, Start, Taken, Tolerance, Trust,
};
use mag_mar::issue::Authority;
use mag_mar::{Channel, ChannelEnd, Credentials, Link, LinkError, Receiver, Sender, TlsLink};

/// What a test that speaks for a member hears on a channel from the coordinator, past each
/// `Control::Alive`, which the coordinator says on a quiet control channel on a thread of its own.
trait Hears {
    /// The next word that is not `Alive`.
    fn word(&mut self) -> Result<Control, LinkError>;
    /// The next message that is not `Alive`.
    fn frame(&mut self) -> Result<mag_mar::Incoming, LinkError>;
}

impl<R: Receiver> Hears for R {
    fn word(&mut self) -> Result<Control, LinkError> {
        loop {
            match self.recv_word::<Control>()? {
                Control::Alive => {}
                word => return Ok(word),
            }
        }
    }

    fn frame(&mut self) -> Result<mag_mar::Incoming, LinkError> {
        loop {
            let incoming = self.recv()?;
            if incoming.header != b"\"alive\"" || incoming.body != 0 {
                return Ok(incoming);
            }
        }
    }
}

/// The members' time to give their devices back, in seconds, in the tests of that time, or of a
/// member's grace, which is then the least, 5 s ([`brief`]).
const GIVE_BACK: f64 = 2.0;

/// The members' time in every other test: one that no load on the machine reaches. An end of a
/// control channel takes the other for cut off once it has heard nothing for half the grace, and
/// a member that leaves goes without the coordinator's answer once its time is up: both right,
/// and within [`GIVE_BACK`] a machine that holds a program, or the test that speaks for a member,
/// still for 2 s or so makes them, and the test sees that ending and not its own.
const PATIENT: f64 = 60.0;

/// How long a test waits for what must come before it says that it never did. It is no claim
/// about time: the machine the tests run on may hold a program still for seconds, on the CPU or
/// in a sync, so a test that says when something comes asks the ledger or the programs' own
/// words, or holds the step before it. It is longer than every limit the programs keep
/// themselves, the longest the door's 60 s, so that one that gives up says so first.
const HUNG: Duration = Duration::from_secs(120);

/// A pool's files in a directory of their own: the authority, and each member's certificate and
/// key, the key readable by its owner alone.
struct Pool {
    dir: PathBuf,
    authority: Authority,
}

impl Pool {
    fn new(test: &str) -> Pool {
        // Short: the door's socket is in it, whose path holds at most 97 bytes on macOS, and its
        // directory of temporary files takes 49 of them.
        let dir = std::env::temp_dir().join(format!("mag-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Pool {
            dir,
            authority: Authority::new(1).unwrap(),
        }
    }

    /// Issues `member` a certificate, and writes it and its key; their paths.
    fn issue(&self, member: &str, key_mode: u32) -> (String, String) {
        let issued = self.authority.issue(member, 1).unwrap();
        let (cert, key) = (
            self.dir.join(format!("{member}.pem")),
            self.dir.join(format!("{member}.key")),
        );
        std::fs::write(&cert, &issued.certificate).unwrap();
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, key_mode);
        let mut file = options.open(&key).unwrap();
        file.write_all(issued.key.as_bytes()).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(key_mode))
            .unwrap();
        let path = |p: &Path| p.to_str().unwrap().to_string();
        (path(&cert), path(&key))
    }

    fn credentials(&self, member: &str) -> Credentials {
        let issued = self.authority.issue(member, 1).unwrap();
        Credentials::from_pem(
            member,
            self.authority.certificate(),
            &issued.certificate,
            &issued.key,
        )
        .unwrap()
    }

    /// Writes `member`'s start file: it answers at `listen` if given, and dials the coordinator,
    /// `workstation`, at `coordinator` if given. Its path.
    fn start(&self, member: &str, listen: Option<&str>, coordinator: Option<&str>) -> PathBuf {
        self.start_in(member, listen, coordinator, description())
    }

    /// The same, with `pool` as the start file's pool.
    fn start_in(
        &self,
        member: &str,
        listen: Option<&str>,
        coordinator: Option<&str>,
        pool: Description,
    ) -> PathBuf {
        let (certificate_file, key_file) = self.issue(member, 0o600);
        self.start_with(
            member,
            listen,
            coordinator,
            pool,
            certificate_file,
            key_file,
        )
    }

    fn start_with(
        &self,
        member: &str,
        listen: Option<&str>,
        coordinator: Option<&str>,
        pool: Description,
        certificate_file: String,
        key_file: String,
    ) -> PathBuf {
        let peers = pool
            .members
            .iter()
            .map(|m| m.name.as_str())
            .filter(|m| *m != member)
            .map(|m| Peer {
                member: m.into(),
                address: (m == "workstation").then(|| coordinator.unwrap().into()),
            })
            .collect();
        let start = Start {
            member: member.into(),
            listen: listen.map(String::from),
            pool,
            authority: self.authority.certificate().into(),
            peers,
            coordinator: "workstation".into(),
            ledger: self.dir.join("ledger.jsonl").to_str().unwrap().into(),
            door: self.dir.join("door.sock").to_str().unwrap().into(),
            idle_seconds: 900.0,
            certificate_file,
            key_file,
            state_directory: None,
        };
        let path = self.dir.join(format!("{member}.json"));
        std::fs::write(&path, start.to_json()).unwrap();
        // What the member reads is what its reader takes.
        Start::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
        path
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn member(name: &str, trust: Trust, give_back_seconds: f64) -> Member {
    Member {
        name: name.into(),
        trust,
        give_back_seconds,
        units: None,
        fetch_bytes_per_second: None,
    }
}

/// The member as its program says it is when it joins: with the units it carries.
fn reported(name: &str, trust: Trust, give_back_seconds: f64) -> Member {
    Member {
        units: Some(mag_mar::unit::Registry::builtin().carried()),
        ..member(name, trust, give_back_seconds)
    }
}

fn offer(member: &str, index: u32, memory_bytes: u64) -> Offer {
    Offer {
        device: DeviceId {
            member: member.into(),
            index,
        },
        backend: Backend::Flex,
        memory_bytes,
        tolerances: vec![Tolerance::Exact],
        dtypes: vec![Dtype::F32],
        costs: vec![],
    }
}

/// The pool: the coordinator, and two members that give back within [`PATIENT`], each offering
/// its CPU, and the server a second device.
fn description() -> Description {
    Description {
        at: 0.0,
        members: vec![
            member("workstation", Trust::Owner, 30.0),
            member("server", Trust::Owner, PATIENT),
            member("laptop", Trust::Site, PATIENT),
        ],
        offers: vec![
            offer("workstation", 0, 8 << 30),
            offer("server", 0, 16 << 30),
            offer("server", 1, 24 << 30),
            offer("laptop", 0, 4 << 30),
        ],
        jobs: vec![],
        formats: vec![],
    }
}

/// The same pool with members that give back within [`GIVE_BACK`], for the tests of that time,
/// and of the least grace, which it leaves them ([`mag_mar::coordinator::LEAST_GRACE`]).
fn brief() -> Description {
    let mut pool = description();
    for member in &mut pool.members {
        if member.name != "workstation" {
            member.give_back_seconds = GIVE_BACK;
        }
    }
    pool
}

/// An address on loopback at a port below the system's ephemeral ports, free when chosen, and
/// never given twice in this process. A coordinator stopped and started again binds it again: no
/// connection's own port and no bind of port 0 can take it meanwhile, as they can a port from
/// that range under load, and no other test here is given it. (Before ports were kept, two tests
/// running at once could each find one port free in turn, and the second coordinator found it
/// taken: `Address already in use`, once in 30 runs of the suite in the CI image.)
///
/// A port is found free by binding a socket to it that does not listen, with `SO_REUSEADDR`, as
/// the program's listener has: that bind fails while anything listens there, and on Linux does
/// not keep the program from binding it after. A listener, as the probe was, did: a program
/// another test starts holds a copy of it from its fork until it runs what it starts, and the
/// coordinator, started meanwhile, found its port taken, once in 30 runs again.
fn steady_address() -> String {
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static GIVEN: Mutex<BTreeSet<u16>> = Mutex::new(BTreeSet::new());
    // Linux's range begins at 32768 by default, macOS's at 49152.
    let low: u16 = std::fs::read_to_string("/proc/sys/net/ipv4/ip_local_port_range")
        .ok()
        .and_then(|r| r.split_whitespace().next()?.parse().ok())
        .unwrap_or(32768);
    const SPAN: u16 = 10_000;
    assert!(low > SPAN + 1024, "ephemeral ports begin at {low}");
    // A place of this process's own and this call's to begin from, so that copies of these
    // tests run at once seldom try the same ports: the process id, the call, and the clock.
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    let seed = u64::from(std::process::id()) * 7919
        + CALLS.fetch_add(1, Ordering::Relaxed) * 104_729
        + clock;
    let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    let port = (0..u64::from(SPAN))
        .map(|i| low - SPAN + ((seed + i) % u64::from(SPAN)) as u16)
        .filter(|port| !given.contains(port))
        .find(|&port| {
            let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None);
            socket.is_ok_and(|socket| {
                socket.set_reuse_address(true).is_ok()
                    && socket
                        .bind(&SocketAddr::from(([127, 0, 0, 1], port)).into())
                        .is_ok()
            })
        })
        .expect("no free port below the ephemeral ones");
    given.insert(port);
    format!("127.0.0.1:{port}")
}

/// The member program, running, its standard error read a line at a time. Killed if dropped
/// still running.
struct Program {
    child: Child,
    lines: mpsc::Receiver<String>,
    said: Vec<String>,
}

impl Program {
    fn start(start: Option<&Path>) -> Program {
        Program::spawn(Program::command(start))
    }

    fn command(start: Option<&Path>) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mag-mar"));
        command.env_remove("MAG_START");
        if let Some(start) = start {
            command.env("MAG_START", start);
        }
        command
    }

    fn spawn(mut command: Command) -> Program {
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

    /// Its exit status, once it ends by itself within `limit`; killed, and the test failed, if
    /// it has not.
    fn ends_within(&mut self, limit: Duration) -> ExitStatus {
        self.exits(limit).0
    }

    /// Sends SIGTERM, and waits for the program to exit, failing it after `limit`: its status,
    /// and the time from the signal to its exit.
    fn terminate(&mut self, limit: Duration) -> (ExitStatus, Duration) {
        self.notice();
        self.exits(limit)
    }

    /// Sends SIGTERM, and does not wait.
    fn notice(&self) {
        // SAFETY: kill(2) on the child this test started and has not waited for.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
    }

    /// Waits for the program to exit, failing it after `limit`: its status, and the time it took.
    fn exits(&mut self, limit: Duration) -> (ExitStatus, Duration) {
        let sent = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                let took = sent.elapsed();
                self.said.extend(self.lines.try_iter());
                // The rest of its lines, once its standard error has closed.
                while let Ok(line) = self.lines.recv_timeout(Duration::from_secs(1)) {
                    self.said.push(line);
                }
                return (status, took);
            }
            if sent.elapsed() > limit {
                let _ = self.child.kill();
                panic!(
                    "still running {limit:?} after SIGTERM, or after it was to end; it said {:#?}",
                    self.said
                );
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn said(&self, what: &str) -> bool {
        self.said.iter().any(|l| l.contains(what))
    }

    /// Whether it says a line that holds `what` within `limit`, or has said one: the lines it
    /// says meanwhile are kept, as [`Program::says`] keeps them.
    fn says_within(&mut self, what: &str, limit: Duration) -> bool {
        let until = Instant::now() + limit;
        if self.said(what) {
            return true;
        }
        loop {
            let left = until.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    let found = line.contains(what);
                    self.said.push(line);
                    if found {
                        return true;
                    }
                }
                Err(_) => return false,
            }
        }
    }

    /// Waits until it has said a line that holds `what` `times` times.
    fn says_times(&mut self, what: &str, times: usize) {
        let limit = Instant::now() + HUNG;
        while self.said.iter().filter(|l| l.contains(what)).count() < times {
            let left = limit.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => self.said.push(line),
                Err(_) => panic!("not {times} lines with `{what}`; it said {:#?}", self.said),
            }
        }
    }
}

impl Drop for Program {
    /// Kills it; in a test that failed, then says every line it said, so that a failure shows
    /// what each program did and not only the one whose line was awaited.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if thread::panicking() {
            // Killed, its stderr ends, and the thread reading it lets go of the channel.
            while let Ok(line) = self.lines.recv_timeout(Duration::from_secs(1)) {
                self.said.push(line);
            }
            for line in &self.said {
                eprintln!("  said: {line}");
            }
        }
    }
}

/// What the stand-in coordinator does once the member says it leaves.
#[derive(Clone, Copy, PartialEq)]
enum AfterLeave {
    /// Closes its way of the control channel: the leaving is recorded.
    Answer,
    /// Nothing more: it holds the channel open and says nothing, as a coordinator that stopped
    /// answering does.
    Stall,
}

/// What the stand-in coordinator saw on the control channel.
#[derive(Debug)]
enum Seen {
    /// The channel opened: who opened it, and for which job.
    Opened {
        member: String,
        job: String,
    },
    Word(Control),
}

/// Takes the probe channel a member's program opens to a stand-in coordinator at `link` once,
/// before its first join and after its control channel opened, from one of `from`, and closes it
/// unanswered: the program then joins stating no fetch rate. A stand-in that left it waiting would
/// hold the first join for the channel's opening time.
fn refuse_probe(link: &TlsLink, from: &[&str]) {
    let probe = link.accept(from).unwrap();
    assert_eq!(probe.job(), PROBE, "not a probe channel");
    probe.close().unwrap();
}

/// A stand-in for the coordinator's program: `workstation`, answering on loopback, which takes
/// one control channel from one of `from`, refuses the probe channel after it
/// ([`refuse_probe`]), reports each word on the control channel, and answers a join with
/// `Joined`. Its address, and what it saw. It says nothing while it has nothing to say, as no
/// stand-in coordinator here does, so it tells the member [`PATIENT`]: half that time without a
/// word, not half the least grace, is what the member would take for a cut.
fn stand_in(
    pool: &Pool,
    from: &'static [&'static str],
    after: AfterLeave,
) -> (String, mpsc::Receiver<Seen>) {
    let link = TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap();
    let address = link.local_addr().unwrap().to_string();
    let (tx, seen) = mpsc::channel();
    thread::spawn(move || {
        let mut channel = link.accept(from).unwrap();
        refuse_probe(&link, from);
        let _ = tx.send(Seen::Opened {
            member: channel.peer().member.clone(),
            job: channel.job().into(),
        });
        loop {
            let Ok(word) = channel.word() else {
                return;
            };
            let (join, leave) = (matches!(word, Control::Join { .. }), word == Control::Leave);
            let _ = tx.send(Seen::Word(word));
            if join
                && channel
                    .send_word(&Control::Joined {
                        give_back_seconds: PATIENT,
                    })
                    .is_err()
            {
                return;
            }
            if leave {
                break;
            }
        }
        match after {
            AfterLeave::Answer => channel.close().unwrap(),
            AfterLeave::Stall => {
                // Held, unanswered, until the test ends.
                thread::sleep(HUNG);
                drop(channel);
            }
        }
        drop(link);
    });
    (address, seen)
}

/// Whether a member said it left, either way that is right: the coordinator recorded its leave,
/// or its deadline came first, which under load it can.
fn left(member: &Program) -> bool {
    member.said("left: the coordinator recorded it") || member.said("at its deadline")
}

fn next(seen: &mpsc::Receiver<Seen>) -> Seen {
    seen.recv_timeout(HUNG)
        .expect("the stand-in coordinator saw nothing more")
}

/// The members' time to give their devices back.
fn limit() -> Duration {
    Duration::from_secs_f64(GIVE_BACK)
}

/// A patient member's time to give its devices back.
fn patiently() -> Duration {
    Duration::from_secs_f64(PATIENT)
}

/// Runs `run`, which gives how long the program it times took, until it took less than `limit`,
/// at most five times; the test fails if it never did. For what only a clock can say: that a
/// program waits for nothing, or for nothing longer than `limit`. A machine that holds a program
/// still makes it take longer and never shorter, so one run under `limit` shows that it waits for
/// nothing longer, and one that does wait is past `limit` in every run. All else `run` asserts,
/// each run holds.
fn within(limit: Duration, mut run: impl FnMut() -> Duration) {
    let mut took = Vec::new();
    while took.len() < 5 {
        let this = run();
        if this < limit {
            return;
        }
        took.push(this);
    }
    panic!("never under {limit:?}: {took:?}");
}

#[test]
fn a_member_binds_joins_with_its_offers_and_leaves_on_sigterm_once_recorded() {
    let pool = Pool::new("joins");
    let (coordinator, seen) = stand_in(&pool, &["server"], AfterLeave::Answer);
    let start = pool.start_in(
        "server",
        Some("127.0.0.1:0"),
        Some(&coordinator),
        description(),
    );
    let mut program = Program::start(Some(&start));

    // It binds its `listen` address, and answers there.
    let line = program.says("answers at ");
    let at = line.rsplit("answers at ").next().unwrap();
    TcpStream::connect(at).unwrap();

    // It opens a control channel, for no job, as the member its certificate names, and joins:
    // itself as the start file describes it, and its own device's offer, not the others'.
    match next(&seen) {
        Seen::Opened { member, job } => {
            assert_eq!(member, "server");
            assert_eq!(job, CONTROL);
        }
        other => panic!("{other:?}"),
    }
    match next(&seen) {
        Seen::Word(Control::Join {
            member: m, offers, ..
        }) => {
            assert_eq!(m, reported("server", Trust::Owner, PATIENT));
            assert_eq!(
                offers,
                vec![offer("server", 0, 16 << 30), offer("server", 1, 24 << 30)]
            );
        }
        other => panic!("{other:?}"),
    }
    program.says("joined the pool");

    // SIGTERM: it says it leaves, the coordinator records it and closes, and it exits 0 then,
    // not at its deadline.
    let (status, took) = program.terminate(patiently());
    assert!(matches!(next(&seen), Seen::Word(Control::Leave)));
    assert_eq!(status.code(), Some(0), "{:#?}", program.said);
    // Within its time; that it ended then and not at its deadline, 54 s, is what the lines
    // below assert, not the time.
    assert!(took < patiently(), "{took:?}");
    assert!(
        program.said("left: the coordinator recorded it"),
        "{:#?}",
        program.said
    );
    assert!(!program.said("at its deadline"), "{:#?}", program.said);
}

#[test]
fn sigterm_ends_a_member_within_its_give_back_seconds_when_the_coordinator_stops_answering() {
    within(limit(), || {
        let pool = Pool::new("stalled");
        let (coordinator, seen) = stand_in(&pool, &["server"], AfterLeave::Stall);
        let start = pool.start_in("server", Some("127.0.0.1:0"), Some(&coordinator), brief());
        let mut program = Program::start(Some(&start));
        assert!(matches!(next(&seen), Seen::Opened { .. }));
        assert!(matches!(next(&seen), Seen::Word(Control::Join { .. })));
        program.says("joined the pool");

        // The coordinator takes its leaving and never closes: the member waits for it until its
        // deadline, and no longer, and exits 0 within its give-back time.
        let (status, took) = program.terminate(HUNG);
        assert!(matches!(next(&seen), Seen::Word(Control::Leave)));
        assert_eq!(status.code(), Some(0), "{:#?}", program.said);
        assert!(
            took >= limit() * 3 / 4,
            "it did not wait for the coordinator: {took:?}"
        );
        assert!(program.said("at its deadline"), "{:#?}", program.said);
        assert!(!program.said("left: the coordinator recorded it"));
        took
    });
}

#[test]
fn sigterm_ends_a_member_still_opening_its_channel_to_a_coordinator_that_never_answers() {
    within(limit(), || {
        let pool = Pool::new("opening");
        // A coordinator that takes the connection and then says nothing: the opening would wait
        // for its own deadline, 10 s.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = silent.local_addr().unwrap().to_string();
        let start = pool.start_in("server", None, Some(&address), description());
        let mut program = Program::start(Some(&start));
        let (_held, _) = silent.accept().unwrap();

        // It waits neither for the opening nor for its own deadline, 59 s.
        let (status, took) = program.terminate(HUNG);
        assert_eq!(status.code(), Some(0), "{:#?}", program.said);
        assert!(program.said("no one to tell"), "{:#?}", program.said);
        took
    });
}

#[test]
fn a_start_file_without_a_listen_address_dials_only() {
    let pool = Pool::new("dials");
    let (coordinator, seen) = stand_in(&pool, &["laptop"], AfterLeave::Answer);
    let start = pool.start("laptop", None, Some(&coordinator));
    let mut program = Program::start(Some(&start));
    program.says("dials only");
    match next(&seen) {
        Seen::Opened { member, job } => assert_eq!((member.as_str(), job.as_str()), ("laptop", "")),
        other => panic!("{other:?}"),
    }
    match next(&seen) {
        Seen::Word(Control::Join {
            member: m, offers, ..
        }) => {
            assert_eq!(m, reported("laptop", Trust::Site, PATIENT));
            assert_eq!(offers, vec![offer("laptop", 0, 4 << 30)]);
        }
        other => panic!("{other:?}"),
    }
    program.says("joined the pool");
    let (status, _) = program.terminate(HUNG);
    assert_eq!(status.code(), Some(0));
    assert!(!program.said("answers at"), "{:#?}", program.said);
}

#[test]
fn the_coordinators_member_binds_dials_no_one_and_gives_back_on_sigterm() {
    within(Duration::from_secs(1), || {
        let pool = Pool::new("coordinator");
        let start = pool.start("workstation", Some("127.0.0.1:0"), None);
        let mut program = Program::start(Some(&start));
        let line = program.says("answers at ");
        let at = line.rsplit("answers at ").next().unwrap();
        TcpStream::connect(at).unwrap();
        program.says("coordinates");
        let (status, took) = program.terminate(HUNG);
        assert_eq!(status.code(), Some(0));
        assert!(!program.said("dial"), "{:#?}", program.said);
        took
    });
}

#[test]
fn a_member_does_not_start_without_its_start_file_or_with_a_key_others_can_read() {
    let mut program = Program::start(None);
    let status = program.child.wait().unwrap();
    assert_eq!(status.code(), Some(2));
    program.says("MAG_START must name a start file");

    let pool = Pool::new("refused");
    let (certificate_file, key_file) = pool.issue("server", 0o644);
    let start = pool.start_with(
        "server",
        None,
        Some("127.0.0.1:9"),
        description(),
        certificate_file,
        key_file,
    );
    let mut program = Program::start(Some(&start));
    let status = program.child.wait().unwrap();
    assert_eq!(status.code(), Some(2));
    program.says("chmod 600");
}

#[test]
fn a_member_does_not_start_with_a_give_back_time_it_cannot_wait() {
    let pool = Pool::new("give-back");
    let start = pool.start("server", None, Some("127.0.0.1:9"));
    let text = std::fs::read_to_string(&start).unwrap();
    // Below 0, the start file's reader refuses it. Longer than a member can wait, the reader
    // takes it and the member refuses it.
    for (seconds, says) in [
        (
            -1.0,
            "the pool: member `server`'s `give_back_seconds` is -1",
        ),
        (
            1e20,
            "`give_back_seconds` is 100000000000000000000; it must be finite, not below 0 and \
             below 2^64",
        ),
    ] {
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        v["pool"]["members"][1]["give_back_seconds"] = seconds.into();
        std::fs::write(&start, v.to_string()).unwrap();
        let mut program = Program::start(Some(&start));
        let status = program.ends_within(HUNG);
        assert_eq!(status.code(), Some(2), "{:#?}", program.said);
        program.says(says);
    }
}

/// The coordinator's ledger, read from its file, every line whole. A read may land while the
/// coordinator writes a line, between its bytes and its newline, as the tests that poll the
/// ledger read it: a last line cut short is read again until it is whole, and the test fails
/// only if it never is, as a line the coordinator left so would be.
fn read_ledger(pool: &Pool) -> (Ledger, String) {
    let limit = Instant::now() + HUNG;
    loop {
        let text = std::fs::read_to_string(pool.dir.join("ledger.jsonl")).unwrap();
        let read = Ledger::from_lines(&text).unwrap();
        if read.dropped.is_none() {
            return (read.ledger, text);
        }
        assert!(Instant::now() < limit, "a last line left cut short: {text}");
        thread::sleep(Duration::from_millis(10));
    }
}

/// Waits until the coordinator's ledger holds `entries` entries, and returns it.
fn ledger_of(pool: &Pool, entries: usize) -> Ledger {
    let limit = Instant::now() + HUNG;
    loop {
        let path = pool.dir.join("ledger.jsonl");
        if path.exists() {
            let (ledger, text) = read_ledger(pool);
            assert!(counted(&ledger) <= entries, "{text}");
            if counted(&ledger) == entries {
                return ledger;
            }
        }
        assert!(
            Instant::now() < limit,
            "the ledger never held {entries} entries"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn device(member: &str, index: u32) -> DeviceId {
    DeviceId {
        member: member.into(),
        index,
    }
}

/// The entries of a ledger but the ends of leases, which every member that leaves adds, and the
/// ticks, one each ten seconds while a job waits, as many as a loaded machine makes the test last:
/// the tests of them count each apart.
fn counted(ledger: &Ledger) -> usize {
    ledger
        .entries
        .iter()
        .filter(|e| !matches!(e.change, Change::Ended { .. } | Change::Tick))
        .count()
}

/// The members whose lease a ledger says ended, in order.
fn ended(ledger: &Ledger) -> Vec<String> {
    ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Ended { member, .. } => Some(member.clone()),
            _ => None,
        })
        .collect()
}

/// The changes in a ledger, each a join as (its member, its device) or a leave as its device. A
/// join's member is without the fetch rate it states: a member program's first join states the
/// rate of its probe, which no test knows before ([`join_rates`]).
fn changes(ledger: &Ledger) -> Vec<(Option<Member>, DeviceId, bool)> {
    ledger
        .entries
        .iter()
        .filter(|e| !matches!(e.change, Change::Ended { .. }))
        .map(|e| match &e.change {
            Change::Join { member, offer } => (
                member.clone().map(|m| Member {
                    fetch_bytes_per_second: None,
                    ..m
                }),
                offer.device.clone(),
                true,
            ),
            Change::Leave { device } => (None, device.clone(), false),
            other => panic!("{other:?}"),
        })
        .collect()
}

/// The coordinator, `workstation`, run as the program with `MAG_START`, from `command`; it and
/// the address it answers at.
fn coordinator_from(command: Command) -> (Program, String) {
    let mut program = Program::spawn(command);
    let line = program.says("answers at ");
    let at = line.rsplit("answers at ").next().unwrap().to_string();
    program.says("coordinates");
    (program, at)
}

fn coordinator(pool: &Pool) -> (Program, String) {
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    coordinator_from(Program::command(Some(&start)))
}

/// The same, holding its members to the short time ([`brief`]).
fn brief_coordinator(pool: &Pool) -> (Program, String) {
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    coordinator_from(Program::command(Some(&start)))
}

/// A member's program dialling the coordinator at `at`, with `pool` as its start file's pool,
/// once it has joined.
fn joined(pool: &Pool, name: &str, at: &str, description: Description) -> Program {
    let start = pool.start_in(name, None, Some(at), description);
    let mut program = Program::start(Some(&start));
    program.says("joined the pool");
    program
}

#[test]
fn the_coordinator_records_its_members_joins_in_its_ledger_one_entry_per_device() {
    let pool = Pool::new("records-joins");
    let (mut coordinating, at) = coordinator(&pool);
    let _server = joined(&pool, "server", &at, description());
    coordinating.says("`server` joined with 2 devices");
    let _laptop = joined(&pool, "laptop", &at, description());
    coordinating.says("`laptop` joined with 1 devices");

    let ledger = ledger_of(&pool, 3);
    // Each member program's join states the rate of the probe it timed before it.
    for member in ["server", "laptop"] {
        let rates = join_rates(&ledger, member);
        assert!(
            !rates.is_empty() && rates.iter().all(|r| r.is_some_and(|r| r > 0.0)),
            "{member}: {rates:?}"
        );
    }
    // Begun with the coordinator's own member and devices, by this version of mag-mortar.
    assert_eq!(
        ledger.members,
        [reported("workstation", Trust::Owner, 30.0)],
        "{ledger:?}"
    );
    assert_eq!(ledger.offers, [offer("workstation", 0, 8 << 30)]);
    assert_eq!(ledger.written_by.as_deref(), Some(mag_mortar::VERSION));
    assert_eq!(
        changes(&ledger),
        [
            (
                Some(reported("server", Trust::Owner, PATIENT)),
                device("server", 0),
                true
            ),
            (
                Some(reported("server", Trust::Owner, PATIENT)),
                device("server", 1),
                true
            ),
            (
                Some(reported("laptop", Trust::Site, PATIENT)),
                device("laptop", 0),
                true
            ),
        ]
    );
    // Each at the pool's time, seconds since 1970, after the header's.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    assert!(ledger.at <= ledger.entries[0].at && ledger.entries[2].at <= now);
    assert!(now - ledger.at < 60.0, "{}", ledger.at);
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    let offered: Vec<DeviceId> = replayed
        .describe()
        .offers
        .into_iter()
        .map(|o| o.device)
        .collect();
    assert_eq!(
        offered,
        [
            device("laptop", 0),
            device("server", 0),
            device("server", 1),
            device("workstation", 0)
        ]
    );
}

#[test]
fn a_member_leaving_on_sigterm_is_recorded_before_it_is_told_and_the_ledger_replays() {
    let pool = Pool::new("records-leave");
    let (mut coordinating, at) = coordinator(&pool);
    let mut server = joined(&pool, "server", &at, description());
    let _laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 3);

    // SIGTERM: the leave of each of its devices is in the ledger, and the member is told, within
    // its time to give back.
    let (status, took) = server.terminate(patiently());
    assert_eq!(status.code(), Some(0), "{:#?}", server.said);
    // Within its time; that it ended on the coordinator's close and not at its deadline is what
    // the lines below assert.
    assert!(took < patiently(), "{took:?}");
    assert!(
        server.said("left: the coordinator recorded it"),
        "{:#?}",
        server.said
    );
    assert!(!server.said("at its deadline"), "{:#?}", server.said);
    // Told only once written: the file holds the leave as the member exits.
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(counted(&ledger), 5, "{text}");
    assert_eq!(ended(&ledger), ["server"]);
    assert_eq!(
        changes(&ledger)[3..],
        [
            (None, device("server", 0), false),
            (None, device("server", 1), false)
        ]
    );
    coordinating.says("`server` left, its 2 devices recorded");

    // The same pool again from its ledger: the same records, and the same lines.
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
    let offered: Vec<DeviceId> = replayed
        .describe()
        .offers
        .into_iter()
        .map(|o| o.device)
        .collect();
    assert_eq!(offered, [device("laptop", 0), device("workstation", 0)]);

    // The coordinator's own notice: its own device's leave, and it exits 0.
    let (status, _) = coordinating.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", coordinating.said);
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(
        changes(&ledger)[5..],
        [(None, device("workstation", 0), false)]
    );
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
}

/// Opens a control channel to the coordinator at `at` as `member`, for `job`, and says `word`.
/// A receive on it gives up after 10 s of silence, so that a test fails rather than hangs.
fn say_as(pool: &Pool, member: &str, at: &str, job: &str, word: &Control) -> Speaks {
    let mut channel = open_as(pool, member, at, job);
    channel.send_word(word).unwrap();
    channel
}

/// Opens a channel to the coordinator at `at` as `member`, for `job`, and says nothing. A receive
/// on it gives up after 10 s of silence.
fn open_as(pool: &Pool, member: &str, at: &str, job: &str) -> Speaks {
    open_on(pool.credentials(member), at, job)
}

/// The same, as a join the coordinator takes: it says `Joined` next, then what is placed on the
/// member, which is nothing.
fn join_as(pool: &Pool, member: &str, at: &str, word: &Control) -> Speaks {
    let mut channel = say_as(pool, member, at, CONTROL, word);
    told_joined(&mut channel, NOTHING_PLACED);
    channel
}

/// What a member is told is placed on it when nothing is.
const NOTHING_PLACED: Control = Control::Placed {
    jobs: vec![],
    peers: vec![],
    blobs: vec![],
    items_held: vec![],
    work: vec![],
};

/// Writes at `path` an item as the door takes one: a safetensors file of one tensor of `bytes`,
/// `F32` of one dimension if they are whole elements of it, `U8` otherwise.
fn write_item(path: &Path, bytes: &[u8]) {
    use safetensors::{Dtype as Stored, tensor::TensorView};
    let (dtype, n) = if bytes.len().is_multiple_of(4) {
        (Stored::F32, bytes.len() / 4)
    } else {
        (Stored::U8, bytes.len())
    };
    let view = TensorView::new(dtype, vec![n], bytes).unwrap();
    std::fs::write(
        path,
        safetensors::serialize([("item", view)], None).unwrap(),
    )
    .unwrap();
}

/// The hash an item handed in from the file at `path` is kept by: its tensor's bytes'.
fn item_hash(path: &Path) -> String {
    let file = std::fs::read(path).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
    mag_mar::store::hash_of(tensors.tensor("item").unwrap().data())
}

/// What a `Placed` word, the first on its channel, says is placed: its items and blobs whole.
fn placed_of(word: Control) -> mag_mar::placed::Placed {
    placed_after(word, &Default::default())
}

/// What a `Placed` word says is placed, read against what the word before it said, `before`.
fn placed_after(word: Control, before: &mag_mar::placed::Placed) -> mag_mar::placed::Placed {
    match word {
        Control::Placed {
            jobs,
            peers,
            blobs,
            items_held,
            work,
        } => mag_mar::placed::Placed::from_word(jobs, peers, blobs, items_held, work, before)
            .unwrap(),
        other => panic!("{other:?}"),
    }
}

/// What a join the coordinator takes hears next: `Joined`, then `placed`, which it is told after
/// each join even if nothing is placed on it.
fn told_joined(channel: &mut (impl Receiver + Sender), placed: Control) {
    assert!(matches!(channel.word().unwrap(), Control::Joined { .. }));
    assert_eq!(channel.word().unwrap(), placed);
}

/// What the channel hears next: a join refused for now ends it unclosed, so that the member dials
/// again.
fn cut_short(channel: &mut (impl Receiver + Sender)) {
    match channel.frame() {
        Err(LinkError::Truncated) => {}
        other => panic!("{other:?}"),
    }
}

/// What the channel hears next: a join refused for good ends it closed, without `Joined`, so that
/// the member dials no more.
fn closed(channel: &mut (impl Receiver + Sender)) {
    match channel.frame() {
        Err(LinkError::Closed) => {}
        other => panic!("{other:?}"),
    }
}

/// What a job's channel hears next: why its other end refused it, or what was sent on it, said
/// before that end closed it.
fn refused(channel: &mut (impl Receiver + Sender)) -> Refused {
    let refused = channel.recv_word::<Refused>().unwrap();
    closed(channel);
    refused
}

#[test]
fn a_join_whose_names_are_not_its_certificates_or_whose_member_is_held_is_refused() {
    let pool = Pool::new("refused-join");
    let (mut coordinating, at) = brief_coordinator(&pool);
    let join = |name: &str, devices: &[(&str, u32)]| Control::Join {
        member: member(name, Trust::Owner, GIVE_BACK),
        offers: devices.iter().map(|(m, i)| offer(m, *i, 1 << 30)).collect(),
        port: None,
        runs: vec![],
    };

    // Refused for good, each closed without `Joined`. The server's certificate, joining as the
    // laptop.
    let mut c = say_as(
        &pool,
        "server",
        &at,
        CONTROL,
        &join("laptop", &[("laptop", 0)]),
    );
    closed(&mut c);
    coordinating.says("it joins as `laptop`, and its certificate names `server`");
    // As itself, offering the laptop's device beside its own.
    let mut c = say_as(
        &pool,
        "server",
        &at,
        CONTROL,
        &join("server", &[("server", 0), ("laptop", 0)]),
    );
    closed(&mut c);
    coordinating.says("it offers laptop/0");
    // As the coordinator itself.
    let mut c = say_as(
        &pool,
        "workstation",
        &at,
        CONTROL,
        &join("workstation", &[("workstation", 1)]),
    );
    closed(&mut c);
    coordinating.says("`workstation` is the coordinator");
    // On a channel for a job, not the control channel: refused as it opens, before any join, as
    // no part of the job is on the coordinator's member; told why, as what a word from the
    // coordinator could lift, and closed.
    let mut c = open_as(&pool, "server", &at, "j");
    let why = refused(&mut c);
    assert_eq!(
        (why.reason.as_str(), why.until_told),
        ("the job has no part here", true)
    );
    coordinating.says("for the job `j`: the job has no part here");
    assert_eq!(read_ledger(&pool).0.entries.len(), 0);

    // As itself, with its own device: taken, and told so.
    let mut held = join_as(&pool, "server", &at, &join("server", &[("server", 0)]));
    assert_eq!(read_ledger(&pool).0.entries.len(), 1);
    // Again, on a second channel while the first is live: the member is held, for now, since
    // the first may be gone without the coordinator knowing yet; cut short, to dial again.
    let mut c = say_as(
        &pool,
        "server",
        &at,
        CONTROL,
        &join("server", &[("server", 1)]),
    );
    cut_short(&mut c);
    coordinating.says("`server` is in the pool already, on another channel; it may dial again");
    // Again, on the same channel.
    let mut twice = join_as(&pool, "laptop", &at, &join("laptop", &[("laptop", 0)]));
    ledger_of(&pool, 2);
    twice.send_word(&join("laptop", &[("laptop", 1)])).unwrap();
    cut_short(&mut twice);
    coordinating.says("it joined already on this channel");
    drop(twice);
    // The laptop's channel gone, its device leaves at the end of its grace; the server's one
    // join stands.
    coordinating.says("`laptop` went without leaving");
    let ledger = ledger_of(&pool, 3);
    assert_eq!(
        changes(&ledger),
        [
            (
                Some(member("server", Trust::Owner, GIVE_BACK)),
                device("server", 0),
                true
            ),
            (
                Some(member("laptop", Trust::Site, GIVE_BACK)),
                device("laptop", 0),
                true
            ),
            (None, device("laptop", 0), false),
        ]
    );

    // The server leaves: recorded, then the coordinator closes, which the member reads as closed.
    held.send_word(&Control::Leave).unwrap();
    match held.frame() {
        Err(LinkError::Closed) => {}
        other => panic!("{other:?}"),
    }
    assert_eq!(
        changes(&ledger_of(&pool, 4))[3],
        (None, device("server", 0), false)
    );
}

#[test]
fn an_unlisted_member_is_recorded_at_outside_and_a_listed_one_at_the_lower_trust() {
    let pool = Pool::new("trust");
    let (_coordinating, at) = coordinator(&pool);

    // A member that joins later: in no start file the coordinator has, with a certificate from
    // the same authority, saying it is trusted as an owner.
    let mut later = description();
    later.members.push(member("rented", Trust::Owner, PATIENT));
    later.offers.push(offer("rented", 0, 80 << 30));
    let _rented = joined(&pool, "rented", &at, later);
    // The laptop, which the coordinator lists at `site`, saying it is an owner's.
    let mut raised = description();
    raised.members[2].trust = Trust::Owner;
    let _laptop = joined(&pool, "laptop", &at, raised);

    let ledger = ledger_of(&pool, 2);
    let mut joins = changes(&ledger);
    joins.sort_by(|a, b| a.1.cmp(&b.1));
    assert_eq!(
        joins,
        [
            (
                Some(reported("laptop", Trust::Site, PATIENT)),
                device("laptop", 0),
                true
            ),
            (
                Some(reported("rented", Trust::Outside, PATIENT)),
                device("rented", 0),
                true
            ),
        ]
    );
}

#[test]
fn a_member_with_no_offers_is_recorded_by_its_report_and_its_leave_is_answered() {
    let pool = Pool::new("no-offers");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let mut bare = description();
    bare.offers.retain(|o| o.device.member != "server");
    let mut server = joined(&pool, "server", &at, bare);
    coordinating.says("`server` joined with 0 devices");
    coordinating.says("its report written");
    // The pool holds it, with no device, as its report says.
    let (ledger, _) = read_ledger(&pool);
    let reported: Vec<_> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Report { member } => Some(member.name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(reported, ["server"]);
    assert!(status_at(&start).members.iter().any(|m| m.name == "server"));
    let (status, took) = server.terminate(patiently());
    assert_eq!(status.code(), Some(0));
    // Within its time; the line below, not the time, says it ended on the coordinator's close.
    assert!(took < patiently(), "{took:?}");
    assert!(
        server.said("left: the coordinator recorded it"),
        "{:#?}",
        server.said
    );
    coordinating.says("`server` left, its 0 devices recorded");
    // No device in the ledger: its report, and the end of its lease, so that its certificate
    // stays refused.
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(counted(&ledger), 1);
    assert_eq!(ended(&ledger), ["server"]);
}

#[test]
fn a_member_joins_at_once_while_peers_that_say_nothing_hold_connections_to_the_coordinator() {
    let pool = Pool::new("silent-peers");
    let (mut coordinating, at) = coordinator(&pool);
    // Taken one at a time, each would hold the coordinator for the opening's deadline, 10 s: the
    // laptop, behind them all, for 300 s, longer than the test waits for it.
    let _silent: Vec<TcpStream> = (0..30).map(|_| TcpStream::connect(&at).unwrap()).collect();
    let _laptop = joined(&pool, "laptop", &at, description());
    coordinating.says("`laptop` joined with 1 devices");
}

#[test]
fn a_member_gone_without_leaving_is_recorded_as_left_at_the_end_of_its_grace() {
    within(Duration::from_secs(8), || {
        let pool = Pool::new("gone");
        let (mut coordinating, at) = brief_coordinator(&pool);
        let mut laptop = joined(&pool, "laptop", &at, brief());
        ledger_of(&pool, 1);
        // Timed from before the kill: the coordinator's grace begins once it notices, which is
        // after, while its line saying so can reach this test late.
        let gone = Instant::now();
        laptop.child.kill().unwrap();
        coordinating.says("`laptop` went without leaving");
        // Kept for its grace: its time to give back is 2 s, so the least grace, 5 s.
        assert_eq!(mag_mar::coordinator::LEAST_GRACE, Duration::from_secs(5));
        let ledger = ledger_of(&pool, 2);
        let took = gone.elapsed();
        assert!(took >= Duration::from_millis(4900), "{took:?}");
        assert_eq!(changes(&ledger)[1], (None, device("laptop", 0), false));
        coordinating.says("`laptop` did not join again within its grace");
        took
    });
}

#[test]
fn a_coordinator_does_not_take_up_or_overwrite_what_is_not_a_ledger_at_its_place() {
    let pool = Pool::new("ledger-there");
    let path = pool.dir.join("ledger.jsonl");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    for kept in [
        &b"kept\n"[..],
        b"",
        b"{\"format\": \"mag-ledger\"",
        b"\xff\xfe\n",
    ] {
        std::fs::write(&path, kept).unwrap();
        let mut program = Program::start(Some(&start));
        let (status, _) = program.exits(HUNG);
        assert_eq!(status.code(), Some(2), "{:#?}", program.said);
        program.says("is not taken up, and is left as it is");
        assert_eq!(std::fs::read(&path).unwrap(), kept);
        assert!(!pool.dir.join("ledger.jsonl.1").exists());
    }
}

/// A leave whose ledger line cannot be written is never acknowledged: the coordinator stops with
/// status 3, and the member, told nothing, gives back on its own. The line is made unwritable by
/// holding the coordinator's files to the size its ledger has reached (Linux's `prlimit`), with
/// SIGXFSZ ignored so that the write fails rather than the signal ending the program.
#[cfg(target_os = "linux")]
#[test]
fn a_leave_is_not_acknowledged_until_its_ledger_line_is_written() {
    use std::os::unix::process::CommandExt;

    let pool = Pool::new("unwritten");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let mut command = Program::command(Some(&start));
    // SAFETY: signal(2) is async-signal-safe, and SIG_IGN is kept across exec.
    unsafe {
        command.pre_exec(|| {
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            Ok(())
        });
    }
    let (mut coordinating, at) = coordinator_from(command);
    let mut laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 1);
    let (_, text) = read_ledger(&pool);

    let limit_to = libc::rlimit {
        rlim_cur: text.len() as libc::rlim_t,
        rlim_max: text.len() as libc::rlim_t,
    };
    // SAFETY: prlimit(2) on the child this test started, with a limit that lives in this frame.
    let set = unsafe {
        libc::prlimit(
            coordinating.child.id() as libc::pid_t,
            libc::RLIMIT_FSIZE,
            &limit_to,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(set, 0, "{}", std::io::Error::last_os_error());

    let (status, _) = laptop.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", laptop.said);
    // Told nothing, and not left waiting: the channel's end ends its leave, not its deadline.
    for told in ["left: the coordinator recorded it", "at its deadline"] {
        assert!(!laptop.said(told), "{:#?}", laptop.said);
    }
    let (status, _) = coordinating.exits(HUNG);
    assert_eq!(status.code(), Some(3), "{:#?}", coordinating.said);
    assert!(
        coordinating.said("nothing after its last line was acknowledged"),
        "{:#?}",
        coordinating.said
    );
    assert_eq!(read_ledger(&pool).1, text);
}

// The door: a command run on the coordinator's machine, `mag-mar door`, asking the coordinator.

/// A graph of one part, `sum`, that any of the test pool's devices can run; `pinned` pins it to
/// CUDA, which no device of the test pool offers, so that it waits.
fn graph_file(pool: &Pool, job: &str, pinned: bool) -> PathBuf {
    let mut graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "owner" }],
        "parts": [{
            "name": "sum",
            "unit": { "name": "sum", "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "exact"
        }],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    if pinned {
        graph["parts"][0]["pin"] = serde_json::json!({ "backend": "cuda" });
    }
    let path = pool.dir.join(format!("{job}.json"));
    let text = serde_json::to_string_pretty(&graph).unwrap();
    // What the command reads is what the graph file's reader takes.
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// What `mag-mar door ARGS` did, run with `MAG_START` naming `start`.
struct Asked {
    code: Option<i32>,
    answer: Option<DoorAnswer>,
    said: String,
    took: Duration,
}

fn door(start: &Path, args: &[&str]) -> Asked {
    let began = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_mag-mar"))
        .arg("door")
        .args(args)
        .env("MAG_START", start)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let said = String::from_utf8(out.stderr).unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    Asked {
        code: out.status.code(),
        answer: (!stdout.is_empty())
            .then(|| serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}: {stdout}"))),
        said,
        took: began.elapsed(),
    }
}

fn status_at(start: &Path) -> Description {
    asks_at(start).0
}

/// The status, with what the pool asks, which the coordinator always says, and the line the
/// command said for a person.
fn asks_at(start: &Path) -> (Description, Asks, String) {
    match door(start, &["status"]) {
        Asked {
            code: Some(0),
            answer:
                Some(DoorAnswer::Status {
                    pool,
                    asks: Some(asks),
                    ..
                }),
            said,
            ..
        } => (pool, asks, said),
        Asked { code, said, .. } => panic!("{code:?}: {said}"),
    }
}

fn path(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn a_job_submitted_at_the_door_is_written_before_it_is_answered_ended_and_replayed() {
    let pool = Pool::new("door");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    coordinating.says("serves the door at");
    let _server = joined(&pool, "server", &at, description());
    let _laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 3);

    // The door is a socket only the coordinator's user can reach.
    let door_path = pool.dir.join("door.sock");
    let meta = std::fs::symlink_metadata(&door_path).unwrap();
    assert!(std::os::unix::fs::FileTypeExt::is_socket(&meta.file_type()));
    assert_eq!(
        std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o777,
        0o600
    );
    assert!(!pool.dir.join("door.sock.new").exists());

    // Status before: the pool as one virtual device, its three members' four devices, no job.
    let before = status_at(&start);
    let devices =
        |d: &Description| -> Vec<DeviceId> { d.offers.iter().map(|o| o.device.clone()).collect() };
    assert_eq!(
        devices(&before),
        [
            device("laptop", 0),
            device("server", 0),
            device("server", 1),
            device("workstation", 0)
        ]
    );
    assert_eq!(before.members.len(), 3);
    assert!(before.jobs.is_empty());

    // Submitted with its stamp: placed, and in the ledger, synced, as the command has its answer.
    let graph = graph_file(&pool, "tally", false);
    let stamp = pool.dir.join("stamp.json");
    std::fs::write(&stamp, r#"{ "by": "ops", "priority_ceiling": 1 }"#).unwrap();
    let asked = door(&start, &["submit", path(&graph), "--stamp", path(&stamp)]);
    assert_eq!(asked.code, Some(0), "{}", asked.said);
    assert!(asked.said.contains("`tally` is placed"), "{}", asked.said);
    let Some(DoorAnswer::Submitted {
        record,
        arrangement,
    }) = asked.answer
    else {
        panic!("{:?}", asked.answer)
    };
    assert_eq!(arrangement.job, "tally");
    assert!(matches!(arrangement.places[..], [Place::On(_)]));
    assert!(record.chosen.is_some());
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 4);
    let submitted = &ledger.entries[3];
    match &submitted.change {
        Change::Submit {
            service: false,
            graph: g,
            stamp: s,
            ..
        } => {
            assert_eq!(g.job.name, "tally");
            assert_eq!(s.by.as_deref(), Some("ops"));
            assert_eq!(s.priority_ceiling, Some(1));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(submitted.record, record);
    coordinating.says("the door: `tally` submitted, written, and placed");

    // Status after: the job, where the answer said.
    let during = status_at(&start);
    assert_eq!(during.jobs.len(), 1);
    assert_eq!(during.jobs[0].arrangement, arrangement);
    assert_eq!(during.jobs[0].priority, 1);

    // Ended: in the ledger as it is answered, and gone from the status.
    let asked = door(&start, &["end", "tally"]);
    assert_eq!(asked.code, Some(0), "{}", asked.said);
    let Some(DoorAnswer::Ended { record }) = asked.answer else {
        panic!("{:?}", asked.answer)
    };
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 5);
    assert_eq!(
        ledger.entries[4].change,
        Change::End {
            job: "tally".into()
        }
    );
    assert_eq!(ledger.entries[4].record, record);
    let after = status_at(&start);
    assert!(after.jobs.is_empty());
    assert_eq!(devices(&after), devices(&before));

    // The ledger replays to the same pool: the same lines, and the status the door gave.
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
    assert_eq!(replayed.describe(), after);
    let mut upto = ledger.clone();
    upto.entries.truncate(4);
    assert_eq!(mag_mortar::Pool::replay(&upto).unwrap().describe(), during);

    // On its notice the coordinator closes its door: the command then finds no one.
    let (status, _) = coordinating.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", coordinating.said);
    assert!(!door_path.exists());
    assert_eq!(door(&start, &["status"]).code, Some(5));
}

#[test]
fn the_door_refuses_what_the_pool_refuses_writes_nothing_for_it_and_says_when_a_job_waits() {
    let pool = Pool::new("door-refuses");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (_coordinating, _) = coordinator_from(Program::command(Some(&start)));

    // A job no device can take: in the ledger, and waiting.
    let waits = graph_file(&pool, "on-cuda", true);
    let asked = door(&start, &["submit", path(&waits)]);
    assert_eq!(asked.code, Some(3), "{}", asked.said);
    assert!(asked.said.contains("`on-cuda` waits"), "{}", asked.said);
    assert_eq!(asked.answer.as_ref().unwrap().placed(), Some(false));
    assert_eq!(counted(&read_ledger(&pool).0), 1);

    let refused = |asked: Asked| match asked {
        Asked {
            code: Some(4),
            answer: Some(DoorAnswer::Refused { refusal }),
            ..
        } => refusal,
        Asked { code, said, .. } => panic!("{code:?}: {said}"),
    };
    // A second job of one name.
    assert!(matches!(
        refused(door(&start, &["submit", path(&waits)])),
        DoorRefusal::Pool { reason } if reason.contains("already holds a job named `on-cuda`")
    ));
    // A stamp the pool cannot take.
    let tally = graph_file(&pool, "tally", false);
    let stamp = pool.dir.join("stamp.json");
    std::fs::write(&stamp, r#"{ "priority_ceiling": 0 }"#).unwrap();
    assert!(matches!(
        refused(door(&start, &["submit", path(&tally), "--stamp", path(&stamp)])),
        DoorRefusal::Pool { reason } if reason.contains("ceiling is 0")
    ));
    // The end of a job the pool does not hold.
    assert_eq!(
        refused(door(&start, &["end", "tally"])),
        DoorRefusal::NoJob {
            job: "tally".into()
        }
    );
    // None of them written.
    assert_eq!(counted(&read_ledger(&pool).0), 1);

    // A line that is no request, sent to the socket by hand.
    let mut stream = std::os::unix::net::UnixStream::connect(pool.dir.join("door.sock")).unwrap();
    stream.write_all(b"{\"stop\": {}}\n").unwrap();
    let mut answer = String::new();
    std::io::Read::read_to_string(&mut stream, &mut answer).unwrap();
    assert!(matches!(
        serde_json::from_str::<DoorAnswer>(&answer).unwrap(),
        DoorAnswer::Refused {
            refusal: DoorRefusal::Unreadable { .. }
        }
    ));
    // A line longer than the door reads, refused once it has read that much. A mebibyte more
    // than that is still coming as the door answers: it reads that and lets it go before it
    // closes, or the answer would end in a reset.
    let mut stream = std::os::unix::net::UnixStream::connect(pool.dir.join("door.sock")).unwrap();
    let long = vec![b' '; mag_mar::door::REQUEST_LIMIT as usize + (1 << 20)];
    let writing = {
        let mut stream = stream.try_clone().unwrap();
        thread::spawn(move || {
            let _ = stream.write_all(&long);
        })
    };
    // Read once the writing has ended: by then the door has read the rest, or has closed on it
    // and the answer would end in a reset.
    writing.join().unwrap();
    let mut answer = String::new();
    std::io::Read::read_to_string(&mut stream, &mut answer).unwrap();
    match serde_json::from_str::<DoorAnswer>(&answer).unwrap() {
        DoorAnswer::Refused {
            refusal: DoorRefusal::Unreadable { error },
        } => assert!(error.contains("longer than"), "{error}"),
        other => panic!("{other:?}"),
    }
    // It reads what still comes after its answer, until the asker closes: a mebibyte more, more
    // than a socket holds unread, goes through.
    stream.write_all(&vec![b' '; 1 << 20]).unwrap();
    drop(stream);

    // The command's own refusals, before it asks: a graph file it cannot read, and its usage.
    let asked = door(&start, &["submit", path(&pool.dir.join("none.json"))]);
    assert_eq!(asked.code, Some(2));
    let asked = door(&start, &["stop"]);
    assert_eq!(asked.code, Some(2));
    assert!(asked.said.contains("usage"), "{}", asked.said);
    assert_eq!(counted(&read_ledger(&pool).0), 1);
}

#[test]
fn the_status_asks_for_the_kind_of_device_a_waiting_job_wants_and_gives_back_idle_members() {
    let pool = Pool::new("door-asks");
    // An idle time of 0: a member holding no part is offered back at once.
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let mut file = Start::from_json(&std::fs::read_to_string(&start).unwrap()).unwrap();
    file.idle_seconds = 0.0;
    std::fs::write(&start, file.to_json()).unwrap();
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let _server = joined(&pool, "server", &at, description());
    let _laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 3);

    // Before: nothing waits, so nothing is wanted; both members hold nothing, and are offered
    // back, the coordinator never.
    let (_, asks, said) = asks_at(&start);
    assert_eq!(asks.wants, None);
    let mut back = asks.gives_back.clone();
    back.sort();
    assert_eq!(back, ["laptop", "server"]);
    assert!(said.contains("wants no device"), "{said}");

    // A job pinned to CUDA, which no device offers, waits; the status then asks for a CUDA
    // device with its memory, a member trusted as far as its input is kept, its tolerance class
    // and its edges' dtype.
    let waiting = graph_file(&pool, "on-cuda", true);
    let asked = door(&start, &["submit", path(&waiting)]);
    assert_eq!(asked.code, Some(3), "{}", asked.said);
    let wanted = DeviceKind {
        backend: Some(Backend::Cuda),
        memory_bytes: Some(1 << 20),
        trust: Some(Trust::Owner),
        tolerances: vec![Tolerance::Exact],
        dtypes: vec![Dtype::F32],
    };
    let (status, asks, said) = asks_at(&start);
    assert_eq!(asks.wants.as_ref(), Some(&wanted));
    assert!(
        said.contains("wants a device {\"backend\":\"cuda\""),
        "{said}"
    );
    // A device of that kind, not one the pool has.
    assert!(!status.offers.iter().any(|o| wanted.admits(o, Trust::Owner)));

    // A job that is placed: the member holding it is no longer offered back.
    let placed = graph_file(&pool, "tally", false);
    let asked = door(&start, &["submit", path(&placed)]);
    assert_eq!(asked.code, Some(0), "{}", asked.said);
    let (status, asks, said) = asks_at(&start);
    let holder = &status.jobs[1].arrangement.places[0];
    // Kept at `owner`, so not on the laptop, trusted at `site`.
    assert_eq!(holder, &Place::On(device("server", 0)));
    assert_eq!(asks.gives_back, ["laptop"]);
    // Handed in with no data, both are held and run nothing, and the status says so.
    assert!(
        said.contains("`on-cuda` has no data and runs nothing")
            && said.contains("`tally` has no data and runs nothing"),
        "{said}"
    );
    assert_eq!(asks.wants.as_ref(), Some(&wanted));
    assert!(said.ends_with("would give back laptop\n"), "{said}");

    // The pool the ledger replays to asks the same, at the status's time.
    let (ledger, _) = read_ledger(&pool);
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.asks("workstation", 0.0, status.at), asks);
}

#[test]
fn submissions_while_members_join_are_written_in_the_order_the_pool_took_them() {
    let pool = Pool::new("door-busy");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let graphs: Vec<PathBuf> = (0..6)
        .map(|i| graph_file(&pool, &format!("job-{i}"), false))
        .collect();
    // Six commands at once, while two members join.
    let asking: Vec<_> = graphs
        .into_iter()
        .map(|g| {
            let start = start.clone();
            thread::spawn(move || door(&start, &["submit", path(&g)]))
        })
        .collect();
    let _server = joined(&pool, "server", &at, description());
    let _laptop = joined(&pool, "laptop", &at, description());
    // Each in the pool, placed or waiting as the loop chose, which is not this test's to say.
    for a in asking {
        let asked = a.join().unwrap();
        assert!(matches!(asked.code, Some(0 | 3)), "{}", asked.said);
    }
    // Six submissions and three joins, the joins written once the coordinator hears them.
    ledger_of(&pool, 9);
    let (ledger, text) = read_ledger(&pool);
    let submitted = ledger
        .entries
        .iter()
        .filter(|e| matches!(e.change, Change::Submit { .. }))
        .count();
    assert_eq!(submitted, 6);
    // Each line whole, and the whole replaying to the same records and lines.
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
    assert_eq!(replayed.describe().jobs.len(), 6);
}

#[test]
fn the_door_command_fails_at_once_when_no_coordinator_answers() {
    let pool = Pool::new("no-door");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    // Nothing at the door's path.
    within(Duration::from_secs(2), || {
        let asked = door(&start, &["status"]);
        assert_eq!(asked.code, Some(5), "{}", asked.said);
        assert!(asked.said.contains("no coordinator answers at the door"));
        assert!(asked.answer.is_none());
        asked.took
    });
    // A socket there that no one answers, as a coordinator killed leaves it.
    let at = pool.dir.join("door.sock");
    let left = std::os::unix::net::UnixListener::bind(&at).unwrap();
    drop(left);
    // A program another test starts meanwhile holds a copy of it from its fork until it runs
    // what it starts, and the socket takes connections until then: not yet the socket left.
    let limit = Instant::now() + HUNG;
    while std::os::unix::net::UnixStream::connect(&at).is_ok() {
        assert!(Instant::now() < limit, "the socket still takes connections");
        thread::sleep(Duration::from_millis(10));
    }
    let graph = graph_file(&pool, "tally", false);
    within(Duration::from_secs(2), || {
        let asked = door(&start, &["submit", path(&graph)]);
        assert_eq!(asked.code, Some(5), "{}", asked.said);
        assert!(
            asked.said.contains("no coordinator answers at the door"),
            "{}",
            asked.said
        );
        asked.took
    });
    // No `MAG_START`.
    let out = Command::new(env!("CARGO_BIN_EXE_mag-mar"))
        .args(["door", "status"])
        .env_remove("MAG_START")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    // The program takes no other argument than `door`: it does not start as a member, here the
    // coordinator, which would run until its notice.
    let mut command = Program::command(Some(&start));
    command.arg("doors");
    let mut program = Program::spawn(command);
    let (status, _) = program.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", program.said);
    program.says("usage");
}

/// Writes the start file at `start` again with its ledger at `ledger`, in the pool's directory.
fn with_ledger(start: &Path, ledger: &str, pool: &Pool) {
    let mut s = Start::from_json(&std::fs::read_to_string(start).unwrap()).unwrap();
    s.ledger = pool.dir.join(ledger).to_str().unwrap().into();
    std::fs::write(start, s.to_json()).unwrap();
}

#[test]
fn a_second_coordinator_at_a_door_is_refused_and_a_door_left_behind_is_replaced() {
    let pool = Pool::new("door-held");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));

    // A second coordinator at the same door, with a ledger of its own: refused, its ledger not
    // begun, and the first's door still answering.
    let second = pool.dir.join("second.json");
    std::fs::copy(&start, &second).unwrap();
    with_ledger(&second, "second.jsonl", &pool);
    let mut refused = Program::start(Some(&second));
    let (status, _) = refused.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", refused.said);
    refused.says("another coordinator serves this door");
    assert!(!pool.dir.join("second.jsonl").exists());
    assert_eq!(status_at(&start).members.len(), 1);
    // Its socket moved away, the first's door is still its own: it holds the lock.
    let door_path = pool.dir.join("door.sock");
    let away = pool.dir.join("away.sock");
    std::fs::rename(&door_path, &away).unwrap();
    let mut refused = Program::start(Some(&second));
    let (status, _) = refused.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", refused.said);
    refused.says("another coordinator serves this door");
    assert!(!door_path.exists());
    std::fs::rename(&away, &door_path).unwrap();
    // Its lock removed, the first's door is still its own: the socket answers.
    std::fs::remove_file(pool.dir.join("door.sock.lock")).unwrap();
    let mut refused = Program::start(Some(&second));
    let (status, _) = refused.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", refused.said);
    refused.says("another coordinator serves this door");
    assert!(!pool.dir.join("second.jsonl").exists());
    assert_eq!(status_at(&start).members.len(), 1);

    // The first killed, its door left behind, a socket no one answers: the next coordinator
    // replaces it.
    first.child.kill().unwrap();
    first.child.wait().unwrap();
    assert!(pool.dir.join("door.sock").exists());
    assert_eq!(door(&start, &["status"]).code, Some(5));
    let (mut third, _) = coordinator_from(Program::command(Some(&second)));
    third.says("serves the door");
    assert!(pool.dir.join("second.jsonl").exists());
    assert_eq!(status_at(&start).members.len(), 1);
    drop(third);

    // Anything at the door's path that is not a socket is not a door: refused, and left.
    let _ = std::fs::remove_file(&door_path);
    std::fs::write(&door_path, "kept\n").unwrap();
    with_ledger(&second, "fourth.jsonl", &pool);
    let mut fourth = Program::start(Some(&second));
    let (status, _) = fourth.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", fourth.said);
    fourth.says("something other than a socket");
    assert_eq!(std::fs::read_to_string(&door_path).unwrap(), "kept\n");
    assert!(!pool.dir.join("fourth.jsonl").exists());
}

/// A submission whose ledger line cannot be written is never answered: the coordinator stops
/// with status 3, and the command finds the door closed without an answer. The line is made
/// unwritable as for a leave, by `prlimit`.
#[cfg(target_os = "linux")]
#[test]
fn a_submission_is_not_answered_until_its_ledger_line_is_written() {
    use std::os::unix::process::CommandExt;

    let pool = Pool::new("door-unwritten");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let mut command = Program::command(Some(&start));
    // SAFETY: signal(2) is async-signal-safe, and SIG_IGN is kept across exec.
    unsafe {
        command.pre_exec(|| {
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            Ok(())
        });
    }
    let (mut coordinating, at) = coordinator_from(command);
    let _laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 1);
    let (_, text) = read_ledger(&pool);
    let limit_to = libc::rlimit {
        rlim_cur: text.len() as libc::rlim_t,
        rlim_max: text.len() as libc::rlim_t,
    };
    // SAFETY: prlimit(2) on the child this test started, with a limit that lives in this frame.
    let set = unsafe {
        libc::prlimit(
            coordinating.child.id() as libc::pid_t,
            libc::RLIMIT_FSIZE,
            &limit_to,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(set, 0, "{}", std::io::Error::last_os_error());

    let graph = graph_file(&pool, "tally", false);
    let asked = door(&start, &["submit", path(&graph)]);
    assert_eq!(asked.code, Some(5), "{}", asked.said);
    assert!(asked.answer.is_none());
    assert!(
        asked.said.contains("closed the door without answering"),
        "{}",
        asked.said
    );
    let (status, _) = coordinating.exits(HUNG);
    assert_eq!(status.code(), Some(3), "{:#?}", coordinating.said);
    assert_eq!(read_ledger(&pool).1, text);
}

// Taking a device back by need, at the door.

/// What `mag-mar door take-back KIND SECONDS` was answered: the device taken back, the record
/// of its leave, and whether its member said it gave it back; with the line for a person and the
/// time it took.
fn take_back(
    start: &Path,
    kind: &str,
    seconds: &str,
) -> (DeviceId, Record, bool, String, Duration) {
    match door(start, &["take-back", kind, seconds]) {
        Asked {
            code: Some(0),
            answer:
                Some(DoorAnswer::TakenBack {
                    device,
                    record,
                    given_back,
                }),
            said,
            took,
        } => (device, record, given_back, said, took),
        Asked { code, said, .. } => panic!("{code:?}: {said}"),
    }
}

/// What the door refused, with exit 4.
fn refused_at(start: &Path, args: &[&str]) -> DoorRefusal {
    match door(start, args) {
        Asked {
            code: Some(4),
            answer: Some(DoorAnswer::Refused { refusal }),
            ..
        } => refusal,
        Asked { code, said, .. } => panic!("{code:?}: {said}"),
    }
}

/// The devices a record of a device given up for a need weighed, with their losses, once it says
/// `given` was given up.
fn weighed(record: &Record, given: &DeviceId) -> Vec<(DeviceId, f64)> {
    match &record.event {
        Event::GivenUp { device, weighed } if device == given => {
            weighed.iter().map(|w| (w.device.clone(), w.loss)).collect()
        }
        other => panic!("{other:?}"),
    }
}

/// The devices a pool's status offers.
fn offered(d: &Description) -> Vec<DeviceId> {
    d.offers.iter().map(|o| o.device.clone()).collect()
}

#[test]
fn a_device_taken_back_by_need_is_written_its_member_told_and_the_door_answered() {
    let pool = Pool::new("take-back");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let mut server = joined(&pool, "server", &at, brief());
    let mut laptop = joined(&pool, "laptop", &at, brief());
    ledger_of(&pool, 3);
    // A job kept at `owner`, so not on the laptop: on the first of the server's devices.
    let graph = graph_file(&pool, "tally", false);
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 4);
    assert_eq!(
        status_at(&start).jobs[0].arrangement.places,
        [Place::On(device("server", 0))]
    );

    // Any device within 25 s: of those that lose the pool nothing, the laptop's, which offers
    // least memory. Its leave is in the ledger, as the record the door answers with; the laptop
    // is told, and says it gave it back, before the deadline.
    let (taken, record, given_back, said, took) = take_back(&start, "{}", "25");
    assert_eq!(taken, device("laptop", 0));
    assert!(given_back, "{said}");
    assert!(said.contains("laptop/0 is given back"), "{said}");
    assert!(took < Duration::from_secs(25), "{took:?}");
    // The ledger has the need, the deadline and the coordinator, and the record every device
    // that met it with its loss, in the order ranked: the coordinator's own member takes 30 s, so
    // none of its; the rest lose nothing, and the least memory comes first.
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 5);
    assert_eq!(
        ledger.entries[4].change,
        Change::GiveUp {
            device: device("laptop", 0),
            kind: DeviceKind::default(),
            deadline_seconds: 25.0,
            coordinator: "workstation".into(),
        }
    );
    assert_eq!(ledger.entries[4].record, record);
    assert_eq!(
        weighed(&record, &device("laptop", 0)),
        [
            (device("laptop", 0), 0.0),
            (device("server", 0), 0.0),
            (device("server", 1), 0.0)
        ]
    );
    coordinating.says("tells `laptop` to give laptop/0 back within 25 s");
    coordinating.says("`laptop` gave laptop/0 back");
    laptop.says("gives laptop/0 back at the coordinator's word, within 2 s");
    // Its only device: it stays a member, with none, until its lease ends.
    laptop.says("offers no device now, and stays a member until its lease ends");
    assert!(laptop.child.try_wait().unwrap().is_none());
    assert!(!offered(&status_at(&start)).contains(&device("laptop", 0)));

    // A device of 16 GiB or more: the server's two are of the kind, and the coordinator's is not.
    // Every cost is the same estimate, so losing the server's first, which holds the job, costs
    // nothing: the job is placed again, and of equal losses the smaller device is given up.
    let (taken, record, given_back, said, _) =
        take_back(&start, r#"{"memory_bytes":17179869184}"#, "25");
    assert_eq!(taken, device("server", 0));
    assert!(given_back, "{said}");
    assert!(record.chosen.is_some());
    assert_eq!(
        weighed(&record, &device("server", 0)),
        [(device("server", 0), 0.0), (device("server", 1), 0.0)]
    );
    let now = status_at(&start);
    assert_eq!(
        now.jobs[0].arrangement.places,
        [Place::On(device("server", 1))]
    );
    assert_eq!(
        offered(&now),
        [device("server", 1), device("workstation", 0)]
    );
    server.says("gives server/0 back at the coordinator's word");
    assert!(!server.said("offers no device now"), "{:#?}", server.said);

    // The ledger replays to the pool the door shows.
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 6);
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
    assert_eq!(offered(&replayed.describe()), offered(&now));

    // The laptop's lease ends with no device to record; the server's with the one it kept.
    let (status, _) = laptop.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", laptop.said);
    assert!(left(&laptop), "{:#?}", laptop.said);
    let (status, _) = server.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", server.said);
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(
        ledger.entries[6..]
            .iter()
            .map(|e| e.change.clone())
            .filter(|c| !matches!(c, Change::Ended { .. }))
            .collect::<Vec<_>>(),
        [Change::Leave {
            device: device("server", 1)
        }]
    );
    assert_eq!(ended(&ledger), ["laptop", "server"]);
}

#[test]
fn a_need_nothing_meets_and_a_take_back_by_name_are_refused_and_the_coordinators_own_is_last() {
    let pool = Pool::new("take-back-refused");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    let (mut coordinating, _) = coordinator_from(Program::command(Some(&start)));
    coordinating.says("serves the door at");

    // No device of the kind.
    assert_eq!(
        refused_at(&start, &["take-back", r#"{"backend":"cuda"}"#, "60"]),
        DoorRefusal::Unmet { slow: vec![] }
    );
    // Of the kind, but the coordinator's member gives a device back within 30 s, not 1.
    let asked = door(&start, &["take-back", "{}", "1"]);
    assert_eq!(asked.code, Some(4), "{}", asked.said);
    assert!(
        asked
            .said
            .contains("(workstation/0) are each of a member that takes longer"),
        "{}",
        asked.said
    );
    assert_eq!(
        refused_at(&start, &["take-back", "{}", "1"]),
        DoorRefusal::Unmet {
            slow: vec![device("workstation", 0)]
        }
    );
    // By name, which the command does not say, sent to the socket by hand.
    for by_name in [
        r#"{"take_back":{"member":{"member":"workstation","deadline_seconds":60}}}"#,
        concat!(
            r#"{"take_back":{"device":{"device":{"member":"workstation","index":0},"#,
            r#""deadline_seconds":60}}}"#
        ),
    ] {
        let mut stream =
            std::os::unix::net::UnixStream::connect(pool.dir.join("door.sock")).unwrap();
        stream.write_all(format!("{by_name}\n").as_bytes()).unwrap();
        let mut answer = String::new();
        std::io::Read::read_to_string(&mut stream, &mut answer).unwrap();
        assert_eq!(
            serde_json::from_str::<DoorAnswer>(&answer).unwrap(),
            DoorAnswer::Refused {
                refusal: DoorRefusal::ByName
            }
        );
    }
    // A kind or a time the command cannot say.
    assert_eq!(door(&start, &["take-back", "cuda", "60"]).code, Some(2));
    assert_eq!(door(&start, &["take-back", "{}", "-1"]).code, Some(2));
    // Nothing written.
    assert!(read_ledger(&pool).0.entries.is_empty());

    // With no other member, the coordinator's own device is given up: it stops offering it.
    let (taken, record, given_back, said, _) = take_back(&start, "{}", "30");
    assert_eq!(taken, device("workstation", 0));
    assert!(given_back, "{said}");
    coordinating.says("gives its own workstation/0 back");
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 1);
    assert_eq!(ledger.entries[0].record, record);
    assert!(status_at(&start).offers.is_empty());
    // On its notice it records no second leave of it.
    let (status, _) = coordinating.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", coordinating.said);
    assert_eq!(read_ledger(&pool).0.entries.len(), 1);
}

#[test]
fn a_member_that_does_not_say_it_gave_a_device_back_is_answered_for_at_the_deadline() {
    let pool = Pool::new("take-back-late");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // A member held by the test, which joins and then never answers.
    let mut server = join_as(
        &pool,
        "server",
        &at,
        &Control::Join {
            member: member("server", Trust::Owner, GIVE_BACK),
            offers: vec![offer("server", 0, 16 << 30)],
            port: None,
            runs: vec![],
        },
    );
    ledger_of(&pool, 1);

    // Within its time to give back: the server's device, since the coordinator's own member
    // takes 30 s.
    let asking = {
        let start = start.clone();
        thread::spawn(move || take_back(&start, "{}", "2"))
    };
    // The member is told, once the leave is in the ledger.
    assert_eq!(
        server.word().unwrap(),
        Control::GiveBack {
            device: device("server", 0),
            deadline_seconds: 2.0
        }
    );
    let told = Instant::now();
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(
        ledger.entries[1].change,
        Change::GiveUp {
            device: device("server", 0),
            kind: DeviceKind::default(),
            deadline_seconds: 2.0,
            coordinator: "workstation".into(),
        }
    );
    // It says nothing: the door is answered at the deadline, the device taken back but not
    // said to be given back.
    let (taken, record, given_back, said, took) = asking.join().unwrap();
    let after = told.elapsed();
    assert_eq!(taken, device("server", 0));
    assert!(!given_back);
    assert!(said.contains("it is yours now"), "{said}");
    assert!(took >= Duration::from_millis(1900), "{took:?}");
    // At the deadline, not at the coordinator's next tick, 10 s apart: counted from when the
    // member was told, so that no sync is in it.
    assert!(after < Duration::from_secs(10), "{after:?}");
    assert_eq!(read_ledger(&pool).0.entries[1].record, record);
    coordinating.says("did not say it gave it back before the deadline");

    // Said late, it is only noted; its leave is not written again.
    server
        .send_word(&Control::GaveBack {
            device: device("server", 0),
        })
        .unwrap();
    coordinating.says("which no take-back waits for");
    server.send_word(&Control::Leave).unwrap();
    coordinating.says("`server` left, its 0 devices recorded");
    assert_eq!(counted(&read_ledger(&pool).0), 2);

    // A member told to give a device back that leaves instead gives it back with the rest: the
    // door is answered at once. Its devices are larger than the coordinator's, which, holding
    // nothing either, would be given up first but for being the coordinator's.
    let mut laptop = join_as(
        &pool,
        "laptop",
        &at,
        &Control::Join {
            member: member("laptop", Trust::Site, GIVE_BACK),
            offers: vec![offer("laptop", 0, 16 << 30), offer("laptop", 1, 16 << 30)],
            port: None,
            runs: vec![],
        },
    );
    ledger_of(&pool, 4);
    let asking = {
        let start = start.clone();
        thread::spawn(move || take_back(&start, "{}", "30"))
    };
    assert!(matches!(
        laptop.word().unwrap(),
        Control::GiveBack { device: d, .. } if d == device("laptop", 0)
    ));
    laptop.send_word(&Control::Leave).unwrap();
    let (taken, _, given_back, said, took) = asking.join().unwrap();
    assert_eq!(taken, device("laptop", 0));
    assert!(given_back, "{said}");
    assert!(took < Duration::from_secs(30), "{took:?}");
    // Its other device's leave, and not the first's again: read once the coordinator says the
    // leave is recorded. The door's answer waits for the line of the device it took back alone,
    // written before the laptop was told.
    coordinating.says("`laptop` left, its 1 devices recorded");
    let (ledger, _) = read_ledger(&pool);
    assert_eq!(
        ledger
            .entries
            .iter()
            .map(|e| e.change.clone())
            .filter(|c| !matches!(c, Change::Ended { .. }))
            .skip(4)
            .collect::<Vec<_>>(),
        [
            Change::GiveUp {
                device: device("laptop", 0),
                kind: DeviceKind::default(),
                deadline_seconds: 30.0,
                coordinator: "workstation".into(),
            },
            Change::Leave {
                device: device("laptop", 1)
            }
        ]
    );
}

#[test]
fn a_member_told_to_give_back_a_device_it_does_not_offer_gives_back_nothing_for_it() {
    let pool = Pool::new("give-back-other");
    let link = TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap();
    let address = link.local_addr().unwrap().to_string();
    let start = pool.start("server", None, Some(&address));
    let mut program = Program::start(Some(&start));
    let mut channel = link.accept(&["server"]).unwrap();
    refuse_probe(&link, &["server"]);
    assert!(matches!(channel.word().unwrap(), Control::Join { .. }));
    channel
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    // The laptop's device, then one of its own.
    for d in [device("laptop", 0), device("server", 1)] {
        channel
            .send_word(&Control::GiveBack {
                device: d,
                deadline_seconds: 10.0,
            })
            .unwrap();
    }
    // It says it gave back its own, and only that.
    assert_eq!(
        channel.word().unwrap(),
        Control::GaveBack {
            device: device("server", 1)
        }
    );
    program.says("is told to give laptop/0 back, which it does not offer");
    program.says("gives server/1 back at the coordinator's word");
    // It keeps its other device, and its lease.
    assert!(!program.said("offers no device now"), "{:#?}", program.said);
    let (status, _) = program.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", program.said);
    assert_eq!(channel.word().unwrap(), Control::Leave);
}

// A coordinator that stops, and one that takes up its ledger.

/// The coordinator started again at `at`, the address the members dial, on its start file with
/// that address: it and its start file. `at` is a [`steady_address`], which nothing else takes
/// while the coordinator is down.
fn again(pool: &Pool, at: &str) -> (Program, PathBuf) {
    let start = pool.start("workstation", Some(at), None);
    let (program, answers) = coordinator_from(Program::command(Some(&start)));
    assert_eq!(answers, at);
    (program, start)
}

/// Kills the coordinator: no notice, nothing more written.
fn kill(program: &mut Program) {
    program.child.kill().unwrap();
    program.child.wait().unwrap();
}

/// The ledger's place in the pool's directory.
fn ledger_path(pool: &Pool) -> PathBuf {
    pool.dir.join("ledger.jsonl")
}

#[test]
fn a_coordinator_killed_and_started_again_takes_up_its_ledger_and_its_members_join_again() {
    let pool = Pool::new("restart");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let mut server = joined(&pool, "server", &at, description());
    let mut laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 3);
    let graph = graph_file(&pool, "sums", false);
    let asked = door(&start, &["submit", path(&graph)]);
    assert_eq!(asked.code, Some(0), "{}", asked.said);
    let before = status_at(&start);
    assert_eq!(before.jobs.len(), 1);
    assert_eq!(before.offers.len(), 4);
    let (_, text) = read_ledger(&pool);

    // Killed with its members joined and a job placed. The members run on, and dial again; the
    // door answers no one meanwhile.
    kill(&mut first);
    for member in [&mut server, &mut laptop] {
        member.says("the control channel ended");
        member.says("is not reached");
    }
    assert_eq!(door(&start, &["status"]).code, Some(5));
    assert_eq!(read_ledger(&pool).1, text);

    // Started again on the same ledger: replayed, each record as logged, and the members join
    // again, each with the devices the pool holds, so nothing is written.
    let (mut second, start) = again(&pool, &at);
    second.says("takes up the ledger");
    second.says("its 4 entries replayed");
    second.says("awaits `laptop`");
    second.says("awaits `server`");
    second.says("`server` joined again with 2 devices, at trust owner: 2 held already, 0 joined");
    second.says("`laptop` joined again with 1 devices, at trust site: 1 held already, 0 joined");
    server.says_times("joined the pool", 2);
    laptop.says_times("joined the pool", 2);
    assert_eq!(read_ledger(&pool).1, text);
    // The job still held where it was, and the door answering as before.
    assert_eq!(status_at(&start), before);

    // Appended to, as before: the server leaves on SIGTERM, then the coordinator on its own.
    let (status, _) = server.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", server.said);
    assert!(left(&server), "{:#?}", server.said);
    let (status, _) = second.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", second.said);
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(counted(&ledger), 7, "{text}");
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
}

#[test]
fn a_last_ledger_line_cut_short_is_dropped_said_and_cut_away_before_the_ledger_goes_on() {
    let pool = Pool::new("torn");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let mut laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 1);
    kill(&mut first);
    laptop.says("the control channel ended");

    // A line the coordinator was writing as it died: never acknowledged.
    let whole = std::fs::read(ledger_path(&pool)).unwrap();
    let mut torn = whole.clone();
    torn.extend_from_slice(b"{\"at\":17");
    std::fs::write(ledger_path(&pool), &torn).unwrap();

    let (mut second, start) = again(&pool, &at);
    second.says("last line, line 3, was cut short and so never acknowledged: dropped");
    second.says("its 1 entries replayed");
    second.says("`laptop` joined again");
    laptop.says_times("joined the pool", 2);
    assert_eq!(std::fs::read(ledger_path(&pool)).unwrap(), whole);
    // The next line follows the whole ones.
    let graph = graph_file(&pool, "sums", false);
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(ledger.entries.len(), 2, "{text}");
    assert_eq!(
        mag_mortar::Pool::replay(&ledger)
            .unwrap()
            .ledger()
            .to_lines(),
        text
    );
}

#[test]
fn a_ledger_another_version_wrote_is_read_for_its_facts_and_a_new_one_follows_it() {
    let pool = Pool::new("other-version");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let mut server = joined(&pool, "server", &at, description());
    let mut laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 3);
    for (job, code) in [("sums", 0), ("ended", 0)] {
        let graph = graph_file(&pool, job, false);
        assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(code));
    }
    assert_eq!(door(&start, &["end", "ended"]).code, Some(0));
    let before = status_at(&start);
    ledger_of(&pool, 6);
    kill(&mut first);

    // Written, it says, by another version of mag-mortar.
    let text = std::fs::read_to_string(ledger_path(&pool)).unwrap();
    let (head, rest) = text.split_once('\n').unwrap();
    let mut header: serde_json::Value = serde_json::from_str(head).unwrap();
    header["written_by"] = "0.0.0-elsewhere".into();
    let faked = format!("{header}\n{rest}");
    std::fs::write(ledger_path(&pool), &faked).unwrap();

    let (mut second, start) = again(&pool, &at);
    let moved = pool.dir.join("ledger.jsonl.1");
    second.says("was written by mag-mortar 0.0.0-elsewhere");
    second.says(&format!("kept as {}", moved.display()));
    second.says("with 1 jobs it held submitted again");
    // The old one kept as it was; the new one in its place, following it.
    assert_eq!(std::fs::read_to_string(&moved).unwrap(), faked);
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(ledger.written_by.as_deref(), Some(mag_mortar::VERSION));
    assert_eq!(ledger.follows.as_deref(), Some(moved.to_str().unwrap()));
    let names: Vec<&str> = ledger.members.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["workstation", "server", "laptop"]);
    assert_eq!(ledger.offers, before.offers);
    // The job it held submitted again, the ended one not; nothing else.
    match &ledger.entries[..] {
        [e] => match &e.change {
            Change::Submit { graph, .. } => assert_eq!(graph.job.name, "sums"),
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
    // The members join again, holding the devices the new ledger began with: nothing written.
    second.says("`server` joined again with 2 devices");
    second.says("`laptop` joined again with 1 devices");
    server.says_times("joined the pool", 2);
    laptop.says_times("joined the pool", 2);
    assert_eq!(read_ledger(&pool).1, text);
    // The job held, placed afresh where it was, and the new ledger replays by itself.
    let after = status_at(&start);
    assert_eq!(after.offers, before.offers);
    assert_eq!(after.jobs.len(), 1);
    assert_eq!(after.jobs[0].arrangement, before.jobs[0].arrangement);
    assert_eq!(
        mag_mortar::Pool::replay(&ledger)
            .unwrap()
            .ledger()
            .to_lines(),
        text
    );

    // Started again on the new ledger, by this version: replayed and appended to.
    kill(&mut second);
    let (mut third, _) = again(&pool, &at);
    third.says("its 1 entries replayed");
    assert!(!pool.dir.join("ledger.jsonl.2").exists());
}

#[test]
fn a_ledger_this_version_wrote_that_does_not_replay_is_refused_and_left_as_it_is() {
    let pool = Pool::new("no-replay");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let graph = graph_file(&pool, "sums", false);
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    ledger_of(&pool, 1);
    kill(&mut first);
    // The submission written twice: the pool refuses the second on replay.
    let text = std::fs::read_to_string(ledger_path(&pool)).unwrap();
    let submit = text.lines().nth(1).unwrap();
    let doubled = format!("{text}{submit}\n");
    std::fs::write(ledger_path(&pool), &doubled).unwrap();

    let start = pool.start("workstation", Some(&at), None);
    let mut second = Program::start(Some(&start));
    let (status, _) = second.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", second.said);
    second.says("is not taken up, and is left as it is");
    second.says("entry 1 is refused on replay: the pool already holds a job named `sums`");
    assert_eq!(
        std::fs::read_to_string(ledger_path(&pool)).unwrap(),
        doubled
    );
}

#[test]
fn a_member_that_joins_again_within_its_grace_keeps_its_devices_and_one_gone_past_it_leaves() {
    let pool = Pool::new("grace");
    let (mut coordinating, at) = brief_coordinator(&pool);
    let join = |devices: &[u32]| Control::Join {
        member: member("laptop", Trust::Site, GIVE_BACK),
        offers: devices
            .iter()
            .map(|&i| offer("laptop", i, 4 << 30))
            .collect(),
        port: None,
        runs: vec![],
    };
    let laptop = join_as(&pool, "laptop", &at, &join(&[0]));
    assert_eq!(read_ledger(&pool).0.entries.len(), 1);

    // Its channel cut without a leave: kept for its grace.
    drop(laptop);
    coordinating.says("`laptop` went without leaving");
    // Back within it, as it was: taken back in, nothing written; and still nothing once the
    // grace it had would have ended.
    let laptop = join_as(&pool, "laptop", &at, &join(&[0]));
    coordinating.says("`laptop` joined again with 1 devices, at trust site: 1 held already");
    thread::sleep(mag_mar::coordinator::LEAST_GRACE + Duration::from_secs(1));
    assert_eq!(read_ledger(&pool).0.entries.len(), 1);

    // Back with another device in place of its first: the first leaves, the other joins.
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 2);
    let laptop = join_as(&pool, "laptop", &at, &join(&[1]));
    coordinating.says("0 held already, 1 joined, 1 left");
    assert_eq!(
        changes(&read_ledger(&pool).0)[1..],
        [
            (None, device("laptop", 0), false),
            (
                Some(member("laptop", Trust::Site, GIVE_BACK)),
                device("laptop", 1),
                true
            ),
        ]
    );

    // Gone past its grace: its device's leave recorded at its end, and not before (timed from
    // before the cut, as the coordinator's grace begins after it).
    let gone = Instant::now();
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 3);
    let ledger = ledger_of(&pool, 4);
    let took = gone.elapsed();
    assert!(took >= Duration::from_millis(4900), "{took:?}");
    assert_eq!(changes(&ledger)[3], (None, device("laptop", 1), false));
    coordinating.says("`laptop` did not join again within its grace: its 1 devices");
}

/// The next channel the server opens to `link`; the test fails if none comes.
fn accepted(link: &std::sync::Arc<TlsLink>) -> mag_mar::TlsChannel {
    let (tx, opened) = mpsc::channel();
    let link = link.clone();
    thread::spawn(move || {
        let _ = tx.send(link.accept(&["server"]));
    });
    opened
        .recv_timeout(HUNG)
        .expect("no channel opened")
        .unwrap()
}

#[test]
fn a_member_whose_channel_is_cut_dials_again_and_joins_again() {
    let pool = Pool::new("redial");
    let link =
        std::sync::Arc::new(TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap());
    let address = link.local_addr().unwrap().to_string();
    let start = pool.start("server", None, Some(&address));
    let mut program = Program::start(Some(&start));
    let join = |channel: &mut mag_mar::TlsChannel| match channel.word().unwrap() {
        Control::Join { offers, .. } => offers,
        other => panic!("{other:?}"),
    };

    // Cut before `Joined`, as by a coordinator that died before its line was written: it dials
    // again, soon. Only its first dial probes: each dial after it opens a control channel and
    // joins on it.
    let mut channel = accepted(&link);
    refuse_probe(&link, &["server"]);
    let offered = join(&mut channel);
    let mut cut = Some(channel);
    within(Duration::from_secs(2), || {
        drop(cut.take());
        let since = Instant::now();
        let mut channel = accepted(&link);
        let took = since.elapsed();
        assert_eq!(join(&mut channel), offered);
        cut = Some(channel);
        took
    });
    let mut channel = cut.unwrap();
    channel
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    program.says("joined the pool");
    // Cut after `Joined`: the same.
    drop(channel);
    let mut channel = accepted(&link);
    assert_eq!(join(&mut channel), offered);
    channel
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    program.says_times("joined the pool", 2);
    assert!(
        program.said("it runs on, and dials the coordinator again"),
        "{:#?}",
        program.said
    );

    // Leaving, it dials no more.
    // The program has exited by the time its leave is read, so the channel is not closed from
    // here: its other end may be gone already.
    let (status, _) = program.terminate(HUNG);
    assert_eq!(channel.word().unwrap(), Control::Leave);
    assert_eq!(status.code(), Some(0), "{:#?}", program.said);
}

#[test]
fn a_member_whose_join_is_refused_for_good_dials_no_more() {
    within(limit(), || {
        let pool = Pool::new("refused-for-good");
        let link = TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap();
        let address = link.local_addr().unwrap().to_string();
        let start = pool.start_in("server", None, Some(&address), description());
        let mut program = Program::start(Some(&start));
        let mut channel = link.accept(&["server"]).unwrap();
        refuse_probe(&link, &["server"]);
        assert!(matches!(channel.word().unwrap(), Control::Join { .. }));
        // Closed without `Joined`: the coordinator's refusal.
        channel.close().unwrap();
        program.says("the coordinator refused its join");
        // Nothing more comes, for more than twice the longest wait between dials.
        let (tx, dialled) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(link.accept(&["server"]).is_ok());
        });
        assert!(
            dialled
                .recv_timeout(mag_mar::member::REDIAL * 2 + Duration::from_secs(1))
                .is_err()
        );
        assert!(!program.said("joined the pool"), "{:#?}", program.said);
        // It keeps its lease until SIGTERM, with no one to tell: it does not wait for its
        // deadline, 59 s.
        let (status, took) = program.terminate(HUNG);
        assert_eq!(status.code(), Some(0), "{:#?}", program.said);
        assert!(program.said("no one to tell"), "{:#?}", program.said);
        took
    });
}

#[test]
fn a_second_coordinator_on_a_ledger_another_one_writes_is_refused() {
    let pool = Pool::new("ledger-held");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (_first, at) = coordinator_from(Program::command(Some(&start)));
    let _laptop = joined(&pool, "laptop", &at, description());
    ledger_of(&pool, 1);
    let (_, text) = read_ledger(&pool);
    // Its own door and address, the same ledger.
    let second = pool.dir.join("second.json");
    let mut s = Start::from_json(&std::fs::read_to_string(&start).unwrap()).unwrap();
    s.door = pool.dir.join("second.sock").to_str().unwrap().into();
    std::fs::write(&second, s.to_json()).unwrap();
    let mut refused = Program::start(Some(&second));
    let (status, _) = refused.exits(HUNG);
    assert_eq!(status.code(), Some(2), "{:#?}", refused.said);
    refused.says("another coordinator holds its lock, and writes it still");
    assert_eq!(read_ledger(&pool).1, text);
}

#[test]
fn a_coordinator_started_again_joins_its_own_devices_as_they_are_and_records_one_not_back_as_left()
{
    let pool = Pool::new("not-back");
    let start = pool.start_in("workstation", Some(&steady_address()), None, brief());
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let mut laptop = joined(&pool, "laptop", &at, brief());
    ledger_of(&pool, 1);
    kill(&mut first);
    // The laptop does not come back.
    laptop.child.kill().unwrap();
    laptop.child.wait().unwrap();

    // Started again with a device of its own more, and its first offering more memory.
    let mut own = brief();
    own.offers[0].memory_bytes = 12 << 30;
    own.offers.push(offer("workstation", 1, 2 << 30));
    let start = pool.start_in("workstation", Some(&at), None, own);
    let restarted = Instant::now();
    let (mut second, _) = coordinator_from(Program::command(Some(&start)));
    second.says("its own devices differ from the ledger's: 2 changes");
    second.says("awaits `laptop`");
    let workstation = || Some(reported("workstation", Trust::Owner, 30.0));
    assert_eq!(
        changes(&ledger_of(&pool, 3))[1..],
        [
            (workstation(), device("workstation", 0), true),
            (workstation(), device("workstation", 1), true),
        ]
    );
    // The laptop, gone past its grace from the moment the coordinator took up the ledger.
    let ledger = ledger_of(&pool, 4);
    assert!(
        restarted.elapsed() >= Duration::from_millis(4900),
        "{:?}",
        restarted.elapsed()
    );
    assert_eq!(changes(&ledger)[3], (None, device("laptop", 0), false));
    second.says("`laptop` did not join again within its grace");
    // On its notice, the leave of both its own devices.
    let (status, _) = second.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", second.said);
    let (ledger, text) = read_ledger(&pool);
    assert_eq!(
        changes(&ledger)[4..],
        [
            (None, device("workstation", 0), false),
            (None, device("workstation", 1), false),
        ]
    );
    assert_eq!(
        mag_mortar::Pool::replay(&ledger)
            .unwrap()
            .ledger()
            .to_lines(),
        text
    );
}

/// A join whose ledger line cannot be written is never told `Joined`: the coordinator stops with
/// status 3, and the member, told nothing, dials again. The line is made unwritable as for a
/// leave, by `prlimit`.
#[cfg(target_os = "linux")]
#[test]
fn a_join_is_not_told_joined_until_its_ledger_line_is_written() {
    use std::os::unix::process::CommandExt;

    let pool = Pool::new("join-unwritten");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let mut command = Program::command(Some(&start));
    // SAFETY: signal(2) is async-signal-safe, and SIG_IGN is kept across exec.
    unsafe {
        command.pre_exec(|| {
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            Ok(())
        });
    }
    let (mut coordinating, at) = coordinator_from(command);
    let (_, text) = read_ledger(&pool);
    let limit_to = libc::rlimit {
        rlim_cur: text.len() as libc::rlim_t,
        rlim_max: text.len() as libc::rlim_t,
    };
    // SAFETY: prlimit(2) on the child this test started, with a limit that lives in this frame.
    let set = unsafe {
        libc::prlimit(
            coordinating.child.id() as libc::pid_t,
            libc::RLIMIT_FSIZE,
            &limit_to,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(set, 0, "{}", std::io::Error::last_os_error());

    let start = pool.start_in("laptop", None, Some(&at), description());
    let mut laptop = Program::start(Some(&start));
    laptop.says("asks to join the pool");
    let (status, _) = coordinating.exits(HUNG);
    assert_eq!(status.code(), Some(3), "{:#?}", coordinating.said);
    laptop.says("the control channel ended");
    assert!(!laptop.said("joined the pool"), "{:#?}", laptop.said);
    assert_eq!(read_ledger(&pool).1, text);
}

#[test]
fn a_member_that_cannot_reach_the_coordinator_dials_again_less_and_less_often() {
    let pool = Pool::new("backoff");
    // An address no one answers at: a port bound, then let go, where no other socket of this
    // machine's is given it meanwhile.
    let address = steady_address();
    let start = pool.start("server", None, Some(&address));
    let mut program = Program::start(Some(&start));
    program.says_times("is not reached", 3);
    let (status, _) = program.terminate(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", program.said);
    let waits: Vec<&str> = program
        .said
        .iter()
        .filter_map(|l| l.split("dialling again in ").nth(1))
        .collect();
    assert_eq!(
        waits[..3],
        ["0.25 s", "0.5 s", "1 s"],
        "{:#?}",
        program.said
    );
}

// What is placed, said to the members, and the channels it lets them open to each other.

/// Opens a channel to the coordinator at `at` on `credentials`, for `job`, and says nothing.
fn open_on(credentials: Credentials, at: &str, job: &str) -> Speaks {
    Speaks::new(
        TlsLink::new(credentials)
            .unwrap()
            .with_silence(Some(HUNG))
            .open("workstation", at, job)
            .unwrap(),
    )
}

/// A channel a test opens to the coordinator, speaking for a member: on a control channel it
/// says `Control::Alive` on a thread of its own each half second the test says nothing, as a
/// member does, so that the coordinator does not end it for its silence.
struct Speaks {
    sending: Speaking,
    receiving: mag_mar::TlsReceiver,
}

/// Its sending half, which the thread says `Alive` on.
struct Speaking {
    half: Arc<Mutex<(Option<mag_mar::TlsSender>, Instant)>>,
    peer: mag_mar::Identity,
    job: String,
}

impl Speaks {
    fn new(channel: mag_mar::TlsChannel) -> Speaks {
        let (peer, job) = (channel.peer().clone(), channel.job().to_string());
        let (sending, receiving) = channel.split();
        let half = Arc::new(Mutex::new((Some(sending), Instant::now())));
        if job == CONTROL {
            let weak = Arc::downgrade(&half);
            thread::spawn(move || {
                loop {
                    thread::sleep(Duration::from_millis(100));
                    let Some(half) = weak.upgrade() else { return };
                    let mut half = half.lock().unwrap();
                    if half.1.elapsed() < Duration::from_millis(500) {
                        continue;
                    }
                    let Some(sending) = half.0.as_mut() else {
                        return;
                    };
                    if sending.send_word(&Control::Alive).is_err() {
                        return;
                    }
                    half.1 = Instant::now();
                }
            });
        }
        Speaks {
            sending: Speaking { half, peer, job },
            receiving,
        }
    }
}

impl ChannelEnd for Speaking {
    fn peer(&self) -> &mag_mar::Identity {
        &self.peer
    }
    fn job(&self) -> &str {
        &self.job
    }
    fn rate(&self) -> mag_mar::Rate {
        mag_mar::Rate::default()
    }
}

impl Sender for Speaking {
    fn send(&mut self, header: &[u8], body: &[u8]) -> Result<(), LinkError> {
        let mut half = self.half.lock().unwrap();
        half.0
            .as_mut()
            .ok_or(LinkError::Closed)?
            .send(header, body)?;
        half.1 = Instant::now();
        Ok(())
    }
    fn close(self) -> Result<(), LinkError> {
        let sending = self.half.lock().unwrap().0.take();
        sending.map_or(Ok(()), Sender::close)
    }
}

impl ChannelEnd for Speaks {
    fn peer(&self) -> &mag_mar::Identity {
        self.sending.peer()
    }
    fn job(&self) -> &str {
        self.sending.job()
    }
    fn rate(&self) -> mag_mar::Rate {
        self.receiving.rate()
    }
}

impl Sender for Speaks {
    fn send(&mut self, header: &[u8], body: &[u8]) -> Result<(), LinkError> {
        self.sending.send(header, body)
    }
    fn close(self) -> Result<(), LinkError> {
        self.sending.close()
    }
}

impl Receiver for Speaks {
    fn recv(&mut self) -> Result<mag_mar::Incoming, LinkError> {
        self.receiving.recv()
    }
    fn read_body(&mut self, into: &mut [u8]) -> Result<(), LinkError> {
        self.receiving.read_body(into)
    }
}

impl Channel for Speaks {
    type SendHalf = Speaking;
    type ReceiveHalf = mag_mar::TlsReceiver;
    fn split(self) -> (Speaking, mag_mar::TlsReceiver) {
        (self.sending, self.receiving)
    }
}

/// Opens a control channel on `credentials` and says `word` on it.
fn say_on(credentials: Credentials, at: &str, word: &Control) -> Speaks {
    let mut channel = open_on(credentials, at, CONTROL);
    channel.send_word(word).unwrap();
    channel
}

/// The same, as a join the coordinator takes while nothing is placed on the member: it says
/// `Joined` next, then that nothing is placed.
fn join_on(credentials: Credentials, at: &str, word: &Control) -> Speaks {
    let mut channel = say_on(credentials, at, word);
    told_joined(&mut channel, NOTHING_PLACED);
    channel
}

/// `join`, saying the runner of `work` it holds live, running `parts`: what a member whose
/// program was not started again says when it joins again.
fn running(join: Control, work: &mag_by::Work, parts: &[&str]) -> Control {
    let Control::Join {
        member,
        offers,
        port,
        ..
    } = join
    else {
        panic!("not a join: {join:?}");
    };
    Control::Join {
        member,
        offers,
        port,
        runs: vec![mag_by::Runs {
            job: work.graph.job.name.clone(),
            submission: work.submission,
            arrangement: work.arrangement,
            parts: parts.iter().map(|p| p.to_string()).collect(),
        }],
    }
}

/// `name`'s join with its device 0, of `memory_bytes`, answering at `port` if given.
fn join_with(name: &str, trust: Trust, memory_bytes: u64, port: Option<u16>) -> Control {
    Control::Join {
        member: member(name, trust, PATIENT),
        offers: vec![offer(name, 0, memory_bytes)],
        port,
        runs: vec![],
    }
}

/// A job of two parts, the first pinned to the server and the second to the laptop, the data
/// kept at `site` so that both may hold it.
fn two_parts(pool: &Pool, job: &str) -> PathBuf {
    two_parts_on(pool, job, ["server", "laptop"])
}

/// A job of two parts, pinned to the members `on`, the data kept at `site`.
fn two_parts_on(pool: &Pool, job: &str, on: [&str; 2]) -> PathBuf {
    let part = |name: &str, member: &str| {
        serde_json::json!({
            "name": name,
            "unit": { "name": name, "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "exact",
            "pin": { "member": member }
        })
    };
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [part("split", on[0]), part("sum", on[1])],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "split", "dtype": "f32", "bytes": 4096 },
            { "from": "split", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let path = pool.dir.join(format!("{job}.json"));
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// The coordinator's timer: with a job waiting and nothing else happening, a tick is written
/// within its seconds, and is in the ledger file, synced, when it is read; with no job waiting,
/// none.
#[test]
fn a_coordinator_ticks_while_a_job_waits_and_not_once_none_does() {
    let pool = Pool::new("ticks");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (_coordinating, _) = coordinator_from(Program::command(Some(&start)));
    let ticks = || {
        read_ledger(&pool)
            .0
            .entries
            .into_iter()
            .filter(|e| e.change == Change::Tick)
            .collect::<Vec<_>>()
    };
    // Its seconds after the submission, by the ledger's own times: never sooner, and three more at
    // the most, one time in five at the worst.
    let seconds = Duration::from_secs_f64(mag_mar::coordinator::TICK_SECONDS);
    within(seconds + Duration::from_secs(3), || {
        // Pinned to a member the pool does not hold: it waits.
        let graph = two_parts_on(&pool, "waits", ["nobody", "nobody"]);
        let before = ticks().len();
        assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(3));
        let limit = Instant::now() + HUNG;
        while ticks().len() == before {
            assert!(Instant::now() < limit, "no tick");
            thread::sleep(Duration::from_millis(100));
        }
        let (read, _) = read_ledger(&pool);
        let submitted = (read.entries.iter().rev())
            .find(|e| matches!(e.change, Change::Submit { .. }))
            .unwrap()
            .at;
        let ticked = Duration::from_secs_f64(ticks()[before].at - submitted);
        assert!(ticked >= seconds - Duration::from_millis(500), "{ticked:?}");
        assert_eq!(door(&start, &["end", "waits"]).code, Some(0));
        ticked
    });
    // Ended, nothing waits: no tick follows over more than its seconds.
    let after = ticks();
    thread::sleep(Duration::from_secs_f64(
        mag_mar::coordinator::TICK_SECONDS + 1.0,
    ));
    assert_eq!(ticks(), after);
}

#[test]
fn the_coordinator_tells_each_member_what_is_placed_on_it_and_whom_it_shares_it_with() {
    let pool = Pool::new("placed");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let (on_server, on_laptop) = (pool.credentials("server"), pool.credentials("laptop"));
    let (server_serial, laptop_serial) = (
        on_server.identity().serial_hex(),
        on_laptop.identity().serial_hex(),
    );
    let mut server = join_on(
        on_server,
        &at,
        &join_with("server", Trust::Owner, 16 << 30, Some(7070)),
    );
    let mut laptop = join_on(
        on_laptop,
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );

    // Placed on both: each is told the job, where each part is, and the other member, where it
    // answers and the certificate it joined on. Each was told nothing was placed as it joined.
    // The server is announced at the address its channel came from, with the port it gave.
    let graph = two_parts(&pool, "two");
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    let arrangement = Arrangement {
        job: "two".into(),
        places: vec![
            Place::On(device("server", 0)),
            Place::On(device("laptop", 0)),
        ],
        counts: Vec::new(),
    };
    assert_eq!(
        server.word().unwrap(),
        Control::Placed {
            jobs: vec![arrangement.clone()],
            peers: vec![Announced {
                member: "laptop".into(),
                address: None,
                serial: laptop_serial,
                trust: Trust::Site,
            }],
            blobs: vec![],
            items_held: vec![],
            work: vec![],
        }
    );
    assert_eq!(
        laptop.word().unwrap(),
        Control::Placed {
            jobs: vec![arrangement],
            peers: vec![Announced {
                member: "server".into(),
                address: Some("127.0.0.1:7070".into()),
                serial: server_serial,
                trust: Trust::Owner,
            }],
            blobs: vec![],
            items_held: vec![],
            work: vec![],
        }
    );
    coordinating.says("tells `server` what is placed on it: 1 jobs, shared with `laptop`");

    // Ended: nothing is placed on either, and each is told so.
    assert_eq!(door(&start, &["end", "two"]).code, Some(0));
    for channel in [&mut server, &mut laptop] {
        assert_eq!(channel.word().unwrap(), NOTHING_PLACED);
    }
}

/// Gives the start file at `start` a state directory in the pool's directory: its path.
fn with_state(pool: &Pool, start: &Path) -> PathBuf {
    let mut s = Start::from_json(&std::fs::read_to_string(start).unwrap()).unwrap();
    let state = pool.dir.join(format!("state-{}", s.member));
    s.state_directory = Some(path(&state).into());
    std::fs::write(start, s.to_json()).unwrap();
    state
}

#[test]
fn a_jobs_data_handed_in_at_the_door_is_kept_by_the_coordinator_by_hash() {
    let pool = Pool::new("hand-in");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let state = with_state(&pool, &start);
    let (mut coordinating, _) = coordinator_from(Program::command(Some(&start)));
    coordinating.says(&format!("keeps blobs in {}", path(&state.join("blobs"))));
    let graph = two_parts_on(&pool, "two", ["workstation", "workstation"]);
    let item = |name: &str, byte: u8, n: usize| {
        let p = pool.dir.join(name);
        write_item(&p, &vec![byte; n]);
        p
    };
    let (a, b, short) = (
        item("a", 1, 4096),
        item("b", 2, 4096),
        item("short", 3, 4095),
    );

    // An item of another size: refused, nothing in the ledger.
    let refused = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&short),
        ],
    );
    assert_eq!(refused.code, Some(4), "{}", refused.said);
    assert!(
        matches!(
            &refused.answer,
            Some(DoorAnswer::Refused {
                refusal: DoorRefusal::Data { reason }
            }) if reason.contains("its tensor is U8, and the input's edges carry F32")
        ),
        "{:?}",
        refused.answer
    );
    assert!(status_at(&start).jobs.is_empty());

    // Its items in order: kept, each under its hash.
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&b),
            "--item",
            "numbers",
            path(&a),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("keeps the job `two`'s data: 2 items, 0 weights handed in");
    for bytes in [vec![1; 4096], vec![2; 4096]] {
        let hash = mag_mar::store::hash_of(&bytes);
        let kept = state.join("blobs").join(&hash["sha256:".len()..]);
        assert_eq!(std::fs::read(&kept).unwrap(), bytes);
    }
}

#[test]
fn a_member_whose_part_reads_the_data_is_told_the_coordinator_holds_it() {
    let pool = Pool::new("told-holder");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let on_laptop = pool.credentials("laptop");
    let mut laptop = join_on(
        on_laptop,
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let (a, b) = (pool.dir.join("a"), pool.dir.join("b"));
    write_item(&a, &[1; 4096]);
    write_item(&b, &[2; 4096]);
    // `split` on the laptop reads the items; `sum`, on the coordinator, reads nothing from it.
    let graph = two_parts_on(&pool, "two", ["laptop", "workstation"]);
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&b),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let holding = |bytes: &[u8]| Holding {
        job: "two".into(),
        hash: mag_mar::store::hash_of(bytes),
        bytes: 4096,
        keep: Trust::Site,
        holder: "workstation".into(),
        reader: "laptop".into(),
    };
    let mut expected = vec![holding(&[1; 4096]), holding(&[2; 4096])];
    expected.sort();
    let mag_mar::placed::Placed {
        jobs,
        peers,
        blobs,
        work,
    } = placed_of(laptop.word().unwrap());
    assert_eq!(jobs.len(), 1);
    assert_eq!(blobs, expected);
    // Its work: the graph, the two items by hash, and both pending.
    assert_eq!(work.len(), 1);
    assert_eq!(work[0].graph.job.name, "two");
    assert_eq!(work[0].items[0].items.len(), 2);
    assert_eq!(work[0].pending, [0, 1]);
    assert_eq!(peers.len(), 1, "{peers:?}");
    assert_eq!(peers[0].member, "workstation");
    assert_eq!(peers[0].trust, Trust::Owner);
    assert_eq!(peers[0].address.as_deref(), Some(at.as_str()));
}

/// Two items of 4096 bytes in the pool's directory, `a` of 1s and `b` of 2s: their paths.
fn two_items(pool: &Pool) -> (PathBuf, PathBuf) {
    let (a, b) = (pool.dir.join("a"), pool.dir.join("b"));
    write_item(&a, &[1; 4096]);
    write_item(&b, &[2; 4096]);
    (a, b)
}

#[test]
fn a_member_fetches_the_items_its_part_reads_from_the_coordinator_and_keeps_them_checked() {
    let pool = Pool::new("fetches");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    let laptop_state = with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    let (a, b) = two_items(&pool);
    let graph = two_parts_on(&pool, "two", ["laptop", "workstation"]);
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&b),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    for bytes in [vec![1; 4096], vec![2; 4096]] {
        let hash = mag_mar::store::hash_of(&bytes);
        laptop.says(&format!(
            "fetched {hash}, 4096 bytes, for the job `two` from `workstation`"
        ));
        coordinating.says(&format!(
            "gives `laptop` {hash}, 4096 bytes, for the job `two`"
        ));
        let kept = laptop_state.join("blobs").join(&hash["sha256:".len()..]);
        assert_eq!(std::fs::read(&kept).unwrap(), bytes);
    }
}

/// The reports of `member` in `ledger`, each with the rate it states, in order.
fn rates_reported(ledger: &Ledger, member: &str) -> Vec<(Member, Option<f64>)> {
    ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Report { member: m } if m.name == member => {
                Some((m.clone(), m.fetch_bytes_per_second))
            }
            _ => None,
        })
        .collect()
}

/// The rate the joins of `member` in `ledger` state, one for each device joined, in order.
fn join_rates(ledger: &Ledger, member: &str) -> Vec<Option<f64>> {
    ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Join { member: m, offer } if offer.device.member == member => {
                Some(m.as_ref().and_then(|m| m.fetch_bytes_per_second))
            }
            _ => None,
        })
        .collect()
}

/// The rate a member program says it timed its probe at, from its line saying so.
fn probe_rate(program: &mut Program) -> f64 {
    let line = program.says("timed a probe of 8000000 bytes from the coordinator `workstation`");
    let (_, after) = line.split_once("it states ").unwrap();
    after.split(' ').next().unwrap().parse().unwrap()
}

/// Whether `a` and `b` are one rate, as JSON carries it: the ledger's reader may round the last
/// digit of a float.
fn same_rate(a: f64, b: f64) -> bool {
    (a - b).abs() <= a.abs() * 1e-12
}

/// The files in the directory `dir`.
fn files(dir: &Path) -> Vec<PathBuf> {
    dir.read_dir().unwrap().map(|e| e.unwrap().path()).collect()
}

#[test]
fn a_programs_first_join_states_its_probes_rate_and_nothing_else_of_the_probe_is_kept() {
    let pool = Pool::new("probe");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let coordinator_state = with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    let laptop_state = with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    // Before its first join, it timed one probe of 8 MB from the coordinator, which made it and
    // gave it on the probe channel's own thread.
    let probed = probe_rate(&mut laptop);
    assert!(probed > 0.0, "{probed}");
    laptop.says("joined the pool");
    coordinating.says("gives `laptop` a probe of 8000000 bytes made here, on its probe channel's");
    // Its join states it: the ledger's one record of the probe.
    let (ledger, text) = read_ledger(&pool);
    let rates = join_rates(&ledger, "laptop");
    assert_eq!(rates.len(), 1, "{:#?}", ledger.entries);
    assert!(
        rates[0].is_some_and(|r| same_rate(r, probed)),
        "{rates:?}, and it timed {probed}"
    );
    // Nothing else: its one join, no report, no blob, and no probe; and nothing in either store.
    assert_eq!(ledger.entries.len(), 1, "{:#?}", ledger.entries);
    assert!(!text.contains("probe"), "{text}");
    assert!(files(&laptop_state.join("blobs")).is_empty());
    assert!(files(&coordinator_state.join("blobs")).is_empty());
    // The coordinator's own member states no rate: it probes nothing of its own (below).
    assert_eq!(
        ledger.members,
        [reported("workstation", Trust::Owner, 30.0)]
    );

    // It fetches the job's items, 8 KiB, far short of the probe's 8 MB: the probe's rate stands,
    // however far the rounds' rate is from it, and nothing more is said or written of the rate.
    let (a, b) = two_items(&pool);
    let graph = two_parts_on(&pool, "two", ["laptop", "workstation"]);
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&b),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says_times("fetched sha256:", 2);
    coordinating.says("`two` is done");
    assert!(
        !laptop.says_within("says it fetches at", Duration::from_millis(500)),
        "{:#?}",
        laptop.said
    );
    let (ledger, _) = read_ledger(&pool);
    assert!(rates_reported(&ledger, "laptop").is_empty());
    assert_eq!(join_rates(&ledger, "laptop"), rates);
    let held = status_at(&start)
        .members
        .into_iter()
        .find(|m| m.name == "laptop")
        .unwrap();
    assert!(
        held.fetch_bytes_per_second
            .is_some_and(|r| same_rate(r, probed))
    );
    // Of all the coordinator said until it ended: it timed no probe, and gave one, the laptop's.
    let (status, _) = coordinating.terminate(HUNG);
    assert!(status.success(), "{:#?}", coordinating.said);
    let probes: Vec<&String> = coordinating
        .said
        .iter()
        .filter(|l| l.contains(" a probe"))
        .collect();
    assert_eq!(probes.len(), 1, "{probes:#?}");
    assert!(probes[0].contains("gives `laptop` a probe"), "{probes:#?}");
}

#[test]
fn a_program_whose_probe_failed_joins_stating_no_rate_and_says_the_rate_of_its_first_round() {
    let pool = Pool::new("probe-failed");
    // The stand-in refuses the probe channel, as a member that does not coordinate does.
    let (link, at, mut control, mut laptop, state) = joined_to_stand_in(&pool, "laptop");
    laptop.says("did not time a probe from the coordinator `workstation`");
    assert!(
        laptop.said("it joins stating no fetch rate until its own fetches have kept blobs"),
        "{:#?}",
        laptop.said
    );
    // Its join stated no rate; told a blob the stand-in holds, it fetches it, and says the rate
    // its first round kept it at, as the probe would have been until the rounds had kept 8 MB.
    let blob = vec![7u8; 1 << 16];
    let hash = mag_mar::store::hash_of(&blob);
    let placed = Control::Placed {
        jobs: vec![Arrangement {
            job: "two".into(),
            places: vec![Place::On(device("laptop", 0))],
            counts: Vec::new(),
        }],
        peers: vec![Announced {
            member: "workstation".into(),
            address: Some(at.clone()),
            serial: "01".into(),
            trust: Trust::Owner,
        }],
        blobs: vec![Holding {
            job: "two".into(),
            hash: hash.clone(),
            bytes: blob.len() as u64,
            keep: Trust::Site,
            holder: "workstation".into(),
            reader: "laptop".into(),
        }],
        items_held: vec![],
        work: vec![],
    };
    control.send_word(&placed).unwrap();
    let mut channel = accept_within(&link, &["laptop"]);
    assert_eq!(channel.job(), "two");
    assert_eq!(
        channel.recv_word::<Fetch>().unwrap(),
        Fetch::Ask { hash: hash.clone() }
    );
    let word = Fetch::Blob {
        hash: hash.clone(),
        bytes: blob.len() as u64,
    };
    channel
        .send(&serde_json::to_vec(&word).unwrap(), &blob)
        .unwrap();
    let said = laptop.says("says it fetches at ");
    match control.word().unwrap() {
        Control::FetchRate { bytes_per_second } => {
            assert!(bytes_per_second > 0.0, "{bytes_per_second}");
            assert!(
                said.contains(&format!("fetches at {bytes_per_second} bytes a second")),
                "{said}"
            );
        }
        other => panic!("{other:?}"),
    }
    assert!(state.join("blobs").join(&hash[7..]).exists());
}

/// A stand-in for the coordinator serves a member program's probe itself, after `wait`, so that
/// the rate the program states can be bounded from both sides; it cuts the control channel after
/// `Joined`, and takes the program's dial again.
#[test]
fn a_probe_is_timed_from_its_ask_and_a_dial_again_states_its_rate_and_probes_no_more() {
    const WAIT: Duration = Duration::from_millis(400);
    let pool = Pool::new("probe-once");
    let link = Arc::new(TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap());
    let address = link.local_addr().unwrap().to_string();
    let start = pool.start("server", None, Some(&address));
    let mut program = Program::start(Some(&start));
    let join_rate = |channel: &mut mag_mar::TlsChannel| match channel.word() {
        Ok(Control::Join { member, .. }) => member.fetch_bytes_per_second,
        other => panic!("{other:?}"),
    };

    // Its control channel first, then the probe channel, on which it asks for 8 MB.
    let mut control = accepted(&link);
    assert_eq!(control.job(), CONTROL);
    let began = Instant::now();
    let mut probe = accepted(&link);
    assert_eq!(probe.job(), PROBE);
    assert_eq!(
        probe.recv_word::<Fetch>().unwrap(),
        Fetch::Probe {
            bytes: mag_mar::member::PROBE_BYTES
        }
    );
    // Answered after a wait, which its time includes: it times the probe from its ask.
    thread::sleep(WAIT);
    let bytes = mag_mar::member::PROBE_BYTES;
    let word = Fetch::Probed { bytes };
    probe
        .send(
            &serde_json::to_vec(&word).unwrap(),
            &vec![0; bytes as usize],
        )
        .unwrap();
    let _ = probe.close();
    let rate = join_rate(&mut control).expect("its join states the probe's rate");
    let took = began.elapsed().as_secs_f64();
    assert!(
        rate >= bytes as f64 / took,
        "{rate}, {bytes} bytes in {took} s"
    );
    assert!(
        rate <= bytes as f64 / WAIT.as_secs_f64(),
        "{rate}, and the probe waited {WAIT:?}"
    );
    control
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    program.says("joined the pool");

    // Cut: it dials again, and its next channel is its control channel again, with no probe
    // before it, and its join states the rate it said.
    drop(control);
    let mut control = accepted(&link);
    assert_eq!(control.job(), CONTROL);
    assert_eq!(join_rate(&mut control), Some(rate));
    control
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    program.says_times("joined the pool", 2);
    // One probe in all, timed: none tried on the dial again, which would have said it failed, no
    // one taking its channel here, before it joined again.
    assert_eq!(
        program
            .said
            .iter()
            .filter(|l| l.contains(" a probe"))
            .count(),
        1,
        "{:#?}",
        program.said
    );
    let (status, _) = program.terminate(HUNG);
    assert_eq!(control.word().unwrap(), Control::Leave);
    assert_eq!(status.code(), Some(0), "{:#?}", program.said);
}

/// The designer's first condition: the coordinator sends a probe on the probe channel's own
/// thread, not on the thread that keeps the pool and writes the ledger, nor on the one that takes
/// channels. A probe asked for and not read holds its sender at the socket, 8 MB being more than
/// the sockets hold, and meanwhile the door answers and another member joins.
#[test]
fn a_probe_its_member_does_not_read_holds_neither_the_door_nor_a_join() {
    let pool = Pool::new("probe-held");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let mut probe = open_on(pool.credentials("laptop"), &at, PROBE);
    let bytes = mag_mar::member::PROBE_BYTES;
    probe.send_word(&Fetch::Probe { bytes }).unwrap();
    // The door answers, within a bound, and the server's program joins, its own probe given it.
    let (tx, answered) = mpsc::channel();
    {
        let start = start.clone();
        thread::spawn(move || {
            let _ = tx.send(status_at(&start));
        });
    }
    let status = answered
        .recv_timeout(HUNG)
        .expect("the door did not answer while a probe was sent");
    assert_eq!(status.members.len(), 1, "{status:?}");
    let _server = joined(&pool, "server", &at, description());
    coordinating.says("gives `server` a probe of 8000000 bytes");
    // All the while the laptop's probe was not given whole.
    assert!(
        !coordinating.says_within("gives `laptop` a probe", Duration::from_millis(300)),
        "{:#?}",
        coordinating.said
    );
    // Read, it is given, and closed.
    let incoming = probe.frame().unwrap();
    assert_eq!(
        serde_json::from_slice::<Fetch>(&incoming.header).unwrap(),
        Fetch::Probed { bytes }
    );
    assert_eq!(incoming.body, bytes);
    let mut body = vec![1; bytes as usize];
    probe.read_body(&mut body).unwrap();
    assert!(body.iter().all(|&b| b == 0));
    assert!(matches!(probe.frame(), Err(LinkError::Closed)));
    coordinating.says("gives `laptop` a probe of 8000000 bytes");
}

/// The coordinator gives at most `PROBES_AT_ONCE` probes at once: with that many asked and not
/// read, one more is refused at once, and once one of them is read whole, a probe is given again.
#[test]
fn a_probe_past_the_most_given_at_once_is_refused_until_one_is_read() {
    let pool = Pool::new("probes-at-once");
    let (mut coordinating, at) = coordinator(&pool);
    let bytes = mag_mar::member::PROBE_BYTES;
    let ask = || {
        let mut probe = open_on(pool.credentials("laptop"), &at, PROBE);
        probe.send_word(&Fetch::Probe { bytes }).unwrap();
        probe
    };
    let mut held: Vec<_> = (0..mag_mar::placed::PROBES_AT_ONCE)
        .map(|_| ask())
        .collect();
    // One more is refused as it is taken, before any word: read, with nothing written to a
    // channel the coordinator closes unread.
    let mut one_more = open_on(pool.credentials("laptop"), &at, PROBE);
    match one_more.recv_word::<Refused>() {
        Ok(why) => assert!(why.reason.contains("at most"), "{why:?}"),
        other => panic!("{other:?}"),
    }
    coordinating.says("refuses `laptop`'s probe: the coordinator gives at most");
    // One read whole frees its place.
    let first = &mut held[0];
    let incoming = first.frame().unwrap();
    let mut body = vec![1; incoming.body as usize];
    first.read_body(&mut body).unwrap();
    assert!(matches!(first.frame(), Err(LinkError::Closed)));
    let limit = Instant::now() + HUNG;
    loop {
        // The ask may meet a channel refused and closed already: tried again, as a refusal is.
        let mut again = open_on(pool.credentials("laptop"), &at, PROBE);
        let _ = again.send_word(&Fetch::Probe { bytes });
        // Refused while the first one's thread has yet to give its place back.
        let answer = again
            .frame()
            .map(|i| serde_json::from_slice::<Fetch>(&i.header));
        if let Ok(Ok(Fetch::Probed { bytes: given })) = answer {
            assert_eq!(given, bytes);
            break;
        }
        assert!(Instant::now() < limit, "no probe given again: {answer:?}");
        thread::sleep(Duration::from_millis(20));
    }
}

/// A probe of more than the coordinator gives, of none, or any other word on a probe channel, is
/// refused and the channel closed; and a member that does not coordinate refuses a probe channel.
#[test]
fn a_probe_of_more_than_the_coordinator_gives_or_another_word_is_refused() {
    let pool = Pool::new("probe-refused");
    let (mut coordinating, at) = coordinator(&pool);
    fn refused(channel: &mut impl Receiver) -> Refused {
        match channel.recv_word::<Refused>() {
            Ok(refused) => refused,
            other => panic!("{other:?}"),
        }
    }
    let most = mag_mar::member::PROBE_BYTES;
    for bytes in [most + 1, 0] {
        let mut probe = open_on(pool.credentials("laptop"), &at, PROBE);
        probe.send_word(&Fetch::Probe { bytes }).unwrap();
        let why = refused(&mut probe);
        assert!(!why.until_told, "{why:?}");
        assert!(why.reason.contains(&format!("{bytes} bytes")), "{why:?}");
    }
    let mut probe = open_on(pool.credentials("laptop"), &at, PROBE);
    probe
        .send_word(&Fetch::Ask {
            hash: "sha256:00".into(),
        })
        .unwrap();
    assert!(refused(&mut probe).reason.contains("only ask for a probe"));
    coordinating.says("refuses `laptop`'s probe: on a probe channel it may only ask for a probe");
    // A member that answers others refuses one.
    let server_at = steady_address();
    let server_start = pool.start_in("server", Some(&server_at), Some(&at), description());
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let mut probe = TlsLink::new(pool.credentials("laptop"))
        .unwrap()
        .open("server", &server_at, PROBE)
        .unwrap();
    assert!(
        refused(&mut probe)
            .reason
            .contains("only the coordinator serves a probe")
    );
    assert!(matches!(probe.frame(), Err(LinkError::Closed)));
}

#[test]
fn a_rate_a_joined_member_says_is_written_as_its_report_once_for_each_rate() {
    let pool = Pool::new("rate-report");
    let (mut coordinating, at) = coordinator(&pool);
    let rate = |bytes_per_second: f64| Control::FetchRate { bytes_per_second };
    // Said before the join on its channel: not taken, and the join states no rate.
    let mut server = open_on(pool.credentials("server"), &at, CONTROL);
    server.send_word(&rate(1e6)).unwrap();
    server
        .send_word(&join_with("server", Trust::Owner, 16 << 30, None))
        .unwrap();
    told_joined(&mut server, NOTHING_PLACED);
    let mut laptop = join_on(
        pool.credentials("laptop"),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    coordinating.says("`laptop` joined");
    let before = read_ledger(&pool).0.entries.len();
    laptop.send_word(&rate(16e6)).unwrap();
    coordinating.says("`laptop` fetches at 16000000 bytes a second: its report written");
    // The rate the pool holds already, and rates not above 0: nothing written.
    laptop.send_word(&rate(16e6)).unwrap();
    laptop.send_word(&rate(0.0)).unwrap();
    laptop.send_word(&rate(-1.0)).unwrap();
    coordinating.says("`laptop` says it fetches at -1 bytes a second: not taken");
    // Another, written; the words between were taken before it, in order.
    laptop.send_word(&rate(2.8e6)).unwrap();
    coordinating.says("`laptop` fetches at 2800000 bytes a second: its report written");
    let (ledger, text) = read_ledger(&pool);
    let after = &ledger.entries[before..];
    assert_eq!(after.len(), 2, "{after:#?}");
    for (e, want) in after.iter().zip([16e6, 2.8e6]) {
        let Change::Report { member: m } = &e.change else {
            panic!("{e:#?}");
        };
        // The member as the pool holds it, with the rate.
        assert_eq!(
            m,
            &Member {
                fetch_bytes_per_second: Some(want),
                ..member("laptop", Trust::Site, PATIENT)
            }
        );
        // A report weighs no move.
        assert_eq!(
            e.record.event,
            Event::Reported {
                member: "laptop".into()
            }
        );
        assert!(e.record.candidates.iter().all(|c| c.moved.is_empty()));
    }
    assert!(rates_reported(&ledger, "server").is_empty());
    assert!(ledger.entries.iter().all(|e| {
        match &e.change {
            Change::Join { member, .. } => member
                .as_ref()
                .is_none_or(|m| m.fetch_bytes_per_second.is_none()),
            _ => true,
        }
    }));
    // The ledger replays, its reports with it.
    let replayed = mag_mortar::Pool::replay(&ledger).unwrap();
    assert_eq!(replayed.ledger().to_lines(), text);
    let held = replayed.describe().members;
    let laptop = held.iter().find(|m| m.name == "laptop").unwrap();
    assert_eq!(laptop.fetch_bytes_per_second, Some(2.8e6));
}

#[test]
fn the_holder_gives_a_blob_only_to_a_reader_named_for_it() {
    let pool = Pool::new("gives");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let on_laptop = pool.credentials("laptop");
    let mut laptop = join_on(
        on_laptop.clone(),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let on_server = pool.credentials("server");
    let _server = join_on(
        on_server.clone(),
        &at,
        &join_with("server", Trust::Owner, 16 << 30, None),
    );
    let (a, b) = two_items(&pool);
    // `split` on the laptop reads the items; `sum` on the server reads none.
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&b),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    assert_eq!(placed_of(laptop.word().unwrap()).blobs.len(), 2);
    let a_hash = mag_mar::store::hash_of(&[1; 4096]);

    // The laptop, named its reader: given it, its bytes in the body.
    let mut channel = open_on(on_laptop.clone(), &at, "two");
    channel
        .send_word(&Fetch::Ask {
            hash: a_hash.clone(),
        })
        .unwrap();
    let incoming = channel.frame().unwrap();
    assert_eq!(
        serde_json::from_slice::<Fetch>(&incoming.header).unwrap(),
        Fetch::Blob {
            hash: a_hash.clone(),
            bytes: 4096
        }
    );
    let mut body = vec![0; 4096];
    channel.read_body(&mut body).unwrap();
    assert_eq!(body, vec![1; 4096]);
    // A blob it is not named a reader of: not given, and said why; the channel stays open.
    let other = mag_mar::store::hash_of(b"other");
    channel
        .send_word(&Fetch::Ask {
            hash: other.clone(),
        })
        .unwrap();
    match channel.recv_word::<Fetch>().unwrap() {
        Fetch::NotGiven { hash, reason } => {
            assert_eq!(hash, other);
            assert!(reason.contains("is not named a reader"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    coordinating.says(&format!("does not give `laptop` {other}"));
    channel.close().unwrap();

    // The server, which holds a part but reads none of the coordinator's blobs: its channel is
    // taken, for the results it sends; a word that is neither an ask nor a tensor closes it,
    // refused for good.
    let mut channel = open_on(on_server, &at, "two");
    channel.send_word(&Control::Leave).unwrap();
    let why = refused(&mut channel);
    assert!(!why.until_told, "{why:?}");
    coordinating.says("`server` said what is neither an ask for a blob nor a tensor");
    // The laptop on another certificate: refused as it opens, until it is told otherwise.
    let why = refused(&mut open_on(pool.credentials("laptop"), &at, "two"));
    assert!(
        why.until_told
            && why
                .reason
                .contains("its certificate is not the one it joined on"),
        "{why:?}"
    );
}

#[test]
fn a_member_fetches_only_its_own_blobs_not_held_and_keeps_none_that_fail_their_check() {
    let pool = Pool::new("fetch-checks");
    let link = TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0").unwrap();
    let at = link.local_addr().unwrap().to_string();
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    let laptop_state = with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    let mut control = link.accept(&["laptop"]).unwrap();
    refuse_probe(&link, &["laptop"]);
    assert!(matches!(control.word().unwrap(), Control::Join { .. }));
    control
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    laptop.says("joined the pool");

    let holding = |bytes: &[u8], n: u64, reader: &str| Holding {
        job: "two".into(),
        hash: mag_mar::store::hash_of(bytes),
        bytes: n,
        keep: Trust::Site,
        holder: "workstation".into(),
        reader: reader.into(),
    };
    let (good, short) = (b"good blob".to_vec(), b"8 bytes!".to_vec());
    let placed = |blobs: Vec<Holding>| Control::Placed {
        jobs: vec![Arrangement {
            job: "two".into(),
            places: vec![Place::On(device("laptop", 0))],
            counts: Vec::new(),
        }],
        peers: vec![Announced {
            member: "workstation".into(),
            address: Some(at.clone()),
            serial: "01".into(),
            trust: Trust::Owner,
        }],
        blobs,
        items_held: vec![],
        work: vec![],
    };
    // Asked on the job's channel: the hash, and the channel.
    let asked = |link: &TlsLink| {
        let mut channel = link.accept(&["laptop"]).unwrap();
        assert_eq!(channel.job(), "two");
        match channel.recv_word::<Fetch>().unwrap() {
            Fetch::Ask { hash } => (hash, channel),
            other => panic!("{other:?}"),
        }
    };
    let give = |channel: &mut mag_mar::TlsChannel, hash: &str, body: &[u8]| {
        let word = Fetch::Blob {
            hash: hash.into(),
            bytes: body.len() as u64,
        };
        channel
            .send(&serde_json::to_vec(&word).unwrap(), body)
            .unwrap();
    };

    // Its own blob, and one the server's part reads: only its own is asked for.
    control
        .send_word(&placed(vec![
            holding(&good, good.len() as u64, "laptop"),
            holding(b"the server's", 12, "server"),
        ]))
        .unwrap();
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, mag_mar::store::hash_of(&good));
    give(&mut channel, &hash, &good);
    assert!(matches!(channel.frame(), Err(LinkError::Closed)));
    laptop.says(&format!(
        "fetched {hash}, 9 bytes, for the job `two` from `workstation`"
    ));
    assert_eq!(
        std::fs::read(laptop_state.join("blobs").join(&hash[7..])).unwrap(),
        good
    );

    // Told again, with a blob it lacks: only that one is asked for, the one held not again. Given
    // fewer bytes than the coordinator said: not kept.
    let short_hash = mag_mar::store::hash_of(&short);
    control
        .send_word(&placed(vec![
            holding(&good, good.len() as u64, "laptop"),
            holding(&short, 8, "laptop"),
        ]))
        .unwrap();
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, short_hash);
    give(&mut channel, &hash, b"8by");
    laptop.says("it gave 3 bytes, and the coordinator says the blob has 8");
    drop(channel);
    // Asked again with nothing more said by the coordinator: given 8 bytes that are not the
    // blob's, not kept either.
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, short_hash);
    give(&mut channel, &hash, b"8 BYTES!");
    laptop.says("hash to");
    assert!(!laptop_state.join("blobs").join(&short_hash[7..]).exists());
    drop(channel);
    // And again: not given, as by a holder not yet told it may give it; then, asked once more,
    // given, and kept.
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, short_hash);
    let word = Fetch::NotGiven {
        hash: hash.clone(),
        reason: "not yet".into(),
    };
    channel.send_word(&word).unwrap();
    laptop.says("not given: not yet");
    drop(channel);
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, short_hash);
    give(&mut channel, &hash, &short);
    laptop.says(&format!(
        "fetched {hash}, 8 bytes, for the job `two` from `workstation`"
    ));
    assert_eq!(
        std::fs::read(laptop_state.join("blobs").join(&short_hash[7..])).unwrap(),
        short
    );
    drop(channel);

    // A blob the coordinator stops naming while it is asked for: not given, and not asked for
    // again.
    let gone = b"gone".to_vec();
    let gone_hash = mag_mar::store::hash_of(&gone);
    control
        .send_word(&placed(vec![holding(&gone, 4, "laptop")]))
        .unwrap();
    let (hash, mut channel) = asked(&link);
    assert_eq!(hash, gone_hash);
    control.send_word(&placed(vec![])).unwrap();
    // The fourth `Placed` it is told, before it hears the answer.
    laptop.says_times("is told what is placed on it", 4);
    let word = Fetch::NotGiven {
        hash: hash.clone(),
        reason: "no longer".into(),
    };
    channel.send_word(&word).unwrap();
    laptop.says(&format!(
        "stops fetching {gone_hash}: what is placed here no longer names it a reader of it"
    ));
}

/// A member joined to a stand-in coordinator the test speaks for, at `at`: the stand-in's link,
/// its control channel, the member's program and its state directory.
fn joined_to_stand_in(
    pool: &Pool,
    member: &str,
) -> (Arc<TlsLink>, String, mag_mar::TlsChannel, Program, PathBuf) {
    let link = TlsLink::bind(pool.credentials("workstation"), "127.0.0.1:0")
        .unwrap()
        .with_silence(Some(HUNG));
    let link = Arc::new(link);
    let at = link.local_addr().unwrap().to_string();
    let start = pool.start_in(member, None, Some(&at), description());
    let state = with_state(pool, &start);
    let mut program = Program::start(Some(&start));
    let mut control = link.accept(&[member]).unwrap();
    refuse_probe(&link, &[member]);
    assert!(matches!(control.word().unwrap(), Control::Join { .. }));
    control
        .send_word(&Control::Joined {
            give_back_seconds: PATIENT,
        })
        .unwrap();
    program.says("joined the pool");
    (link, at, control, program, state)
}

/// The next channel `member` opens to the stand-in to fetch, and the blobs asked for first on it,
/// `n` of them, read before any is answered. A channel it opens for anything else, as for a
/// result, is kept in `others`, so that it is not closed on it.
fn asks_on(
    link: &Arc<TlsLink>,
    member: &str,
    n: usize,
    others: &mut Vec<mag_mar::TlsChannel>,
) -> (Vec<String>, mag_mar::TlsChannel) {
    loop {
        let (sent, accepted) = mpsc::channel();
        let (link, from) = (link.clone(), member.to_string());
        thread::spawn(move || {
            let _ = sent.send(link.accept(&[from.as_str()]));
        });
        let mut channel = accepted
            .recv_timeout(HUNG)
            .expect("no channel opened")
            .unwrap();
        let incoming = channel.frame().unwrap();
        let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&incoming.header) else {
            others.push(channel);
            continue;
        };
        let mut hashes = vec![hash];
        while hashes.len() < n {
            match channel.recv_word::<Fetch>().unwrap() {
                Fetch::Ask { hash } => hashes.push(hash),
                other => panic!("{other:?}"),
            }
        }
        return (hashes, channel);
    }
}

/// Answers each ask of `hashes` on `channel` with its bytes, in `blobs` by hash.
fn give_each(
    channel: &mut (impl Receiver + Sender),
    hashes: &[String],
    blobs: &std::collections::BTreeMap<String, Vec<u8>>,
) {
    for hash in hashes {
        let body = &blobs[hash];
        let word = Fetch::Blob {
            hash: hash.clone(),
            bytes: body.len() as u64,
        };
        channel
            .send(&serde_json::to_vec(&word).unwrap(), body)
            .unwrap();
    }
}

/// Four items of 4096 bytes, each its own, by index; and their hashes.
fn four_items() -> (Vec<Vec<u8>>, Vec<String>) {
    let items: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i + 1; 4096]).collect();
    let hashes = items.iter().map(|b| mag_mar::store::hash_of(b)).collect();
    (items, hashes)
}

/// What a stand-in coordinator says is placed on `member` for the job `job` of `graph`, at
/// `places`: its weights `weights` and its items `items`, held by the stand-in, with `pending`.
fn placed_with_work(
    (job, graph): (&str, &str),
    places: Vec<Place>,
    at: &str,
    (member, weights): (&str, &[(String, u64)]),
    items: &[String],
    pending: Vec<[u64; 2]>,
) -> Control {
    let graph = mag_by::Graph::from_json(graph).unwrap();
    Control::Placed {
        jobs: vec![Arrangement {
            job: job.into(),
            places,
            counts: Vec::new(),
        }],
        peers: vec![Announced {
            member: "workstation".into(),
            address: Some(at.into()),
            serial: "01".into(),
            trust: Trust::Owner,
        }],
        blobs: weights
            .iter()
            .map(|(hash, bytes)| Holding {
                job: job.into(),
                hash: hash.clone(),
                bytes: *bytes,
                keep: Trust::Site,
                holder: "workstation".into(),
                reader: member.into(),
            })
            .collect(),
        items_held: vec![mag_by::ItemsHeld {
            job: job.into(),
            input: "numbers".into(),
            holder: "workstation".into(),
            reader: member.into(),
        }],
        work: vec![mag_by::WorkTold {
            submission: 1,
            arrangement: 1,
            graph,
            items: Some(vec![InputItems {
                input: "numbers".into(),
                dtype: Dtype::F32,
                shape: vec![1024],
                items: items.to_vec(),
            }]),
            pending,
            service: false,
            interactive: vec![],
        }],
    }
}

#[test]
fn a_member_fetches_its_weights_first_then_its_pending_items_in_order_several_asks_at_once() {
    let pool = Pool::new("fetch-order");
    let (link, at, mut control, mut laptop, state) = joined_to_stand_in(&pool, "laptop");
    let weight = b"the weights of the part".to_vec();
    let weight_hash = mag_mar::store::hash_of(&weight);
    let (items, hashes) = four_items();
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "one", "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [{
            "name": "sum",
            "unit": { "name": "sum", "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [{ "hash": weight_hash, "bytes": weight.len(), "keep": "site" }],
            "tolerance": "exact"
        }],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    })
    .to_string();
    // Item 0 has its result: items 1 to 3 are pending.
    control
        .send_word(&placed_with_work(
            ("one", &graph),
            vec![Place::On(device("laptop", 0))],
            &at,
            ("laptop", &[(weight_hash.clone(), weight.len() as u64)]),
            &hashes,
            vec![[1, 4]],
        ))
        .unwrap();
    // All four asked before any is answered: the weights, then the pending items in order.
    let mut others = Vec::new();
    let (asked, mut channel) = asks_on(&link, "laptop", 4, &mut others);
    let order = [&weight_hash, &hashes[1], &hashes[2], &hashes[3]].map(String::clone);
    assert_eq!(asked, order);
    let mut blobs: std::collections::BTreeMap<String, Vec<u8>> =
        hashes.iter().cloned().zip(items).collect();
    blobs.insert(weight_hash.clone(), weight);
    give_each(&mut channel, &asked, &blobs);
    // Then it closes the channel: the item with its result is not asked for.
    assert!(matches!(channel.frame(), Err(LinkError::Closed)));
    for hash in &order {
        laptop.says(&format!("fetched {hash}"));
        assert!(state.join("blobs").join(&hash[7..]).is_file());
    }
    assert!(!state.join("blobs").join(&hashes[0][7..]).exists());
}

#[test]
fn a_copy_fetches_only_the_items_it_is_given_in_order_and_pulls_again_as_it_begins_a_batch() {
    let pool = Pool::new("fetch-given");
    let (link, at, mut control, mut laptop, state) = joined_to_stand_in(&pool, "laptop");
    let (items, hashes) = four_items();
    let graph = std::fs::read_to_string(copies_graph(&pool, "shared")).unwrap();
    let laptop_copy = device("laptop", 0);
    control
        .send_word(&placed_with_work(
            ("shared", &graph),
            vec![Place::Copies(vec![
                laptop_copy.clone(),
                device("server", 0),
            ])],
            &at,
            ("laptop", &[]),
            &hashes,
            vec![[0, 4]],
        ))
        .unwrap();
    // Its copy pulls, holding nothing; nothing is fetched before it is given anything.
    let pull = |control: &mut mag_mar::TlsChannel| loop {
        match control.word().unwrap() {
            Control::Pull { holds, .. } => return holds,
            _ => continue,
        }
    };
    assert_eq!(pull(&mut control), Vec::<[u64; 2]>::new());
    let given = |items: Vec<[u64; 2]>| Control::Given {
        job: "shared".into(),
        submission: 1,
        arrangement: 1,
        part: "sum".into(),
        device: laptop_copy.clone(),
        items,
        copy: 0,
        batch: None,
    };
    control.send_word(&given(vec![[3, 4], [1, 2]])).unwrap();
    // Items 3 and 1 asked, in the order given, both before either is answered.
    let mut others = Vec::new();
    let (asked, mut channel) = asks_on(&link, "laptop", 2, &mut others);
    assert_eq!(asked, [hashes[3].clone(), hashes[1].clone()]);
    // It pulls again as it begins the batch, before any item of it is fetched: holding both.
    assert_eq!(pull(&mut control), [[1, 2], [3, 4]]);
    control.send_word(&given(vec![[0, 1]])).unwrap();
    let blobs: std::collections::BTreeMap<String, Vec<u8>> =
        hashes.iter().cloned().zip(items).collect();
    give_each(&mut channel, &asked, &blobs);
    assert!(matches!(channel.frame(), Err(LinkError::Closed)));
    // The next batch on a channel of its own; item 2, given to no copy here, is never asked for.
    let (asked, mut channel) = asks_on(&link, "laptop", 1, &mut others);
    assert_eq!(asked, [hashes[0].clone()]);
    give_each(&mut channel, &asked, &blobs);
    assert!(matches!(channel.frame(), Err(LinkError::Closed)));
    for i in [3, 1, 0] {
        laptop.says(&format!("fetched {}", hashes[i]));
    }
    assert!(!state.join("blobs").join(&hashes[2][7..]).exists());
}

#[test]
fn a_copy_names_in_its_pulls_the_items_whose_results_are_not_said_taken_yet() {
    let pool = Pool::new("pull-unsent");
    let (link, at, mut control, _laptop, state) = joined_to_stand_in(&pool, "laptop");
    let items: Vec<Vec<u8>> = (0..136u8).map(|i| vec![i + 1; 4096]).collect();
    let hashes: Vec<String> = items.iter().map(|b| mag_mar::store::hash_of(b)).collect();
    // The items are kept here already: nothing is fetched, and the one channel the copy opens is
    // the one its results go on.
    for (hash, bytes) in hashes.iter().zip(&items) {
        std::fs::write(state.join("blobs").join(&hash[7..]), bytes).unwrap();
    }
    let graph = std::fs::read_to_string(copies_graph(&pool, "unsent")).unwrap();
    let laptop_copy = device("laptop", 0);
    control
        .send_word(&placed_with_work(
            ("unsent", &graph),
            vec![Place::Copies(vec![
                laptop_copy.clone(),
                device("server", 0),
            ])],
            &at,
            ("laptop", &[]),
            &hashes,
            vec![[0, 136]],
        ))
        .unwrap();
    let pull = |control: &mut mag_mar::TlsChannel| loop {
        match control.word().unwrap() {
            Control::Pull { holds, .. } => return holds,
            _ => continue,
        }
    };
    let given = |items: [u64; 2]| Control::Given {
        job: "unsent".into(),
        submission: 1,
        arrangement: 1,
        part: "sum".into(),
        device: laptop_copy.clone(),
        items: vec![items],
        copy: 0,
        batch: None,
    };
    // Each pull, as the copy begins a batch, is answered with the batch after it.
    assert_eq!(pull(&mut control), Vec::<[u64; 2]>::new());
    control.send_word(&given([0, 128])).unwrap();
    assert_eq!(pull(&mut control), [[0, 128]]);
    control.send_word(&given([128, 129])).unwrap();
    // Items 0 to 127 run, and their results fill its outbox, sent and none said taken.
    let mut results = accept_within(&link, &["laptop"]);
    for item in 0..128u64 {
        let tensor = results.recv_tensor().unwrap();
        assert_eq!(tensor.step, item);
        results
            .read_body(&mut vec![0; tensor.bytes as usize])
            .unwrap();
    }
    assert_eq!(pull(&mut control), [[0, 129]]);
    control.send_word(&given([129, 130])).unwrap();
    // Item 128's result waits for room in the outbox, at the copy's sender. Every item is named
    // whose result is there or in the outbox, for as many pulls as that takes: so none is given
    // again while its result is on the way.
    assert_eq!(pull(&mut control), [[0, 130]]);
    control.send_word(&given([130, 131])).unwrap();
    assert_eq!(pull(&mut control), [[0, 131]]);
    control.send_word(&given([131, 132])).unwrap();
    // Item 130 runs, and its results wait while the sender holds 128's and 129's: the copy runs no
    // further, and does not pull, until they are sent.
    let (pulled, waiting) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let holds = pull(&mut control);
        pulled.send(()).unwrap();
        holds
    });
    assert!(waiting.recv_timeout(Duration::from_millis(500)).is_err());
    // The 128 said taken: named no more, while 128's result, sent before the copy goes on to item
    // 131, is in its pull though item 128 ran two pulls ago.
    results.send_word(&Taken { tensors: 128 }).unwrap();
    assert_eq!(waiter.join().unwrap(), [[128, 132]]);
}

#[test]
fn a_copys_weight_whose_bytes_are_also_an_item_is_fetched_before_any_item_is_given() {
    let pool = Pool::new("fetch-weight-item");
    let (link, at, mut control, _laptop, _state) = joined_to_stand_in(&pool, "laptop");
    let (items, hashes) = four_items();
    // The part's weight is item 2's bytes. Its copy makes its unit, which reads the weight,
    // before it pulls: the weight is fetched though no copy here is given item 2.
    let graph = std::fs::read_to_string(copies_graph(&pool, "same"))
        .unwrap()
        .replace(
            r#""weights": []"#,
            &format!(
                r#""weights": [{{ "hash": "{}", "bytes": 4096, "keep": "site" }}]"#,
                hashes[2]
            ),
        );
    control
        .send_word(&placed_with_work(
            ("same", &graph),
            vec![Place::Copies(vec![
                device("laptop", 0),
                device("server", 0),
            ])],
            &at,
            ("laptop", &[(hashes[2].clone(), 4096)]),
            &hashes,
            vec![[0, 4]],
        ))
        .unwrap();
    let mut others = Vec::new();
    let (asked, mut channel) = asks_on(&link, "laptop", 1, &mut others);
    assert_eq!(asked, [hashes[2].clone()]);
    let blobs: std::collections::BTreeMap<String, Vec<u8>> =
        hashes.iter().cloned().zip(items).collect();
    give_each(&mut channel, &asked, &blobs);
    assert!(matches!(channel.frame(), Err(LinkError::Closed)));
}

#[test]
fn a_coordinator_started_again_knows_each_jobs_data_from_its_ledger() {
    let pool = Pool::new("restart-data");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let state = with_state(&pool, &start);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let on_laptop = pool.credentials("laptop");
    let join = join_with("laptop", Trust::Site, 4 << 30, None);
    let laptop = join_on(on_laptop.clone(), &at, &join);
    let (a, b) = two_items(&pool);
    let graph = two_parts_on(&pool, "two", ["laptop", "workstation"]);
    let taken = door(
        &start,
        &[
            "submit",
            path(&graph),
            "--item",
            "numbers",
            path(&a),
            "--item",
            "numbers",
            path(&b),
        ],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    // The items, by hash, in the job's arrival in the ledger.
    let (ledger, _) = read_ledger(&pool);
    let hashes: Vec<String> = [vec![1u8; 4096], vec![2; 4096]]
        .iter()
        .map(|b| mag_mar::store::hash_of(b))
        .collect();
    assert!(ledger.entries.iter().any(|e| matches!(
        &e.change,
        Change::Submit { items, .. } if items == &[InputItems {
            input: "numbers".into(),
            dtype: mag_by::Dtype::F32,
            shape: vec![1024],
            items: hashes.clone(),
        }]
    )));

    // Killed, and started again on its ledger and its state directory: it knows the job's data,
    // and tells the laptop, joining again, where the items it reads are.
    kill(&mut first);
    drop(laptop);
    let mut again = Program::spawn(Program::command(Some(&start)));
    again.says("knows the data of 1 jobs from the ledger: `two`");
    again.says("coordinates");
    let mut laptop = say_on(on_laptop, &at, &join);
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let blobs = placed_of(laptop.word().unwrap()).blobs;
    let mut told: Vec<&str> = blobs.iter().map(|b| b.hash.as_str()).collect();
    told.sort_unstable();
    let mut expected: Vec<&str> = hashes.iter().map(String::as_str).collect();
    expected.sort_unstable();
    assert_eq!(told, expected);
    assert!(state.join("blobs").read_dir().unwrap().count() >= 2);
}

/// A graph `reuse`, of one part `use` that reads its input `grid`, kept at `outside`, and
/// names `weight` as a weight of `bytes` kept at `outside`.
fn reuse_graph(pool: &Pool, weight: &str, bytes: u64) -> PathBuf {
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "reuse", "priority": 1 },
        "inputs": [{ "name": "grid", "bytes": 4096, "keep": "outside" }],
        "parts": [{
            "name": "use",
            "unit": { "name": "use", "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [{ "hash": weight, "bytes": bytes, "keep": "outside" }],
            "tolerance": "exact"
        }],
        "chains": [],
        "edges": [
            { "from": "grid", "to": "use", "dtype": "f32", "bytes": 4096 },
            { "from": "use", "dtype": "f32", "bytes": 4 }
        ]
    });
    let path = pool.dir.join("reuse.json");
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn an_item_handed_in_at_site_is_refused_as_a_weight_at_outside_before_and_after_a_restart() {
    let pool = Pool::new("below-known");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));
    let (a, b) = two_items(&pool);
    let graph = two_parts_on(&pool, "two", ["workstation", "workstation"]);
    let taken = door(
        &start,
        &["submit", path(&graph), "--item", "numbers", path(&a)],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    // The item `a`, kept at `site`, named and handed in by another job as a weight at `outside`.
    let hash = mag_mar::store::hash_of(&[1; 4096]);
    let reuse = reuse_graph(&pool, &hash, 4096);
    // A weight is handed in as its bytes alone.
    let weight = pool.dir.join("weight");
    std::fs::write(&weight, [1; 4096]).unwrap();
    let submit = [
        "submit",
        path(&reuse),
        "--item",
        "grid",
        path(&b),
        "--weight",
        path(&weight),
    ];
    let below = DoorRefusal::BelowKnown {
        hash: hash.clone(),
        known: Trust::Site,
        asked: Trust::Outside,
    };
    assert_eq!(refused_at(&start, &submit), below);
    // Named only, kept already: refused the same.
    assert_eq!(
        refused_at(
            &start,
            &["submit", path(&reuse), "--item", "grid", path(&b)]
        ),
        below
    );
    // Started again on its ledger: it knows the level from the job's arrival.
    kill(&mut first);
    let (_again, _) = coordinator_from(Program::command(Some(&start)));
    assert_eq!(refused_at(&start, &submit), below);
}

#[test]
fn an_item_read_in_for_a_submission_the_pool_refused_is_not_taken_at_a_lower_level() {
    let pool = Pool::new("refused-read");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));
    let (a, b) = two_items(&pool);
    // Pinned to a member that never joins: it waits, and its name stays taken.
    let graph = two_parts_on(&pool, "two", ["laptop", "laptop"]);
    let taken = door(
        &start,
        &["submit", path(&graph), "--item", "numbers", path(&b)],
    );
    assert!(taken.said.contains("`two` waits"), "{}", taken.said);
    // A second job named `two`, its item `a` at `site`: read into the store, and refused by the
    // pool, which holds a job of that name.
    let again = ["submit", path(&graph), "--item", "numbers", path(&a)];
    assert!(matches!(
        refused_at(&start, &again),
        DoorRefusal::Pool { .. }
    ));
    let hash = mag_mar::store::hash_of(&[1; 4096]);
    assert!(!read_ledger(&pool).1.contains(&hash));
    // Named by another job as a weight at `outside`: refused at the level it was read in at.
    let grid = pool.dir.join("grid");
    write_item(&grid, &[3; 4096]);
    let reuse = reuse_graph(&pool, &hash, 4096);
    let submit = ["submit", path(&reuse), "--item", "grid", path(&grid)];
    let below = |known| DoorRefusal::BelowKnown {
        hash: hash.clone(),
        known,
        asked: Trust::Outside,
    };
    assert_eq!(refused_at(&start, &submit), below(Trust::Site));
    // Started again: no ledger names it, and the store holds it, so it is held at `owner`.
    kill(&mut first);
    let (mut again, _) = coordinator_from(Program::command(Some(&start)));
    // `a`, and the item of the job refused just now.
    again.says("holds 2 blobs in its store at `owner`");
    assert_eq!(refused_at(&start, &submit), below(Trust::Owner));
}

#[test]
fn a_blob_in_the_store_of_a_ledger_whose_followed_ledger_is_gone_is_held_at_owner() {
    let pool = Pool::new("followed-gone");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));
    let (a, _) = two_items(&pool);
    let graph = two_parts_on(&pool, "two", ["workstation", "workstation"]);
    let taken = door(
        &start,
        &["submit", path(&graph), "--item", "numbers", path(&a)],
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    kill(&mut first);
    // The ledger made one that follows a ledger no longer there, holding none of its entries:
    // as a coordinator of another version leaves it once the job is done, and the old file lost.
    let (_, text) = read_ledger(&pool);
    let mut header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    let gone = pool.dir.join("ledger.jsonl.1");
    header["follows"] = path(&gone).into();
    std::fs::write(pool.dir.join("ledger.jsonl"), format!("{header}\n")).unwrap();
    let (mut again, _) = coordinator_from(Program::command(Some(&start)));
    again.says("could not read");
    // The item, and the result its job made if it ran before it was killed.
    again.says("blobs in its store at `owner`");
    let hash = mag_mar::store::hash_of(&[1; 4096]);
    let grid = pool.dir.join("grid");
    write_item(&grid, &[3; 4096]);
    let reuse = reuse_graph(&pool, &hash, 4096);
    assert_eq!(
        refused_at(
            &start,
            &["submit", path(&reuse), "--item", "grid", path(&grid)]
        ),
        DoorRefusal::BelowKnown {
            hash,
            known: Trust::Owner,
            asked: Trust::Outside,
        }
    );
}

/// The progress the door's status gives `job`.
fn progress_of(start: &Path, job: &str) -> mag_by::Progress {
    match door(start, &["status"]).answer {
        Some(DoorAnswer::Status { progress, .. }) => progress
            .into_iter()
            .find(|p| p.job == job)
            .unwrap_or_else(|| panic!("no progress of `{job}`")),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_member_told_its_jobs_work_again_without_its_items_runs_on_with_those_it_was_told() {
    let pool = Pool::new("told-again");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // Two devices each, so that a second job is placed beside the first.
    let mut two_each = description();
    two_each.offers.push(offer("laptop", 1, 4 << 30));
    let laptop_start = pool.start_in("laptop", None, Some(&at), two_each);
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // A stand-in server, which the test speaks for: it takes what `split` makes, and sends no
    // sum, so that `two` runs on.
    let on_server = pool.credentials("server");
    let answering = TlsLink::bind(on_server.clone(), "127.0.0.1:0").unwrap();
    let port = answering.local_addr().unwrap().port();
    let mut control = join_on(
        on_server.clone(),
        &at,
        &Control::Join {
            member: member("server", Trust::Owner, PATIENT),
            offers: vec![offer("server", 0, 16 << 30), offer("server", 1, 24 << 30)],
            port: Some(port),
            runs: vec![],
        },
    );
    let items = numbered_items(&pool, 3);
    let taken = submit_with(
        &start,
        &two_parts_on(&pool, "two", ["laptop", "server"]),
        &items,
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let first = control.word().unwrap();
    let told = placed_of(first.clone());
    let mut from_laptop = answering.accept(&["laptop"]).unwrap();
    for _ in 0..3 {
        from_laptop.recv_tensor().unwrap();
        from_laptop.read_body(&mut vec![0; 4096]).unwrap();
    }
    // A second job on the same two: each is told again, `two`'s items left out, `three`'s not.
    let taken = submit_with(
        &start,
        &two_parts_on(&pool, "three", ["laptop", "server"]),
        &items,
    );
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let second = control.word().unwrap();
    match &second {
        Control::Placed { work, .. } => {
            let items_of = |job: &str| {
                work.iter()
                    .find(|w| w.graph.job.name == job)
                    .map(|w| w.items.is_some())
            };
            assert_eq!(
                (items_of("two"), items_of("three")),
                (Some(false), Some(true))
            );
        }
        other => panic!("{other:?}"),
    }
    // Read against the first, it is both jobs' work whole; and the laptop reads it so.
    let Control::Placed {
        jobs,
        peers,
        blobs,
        items_held,
        work,
    } = second
    else {
        unreachable!()
    };
    let both =
        mag_mar::placed::Placed::from_word(jobs, peers, blobs, items_held, work, &told).unwrap();
    assert_eq!(both.work("two"), told.work("two"));
    laptop.says("is told what is placed on it: 2 jobs");
    let mut from_laptop = answering.accept(&["laptop"]).unwrap();
    for _ in 0..3 {
        from_laptop.recv_tensor().unwrap();
        from_laptop.read_body(&mut vec![0; 4096]).unwrap();
    }
    assert!(!laptop.said("cannot read it"));
}

#[test]
fn a_member_lowered_below_the_items_it_fetched_removes_them_and_the_ledger_says_it_held_them() {
    let pool = Pool::new("lowered");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    let server_state = with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // The server, at `owner`, runs both parts on items kept at `owner`, which it fetches.
    let graph = two_parts_on(&pool, "two", ["server", "server"]);
    let text = std::fs::read_to_string(&graph).unwrap();
    std::fs::write(
        &graph,
        text.replace(r#""keep": "site""#, r#""keep": "owner""#),
    )
    .unwrap();
    let items = numbered_items(&pool, 3);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("`two` is done, its 3 results in");
    let mut hashes: Vec<String> = items.iter().map(|i| item_hash(i)).collect();
    hashes.sort();
    let held = |hash: &String| server_state.join("blobs").join(&hash[7..]).is_file();
    assert!(hashes.iter().all(held));
    // Its start file now says `site`: it joins lower, and holds none of them after.
    let (status, _) = server.terminate(HUNG);
    assert!(status.success());
    let mut lower = description();
    for m in &mut lower.members {
        if m.name == "server" {
            m.trust = Trust::Site;
        }
    }
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), lower);
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    server.says("held 3 blobs above its trust, and removed 3 of them");
    coordinating.says("`server` held 3 blobs kept above its trust site, and removes them: written");
    assert!(!hashes.iter().any(held));
    // In the ledger: that it held them, at the trust it was lowered to.
    let (ledger, _) = read_ledger(&pool);
    let dropped: Vec<_> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Dropped {
                member,
                trust,
                blobs,
            } => Some((member.as_str(), *trust, blobs.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(dropped, [("server", Trust::Site, hashes)]);
}

#[test]
fn a_part_that_fails_ends_its_job_as_failed_and_the_door_says_why_after_a_restart_too() {
    let pool = Pool::new("failed-part");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    let laptop_state = with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // Item 2 held already in the laptop's store, cut short, as a disk might leave it: a member
    // fetches no blob it holds, so `split` reads 4095 bytes for it.
    let items = numbered_items(&pool, 3);
    let third = item_hash(&items[2]);
    std::fs::write(laptop_state.join("blobs").join(&third[7..]), vec![0; 4095]).unwrap();
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("stops the job `two` at item 2: the part `split`");
    first.says("`two` failed: the part `split` failed at item 2 on `laptop`");
    let reason = "its input `numbers` could not be read: its item 2 has 4095 bytes, and a F32 \
                  tensor of shape [1024] has 4096";
    let failure = mag_by::Failure {
        part: "split".into(),
        item: Some(2),
        member: "laptop".into(),
        reason: reason.into(),
    };
    // The results counted before the failure stay: as many as the server's sums reached the
    // coordinator before the laptop's word, none of item 2's. One that comes after is not taken.
    let counted = progress_of(&start, "two").results;
    assert!(counted <= 2, "{counted}");
    let check = |start: &Path| {
        // Its results counted stay, it says why it failed, and it holds no device.
        let progress = progress_of(start, "two");
        assert_eq!(
            (progress.results, progress.of, progress.failed.as_ref()),
            (counted, 3, Some(&failure))
        );
        assert!(status_at(start).jobs.is_empty());
        let status = door(start, &["status"]);
        assert!(
            status.said.contains(&format!(
                "`two` failed, {counted} of 3 results in: the part `split` failed at item 2 on \
                 `laptop`: {reason}"
            )),
            "{}",
            status.said
        );
        // The door writes no result of it, and says why.
        assert_eq!(
            refused_at(start, &["result", "two", path(&pool.dir.join("out"))]),
            DoorRefusal::Failed {
                job: "two".into(),
                failure: failure.clone(),
            }
        );
    };
    check(&start);
    // In the ledger, once, with why; nothing of it is run again.
    let (ledger, _) = read_ledger(&pool);
    let failed: Vec<_> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Failed { job, failure } => Some((job.as_str(), failure)),
            _ => None,
        })
        .collect();
    assert_eq!(failed, [("two", &failure)]);
    // Started again on its ledger: the same.
    kill(&mut first);
    let (_again, _) = coordinator_from(Program::command(Some(&start)));
    check(&start);
}

#[test]
fn a_ledger_of_version_2_this_version_wrote_is_written_again_whole_before_it_goes_on() {
    let pool = Pool::new("rewrite-2");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));
    // No job: a job placed records the rates its candidate promised, and one waiting why its
    // parts are kept off devices, which only version 4 has. Its own member's join is enough.
    kill(&mut first);
    // Its header made version 2's, without the units its members carry, which version 2 does
    // not know: its lines are version 2's too, since it holds no data.
    let (_, text) = read_ledger(&pool);
    let (header, rest) = text.split_once('\n').unwrap();
    let mut without = header.to_string();
    while let Some(at) = without.find(r#","units":["#) {
        let end = at + without[at..].find(']').unwrap() + 1;
        without.replace_range(at..end, "");
    }
    let text = format!("{without}\n{rest}");
    let two = text.replacen(r#""version":5"#, r#""version":2"#, 1);
    assert_ne!(two, text);
    std::fs::write(ledger_path(&pool), &two).unwrap();

    let (_again, _) = coordinator_from(Program::command(Some(&start)));
    // Written again whole, as version 5: what follows it, its own member joining again, may be
    // there already or not yet.
    let (_, now) = read_ledger(&pool);
    assert!(now.starts_with(&text), "{now}");
    let moved = format!("{}.1", path(&ledger_path(&pool)));
    assert_eq!(std::fs::read_to_string(&moved).unwrap(), two);
    // And goes on in version 5: a second job, placed or waiting, in the ledger.
    let graph = two_parts_on(&pool, "three", ["workstation", "workstation"]);
    assert!(matches!(
        door(&start, &["submit", path(&graph)]).code,
        Some(0 | 3)
    ));
    // Its own member, which version 2 knew without its units, joins again saying them.
    let changes: Vec<String> = read_ledger(&pool)
        .0
        .entries
        .iter()
        .map(|e| match &e.change {
            Change::Submit { graph, .. } => format!("submit {}", graph.job.name),
            Change::Join {
                member: Some(member),
                ..
            } => format!("join {:?}", member.units.is_some()),
            other => format!("{other:?}"),
        })
        .collect();
    assert!(
        changes == ["join true", "submit three"] || changes == ["submit three", "join true"],
        "{changes:?}"
    );
    assert!(
        read_ledger(&pool)
            .1
            .starts_with(r#"{"format":"mag-ledger","version":5,"#)
    );
}

/// A ledger of version 3, as M-1 left them, is written again whole in version 5 as it is taken
/// up, before any line of version 5 can follow, its lines of version 3 kept beside it: so a
/// reader of version 3 refuses it at its header, never at a later line.
#[test]
fn a_ledger_of_version_3_this_version_wrote_is_written_again_whole_as_version_5() {
    let pool = Pool::new("rewrite-3");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut first, _) = coordinator_from(Program::command(Some(&start)));
    // No job: a job placed records the rates its candidate promised, and one waiting why its
    // parts are kept off devices, which only version 4 has. Its own member's join is enough.
    kill(&mut first);
    let (_, text) = read_ledger(&pool);
    let three = text.replacen(r#""version":5"#, r#""version":3"#, 1);
    assert_ne!(three, text);
    std::fs::write(ledger_path(&pool), &three).unwrap();

    let (_again, _) = coordinator_from(Program::command(Some(&start)));
    // Its header is version 5 again, and its lines as they were: what follows, its own member
    // joining again, may be there already or not yet.
    let (_, now) = read_ledger(&pool);
    assert!(now.starts_with(&text), "{now}");
    let moved = format!("{}.1", path(&ledger_path(&pool)));
    assert_eq!(std::fs::read_to_string(&moved).unwrap(), three);
}

#[test]
fn a_coordinator_started_again_refuses_the_certificate_a_lease_ended_on() {
    let pool = Pool::new("restart-ended");
    let start = pool.start("workstation", Some(&steady_address()), None);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let on_laptop = pool.credentials("laptop");
    let serial = on_laptop.identity().serial_hex();
    let join = join_with("laptop", Trust::Site, 4 << 30, None);
    let mut laptop = join_on(on_laptop.clone(), &at, &join);
    laptop.send_word(&Control::Leave).unwrap();
    closed(&mut laptop);
    first.says("`laptop` left, its 1 devices recorded");
    let (ledger, _) = read_ledger(&pool);
    assert!(ledger.entries.iter().any(|e| e.change
        == Change::Ended {
            member: "laptop".into(),
            serial: serial.clone(),
        }));

    // Killed and started again on its ledger: the old certificate is refused for good still.
    kill(&mut first);
    let mut again = Program::spawn(Program::command(Some(&start)));
    again.says("coordinates");
    closed(&mut say_on(on_laptop, &at, &join));
    again.says(&format!("`laptop` left on the certificate {serial}"));
    // A new one, as the host issues with a new lease, is taken in.
    let _new = join_on(pool.credentials("laptop"), &at, &join);
}

/// The address `answers at` in `program`'s output gave.
fn answers_at(program: &mut Program) -> SocketAddr {
    let line = program.says("answers at ");
    line.rsplit("answers at ").next().unwrap().parse().unwrap()
}

#[test]
fn members_on_every_interface_are_announced_where_each_was_reached() {
    let pool = Pool::new("every-interface");
    // The coordinator and the server listen on every interface: neither address as bound is one
    // another member could dial.
    let start = pool.start("workstation", Some("0.0.0.0:0"), None);
    let mut coordinating = Program::spawn(Program::command(Some(&start)));
    let bound = answers_at(&mut coordinating);
    coordinating.says("coordinates");
    assert!(bound.ip().is_unspecified(), "{bound}");
    let at = format!("127.0.0.1:{}", bound.port());
    let server_start = pool.start_in("server", Some("0.0.0.0:0"), Some(&at), description());
    let mut server = Program::start(Some(&server_start));
    let server_bound = answers_at(&mut server);
    assert!(server_bound.ip().is_unspecified(), "{server_bound}");
    server.says("joined the pool");
    let mut laptop = join_on(
        pool.credentials("laptop"),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let peer = |laptop: &mut Speaks| match laptop.word().unwrap() {
        Control::Placed { peers, .. } => {
            assert_eq!(peers.len(), 1, "{peers:?}");
            peers.into_iter().next().unwrap()
        }
        other => panic!("{other:?}"),
    };

    // The server, at the address its channel came from and the port it is bound to.
    let graph = two_parts_on(&pool, "two", ["server", "laptop"]);
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    let server_peer = peer(&mut laptop);
    assert_eq!(server_peer.member, "server");
    assert_eq!(
        server_peer.address,
        Some(format!("127.0.0.1:{}", server_bound.port()))
    );
    assert_eq!(door(&start, &["end", "two"]).code, Some(0));
    assert_eq!(laptop.word().unwrap(), NOTHING_PLACED);

    // The coordinator, at the address the laptop reached it at.
    let graph = two_parts_on(&pool, "three", ["workstation", "laptop"]);
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    let coordinator_peer = peer(&mut laptop);
    assert_eq!(coordinator_peer.member, "workstation");
    assert_eq!(coordinator_peer.address, Some(at));
}

#[test]
fn a_member_that_joins_again_is_told_what_is_placed_on_it_even_if_nothing_is() {
    let pool = Pool::new("joins-again-told");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let on_server = pool.credentials("server");
    let server_join = join_with("server", Trust::Owner, 16 << 30, None);
    let server = join_on(on_server.clone(), &at, &server_join);
    let mut laptop = join_on(
        pool.credentials("laptop"),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let graph = two_parts(&pool, "two");
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    // What the laptop is told: the job, and the server among its peers or not.
    let mut told_laptop = |with_server: bool| match laptop.word().unwrap() {
        Control::Placed { jobs, peers, .. } => {
            assert_eq!(jobs.len(), 1, "{jobs:?}");
            let named: Vec<&str> = peers.iter().map(|p| p.member.as_str()).collect();
            let want: &[&str] = if with_server { &["server"] } else { &[] };
            assert_eq!(named, want);
        }
        other => panic!("{other:?}"),
    };
    told_laptop(true);

    // Its channel cut while the job runs: the laptop no longer has it as a peer. Joining again,
    // it is told the job again, though what is placed on it did not change.
    drop(server);
    coordinating.says("`server` went without leaving");
    told_laptop(false);
    let mut server = say_on(on_server.clone(), &at, &server_join);
    assert!(matches!(server.word().unwrap(), Control::Joined { .. }));
    assert!(matches!(
        server.word().unwrap(),
        Control::Placed { jobs, .. } if jobs.len() == 1
    ));
    told_laptop(true);

    // Cut again, and the job ended while it is away: joining again, it is told nothing is
    // placed on it, and keeps nothing of the job.
    drop(server);
    coordinating.says_times("`server` went without leaving", 2);
    told_laptop(false);
    assert_eq!(door(&start, &["end", "two"]).code, Some(0));
    assert_eq!(laptop.word().unwrap(), NOTHING_PLACED);
    let _server = join_on(on_server, &at, &server_join);
}

#[test]
fn a_member_takes_a_jobs_channel_only_from_a_member_placed_with_it_on_the_certificate_it_joined_on()
{
    let pool = Pool::new("takes");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    let mut server = Program::start(Some(&server_start));
    let line = server.says("answers at ");
    let server_at = line.rsplit("answers at ").next().unwrap().to_string();
    server.says("joined the pool");
    let on_laptop = pool.credentials("laptop");
    let _laptop = join_on(
        on_laptop.clone(),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let graph = two_parts(&pool, "two");
    assert_eq!(door(&start, &["submit", path(&graph)]).code, Some(0));
    server.says("is told what is placed on it: 1 jobs, shared with `laptop`");

    let dial = |credentials: Credentials, job: &str| {
        TlsLink::new(credentials)
            .unwrap()
            .with_silence(Some(HUNG))
            .open("server", &server_at, job)
            .unwrap()
    };
    // The laptop, on the certificate it joined on, for the job they share: taken. The job was
    // submitted with no data, so it has no work: what the laptop sends for it is refused, once the
    // server has waited to be told otherwise, as what a word from the coordinator could lift, and
    // the channel closed.
    let mut channel = dial(on_laptop.clone(), "two");
    server.says("takes the channel for the job `two` from `laptop`");
    let tensor = mag_by::Tensor {
        from: "split".into(),
        to: Some("sum".into()),
        step: 0,
        arrangement: 0,
        dtype: mag_by::Dtype::F32,
        shape: vec![1024],
        bytes: 4096,
    };
    channel.send_tensor(&tensor, &[0; 4096]).unwrap();
    let why = refused(&mut channel);
    assert_eq!(
        (why.reason.as_str(), why.until_told, why.submission),
        ("the job `two` has no work here", true, None)
    );
    server.says(
        "the job `two` has no work here, until it is told otherwise, on the job `two`'s channel: \
         closed",
    );
    // Each of the others refused as it opens, until it is told otherwise, and said why.
    let refusal = |mut channel: mag_mar::TlsChannel| {
        let why = refused(&mut channel);
        assert!(why.until_told, "{why:?}");
        why.reason
    };
    assert_eq!(
        refusal(dial(on_laptop, "other")),
        "the job has no part here"
    );
    server.says("for the job `other`: the job has no part here");
    assert!(refusal(dial(pool.credentials("laptop"), "two")).contains("not the one it joined on"));
    server.says("its certificate is not the one it joined on");
    assert_eq!(
        refusal(dial(pool.credentials("workstation"), "two")),
        "it holds no part of the job"
    );
    server.says("it holds no part of the job");
    // A control channel, to a member that does not coordinate: cut short as it opens.
    cut_short(&mut dial(pool.credentials("laptop"), CONTROL));
    server.says("a control channel, and this member does not coordinate");
}

#[test]
fn a_member_that_left_does_not_join_again_on_the_certificate_it_left_on() {
    let pool = Pool::new("ended-lease");
    let (mut coordinating, at) = coordinator(&pool);
    let first = pool.credentials("laptop");
    let serial = first.identity().serial_hex();
    let join = join_with("laptop", Trust::Site, 4 << 30, None);
    let mut laptop = join_on(first.clone(), &at, &join);
    laptop.send_word(&Control::Leave).unwrap();
    closed(&mut laptop);
    coordinating.says("`laptop` left, its 1 devices recorded");

    // On the same certificate: refused for good, closed without `Joined`.
    closed(&mut say_on(first, &at, &join));
    coordinating.says(&format!("`laptop` left on the certificate {serial}"));
    // On a new one, as the host issues with a new lease: taken in.
    let _again = join_on(pool.credentials("laptop"), &at, &join);
    coordinating.says_times("`laptop` joined with 1 devices", 2);
}

/// Items of 1024 `f32` each, item `i` all `i + 1`, in the pool's directory: their paths.
fn numbered_items(pool: &Pool, n: usize) -> Vec<PathBuf> {
    (0..n)
        .map(|i| {
            let path = pool.dir.join(format!("item-{i}"));
            let bytes: Vec<u8> = std::iter::repeat_n((i + 1) as f32, 1024)
                .flat_map(f32::to_le_bytes)
                .collect();
            write_item(&path, &bytes);
            path
        })
        .collect()
}

/// `door submit` of `graph` with `items` of the input `numbers`.
fn submit_with(start: &Path, graph: &Path, items: &[PathBuf]) -> Asked {
    let mut args = vec!["submit", path(graph)];
    for item in items {
        args.extend(["--item", "numbers", path(item)]);
    }
    door(start, &args)
}

#[test]
fn parts_on_two_members_run_each_item_and_the_coordinator_counts_each_result_once() {
    let pool = Pool::new("runs");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let coordinator_state = with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // The server answers, so that the laptop sends it what `split` makes; the laptop only dials.
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");

    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `two` on 3 items");
    server.says("runs `sum` of the job `two` on 3 items");
    // Each item's sum, from the server, counted once, in order.
    for item in 0..3 {
        coordinating.says(&format!(
            "takes the result of `sum` for item {item} of `two` from `server`: {} of 3",
            item + 1
        ));
    }
    coordinating.says("`two` is done, its 3 results in");
    // Kept by hash in the coordinator's store: item `i`'s sum is 1024 (i + 1).
    for item in 0..3u8 {
        let sum = 1024.0 * f32::from(item + 1);
        let hash = mag_mar::store::hash_of(&sum.to_le_bytes());
        let kept = coordinator_state
            .join("blobs")
            .join(&hash["sha256:".len()..]);
        assert_eq!(std::fs::read(&kept).unwrap(), sum.to_le_bytes(), "{item}");
    }
    laptop.says("ran its parts of the job `two` through its 3 pending items");
    server.says("ran its parts of the job `two` through its 3 pending items");
    // Done, it ends: written, and no longer placed.
    let ledger = read_ledger(&pool).0;
    assert!(ledger.entries.iter().any(|e| matches!(
        &e.change,
        mag_by::Change::Done { job } if job == "two"
    )));
    // Each step in the ledger, from the device that ran it, under the arrangement the job ran
    // under, though some are said after the job is done: three of `split` on the laptop's device,
    // three of `sum` on the server's. The job was placed once, at its submission.
    let limit = Instant::now() + HUNG;
    let (steps, submitted) = loop {
        let entries = read_ledger(&pool).0.entries;
        let mut steps: Vec<(String, String, u64, u64)> = entries
            .iter()
            .filter_map(|e| match &e.change {
                Change::Step {
                    part,
                    device,
                    arrangement,
                    item,
                    ..
                } => Some((part.clone(), device.to_string(), *arrangement, *item)),
                _ => None,
            })
            .collect();
        steps.sort();
        let submitted = entries
            .iter()
            .position(
                |e| matches!(&e.change, Change::Submit { graph, .. } if graph.job.name == "two"),
            )
            .unwrap() as u64;
        if steps.len() >= 6 || Instant::now() > limit {
            break (steps, submitted);
        }
        thread::sleep(Duration::from_millis(50));
    };
    let ran = |part: &str, device: &str| -> Vec<(String, String, u64, u64)> {
        (0..3)
            .map(|i| (part.into(), device.into(), submitted, i))
            .collect()
    };
    assert_eq!(
        steps,
        [ran("split", "laptop/0"), ran("sum", "server/0")].concat()
    );
    assert!(status_at(&start).jobs.is_empty());
    // The status says it is done; its results are written out at the door, each to its file.
    let status = door(&start, &["status"]);
    assert!(status.said.contains("`two` done"), "{}", status.said);
    let out = pool.dir.join("out");
    let written = door(&start, &["result", "two", path(&pool.dir), "x"]);
    assert_ne!(written.code, Some(0), "{}", written.said);
    let written = door(
        &start,
        &["result", "two", &format!("{}/out", path(&pool.dir))],
    );
    assert_eq!(written.code, Some(0), "{}", written.said);
    match written.answer {
        Some(DoorAnswer::Results { job, files }) => {
            assert_eq!(job, "two");
            assert_eq!(files.len(), 3);
            for (item, file) in files.iter().enumerate() {
                assert_eq!((file.part.as_str(), file.item), ("sum", item as u64));
                assert_eq!(file.shape, Vec::<u64>::new());
                assert_eq!(
                    Path::new(&file.path),
                    out.join(format!("sum-{item}.safetensors"))
                );
                // A safetensors file of one tensor, named by its part, as the member made it.
                let sum = 1024.0 * (item + 1) as f32;
                let bytes = std::fs::read(&file.path).unwrap();
                let read = safetensors::SafeTensors::deserialize(&bytes).unwrap();
                assert_eq!(read.names(), ["sum"]);
                let tensor = read.tensor("sum").unwrap();
                assert_eq!(tensor.dtype(), safetensors::Dtype::F32);
                assert!(tensor.shape().is_empty());
                assert_eq!(tensor.data(), sum.to_le_bytes());
            }
        }
        other => panic!("{other:?}"),
    }
    // Not written over; and a job the pool never held has none.
    assert!(matches!(
        refused_at(&start, &["result", "two", path(&out)]),
        DoorRefusal::Unwritten { reason } if reason.contains("sum-0")
    ));
    assert!(matches!(
        refused_at(&start, &["result", "other", path(&out)]),
        DoorRefusal::NoJob { .. }
    ));
    // A result, computed from `site` data, named by a later job as a weight at `outside`:
    // refused, as the pool keeps it at `site`.
    let result = mag_mar::store::hash_of(&1024.0f32.to_le_bytes());
    let grid = pool.dir.join("grid");
    write_item(&grid, &[3; 4096]);
    let reuse = reuse_graph(&pool, &result, 4);
    assert_eq!(
        refused_at(
            &start,
            &["submit", path(&reuse), "--item", "grid", path(&grid)]
        ),
        DoorRefusal::BelowKnown {
            hash: result,
            known: Trust::Site,
            asked: Trust::Outside,
        }
    );
}

/// `spread`: `split`, `again` and `sum`, each pinned to the server, from the input `numbers` of
/// 1024 `f32`s an item to the job's result. `split` and `sum` take 14 GiB each, more than both
/// together fit on either of the server's devices (16 and 24 GiB), so each is placed on one of its
/// own. `again`, `split` once more, is marked replicable, but an edge comes into it from `split`
/// and goes out of it to `sum`, so its copies could not share the items: it is placed as an atomic
/// part is, on one device. Its path.
fn spread_on_the_server(pool: &Pool) -> PathBuf {
    let part = |name: &str, unit: &str, mark: &str, memory_bytes: u64| {
        serde_json::json!({
            "name": name,
            "unit": { "name": unit, "version": 1 },
            "mark": mark,
            "step": "item",
            "memory_bytes": memory_bytes,
            "weights": [],
            "tolerance": "exact",
            "pin": { "member": "server" }
        })
    };
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "spread", "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [
            part("split", "split", "atomic", 14 << 30),
            part("again", "split", "replicable", 1 << 20),
            part("sum", "sum", "atomic", 14 << 30),
        ],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "split", "dtype": "f32", "bytes": 4096 },
            { "from": "split", "to": "again", "dtype": "f32", "bytes": 4096 },
            { "from": "again", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let path = pool.dir.join("spread.json");
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn each_step_names_the_device_its_part_runs_on_among_its_members_devices() {
    let pool = Pool::new("devices");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");

    let items = numbered_items(&pool, 3);
    let taken = submit_with(&start, &spread_on_the_server(&pool), &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("`spread` is done, its 3 results in");

    // Where the pool placed each part at the submission: `split` and `sum` on one device of the
    // server's each, and `again` on one of the two.
    let entries = read_ledger(&pool).0.entries;
    let submit = entries
        .iter()
        .find(|e| matches!(&e.change, Change::Submit { graph, .. } if graph.job.name == "spread"))
        .unwrap();
    let chosen = &submit.record.candidates[submit.record.chosen.unwrap()];
    let places = &chosen
        .arrangements
        .iter()
        .find(|a| a.job == "spread")
        .unwrap()
        .places;
    let on = |p: usize| match &places[p] {
        Place::On(device) => device.clone(),
        other => panic!("{other:?}"),
    };
    let (split, again, sum) = (on(0), on(1), on(2));
    assert_ne!(split, sum, "{places:?}");
    assert!(again == split || again == sum, "{places:?}");

    // Each step names the device its part runs on, each part's own. Some are said after the job
    // is done: waited for.
    let limit = Instant::now() + HUNG;
    let steps = loop {
        let mut steps: Vec<(String, DeviceId, u64)> = read_ledger(&pool)
            .0
            .entries
            .iter()
            .filter_map(|e| match &e.change {
                Change::Step {
                    part, device, item, ..
                } => Some((part.clone(), device.clone(), *item)),
                _ => None,
            })
            .collect();
        steps.sort();
        if steps.len() >= 9 || Instant::now() > limit {
            break steps;
        }
        thread::sleep(Duration::from_millis(50));
    };
    let ran = |part: &str, device: &DeviceId| -> Vec<(String, DeviceId, u64)> {
        (0..3).map(|i| (part.into(), device.clone(), i)).collect()
    };
    let mut want = [ran("again", &again), ran("split", &split), ran("sum", &sum)].concat();
    want.sort();
    assert_eq!(steps, want);
}

#[test]
fn a_part_placed_again_runs_only_the_items_without_a_result_and_each_counts_once() {
    let pool = Pool::new("runs-again");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // A stand-in server, which the test speaks for: it answers the laptop's channel.
    let on_server = pool.credentials("server");
    let answering = TlsLink::bind(on_server.clone(), "127.0.0.1:0").unwrap();
    let port = answering.local_addr().unwrap().port();
    let mut control = join_on(
        on_server.clone(),
        &at,
        &join_with("server", Trust::Owner, 16 << 30, Some(port)),
    );

    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    assert_eq!(
        placed_of(control.word().unwrap()).work[0].pending,
        [0, 1, 2]
    );
    // What `split` made of each item, from the laptop: two rows of the item's numbers.
    let mut from_laptop = answering.accept(&["laptop"]).unwrap();
    for item in 0..3u64 {
        let tensor = from_laptop.recv_tensor().unwrap();
        assert_eq!(
            (tensor.step, tensor.shape.as_slice()),
            (item, &[2, 512][..])
        );
        let mut body = vec![0; 4096];
        from_laptop.read_body(&mut body).unwrap();
        assert_eq!(&body[..4], ((item + 1) as f32).to_le_bytes());
    }
    // It sends item 0's sum, twice: counted once.
    let result = |step: u64| mag_by::Tensor {
        from: "sum".into(),
        to: None,
        step,
        arrangement: 0,
        dtype: Dtype::F32,
        shape: vec![],
        bytes: 4,
    };
    let mut to_coordinator = open_on(on_server, &at, "two");
    for _ in 0..2 {
        to_coordinator
            .send_tensor(&result(0), &1024f32.to_le_bytes())
            .unwrap();
    }
    coordinating.says("takes the result of `sum` for item 0 of `two` from `server`: 1 of 3");
    coordinating.says(
        "has the result of `sum` for item 0 of `two` already: the one `server` sent again is not \
         counted again",
    );
    // Then it leaves: `sum`, pinned to the server, waits, and the laptop's `split` waits to send.
    to_coordinator.close().unwrap();
    control.send_word(&Control::Leave).unwrap();
    coordinating.says("`server` left");
    drop(from_laptop);

    // The server's own program joins: `sum` is placed again, and only items 1 and 2 run again.
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    server.says("runs `sum` of the job `two` on 2 items");
    laptop.says("runs `split` of the job `two` on 2 items");
    for (item, have) in [(1, 2), (2, 3)] {
        coordinating.says(&format!(
            "takes the result of `sum` for item {item} of `two` from `server`: {have} of 3"
        ));
    }
    coordinating.says("`two` is done, its 3 results in");
    assert!(
        !coordinating
            .said
            .iter()
            .any(|l| l.contains("for item 0 of `two` from `server`: 2 of 3")),
        "{:#?}",
        coordinating.said
    );
}

#[test]
fn more_items_than_a_sender_holds_untaken_go_through_each_counted_once() {
    let pool = Pool::new("window");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // 40 items, more than a sender holds before its part waits for the receiver's counts: the
    // laptop's to the server, and the server's results to the coordinator, go on only as each
    // receiver says it took them.
    let items = numbered_items(&pool, 40);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("`two` is done, its 40 results in");
    assert!(
        !coordinating
            .said
            .iter()
            .any(|l| l.contains("already: the one `server` sent again")),
        "{:#?}",
        coordinating.said
    );
    laptop.says("ran its parts of the job `two` through its 40 pending items");
    server.says("ran its parts of the job `two` through its 40 pending items");
}

/// The next channel `link` takes from one of `from`; the test fails if none comes.
fn accept_within(link: &Arc<TlsLink>, from: &'static [&'static str]) -> mag_mar::TlsChannel {
    let (tx, rx) = mpsc::channel();
    let link = link.clone();
    thread::spawn(move || {
        let _ = tx.send(link.accept(from));
    });
    rx.recv_timeout(HUNG).expect("no channel came").unwrap()
}

#[test]
fn a_tensor_its_receiver_refuses_is_held_and_sent_again_and_its_result_counts_once() {
    let pool = Pool::new("sent-again");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // A stand-in server, which the test speaks for: it refuses the first tensor the laptop
    // sends, as a member not yet told what is placed on it does, and takes what comes again.
    let on_server = pool.credentials("server");
    let answering = Arc::new(TlsLink::bind(on_server.clone(), "127.0.0.1:0").unwrap());
    let port = answering.local_addr().unwrap().port();
    let mut control = join_on(
        on_server.clone(),
        &at,
        &join_with("server", Trust::Owner, 16 << 30, Some(port)),
    );
    let items = numbered_items(&pool, 2);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    assert_eq!(placed_of(control.word().unwrap()).work[0].pending, [0, 1]);
    // Refused at its opening, as a member not yet told the job is placed on it drops it.
    drop(accept_within(&answering, &["laptop"]));
    // Item 0's, read and refused: its channel closed, as the receiver closes it on a refusal.
    let mut second = accept_within(&answering, &["laptop"]);
    assert_eq!(second.recv_tensor().unwrap().step, 0);
    second.read_body(&mut [0; 4096]).unwrap();
    second.close().unwrap();
    // Two channels that took nothing: the second wait is twice the first.
    laptop.says("its channel ended before `server` said it took them");
    laptop.says("tries again in 500ms");
    // A count of more than was sent is no count: the channel ends, and all is sent again.
    let mut third = accept_within(&answering, &["laptop"]);
    assert_eq!(third.recv_tensor().unwrap().step, 0);
    third.read_body(&mut [0; 4096]).unwrap();
    third.send_word(&Taken { tensors: 7 }).unwrap();
    laptop.says("it said it took 7 tensors");
    // Sent again on a new channel, item 0 first, and each taken.
    let mut again = accept_within(&answering, &["laptop"]);
    for item in 0..2u64 {
        assert_eq!(again.recv_tensor().unwrap().step, item);
        let mut body = [0; 4096];
        again.read_body(&mut body).unwrap();
        assert_eq!(&body[..4], ((item + 1) as f32).to_le_bytes());
        again.send_word(&Taken { tensors: item + 1 }).unwrap();
    }
    // As `sum`, each item's result to the coordinator: each counted once, and the job done.
    let mut to_coordinator = open_on(on_server, &at, "two");
    for item in 0..2u64 {
        let result = mag_by::Tensor {
            from: "sum".into(),
            to: None,
            step: item,
            arrangement: 0,
            dtype: Dtype::F32,
            shape: vec![],
            bytes: 4,
        };
        let sum = 1024.0 * (item + 1) as f32;
        to_coordinator
            .send_tensor(&result, &sum.to_le_bytes())
            .unwrap();
    }
    coordinating.says("takes the result of `sum` for item 1 of `two` from `server`: 2 of 2");
    coordinating.says("`two` is done, its 2 results in");
}

/// A coordinator and a laptop member, and a stand-in server which the test speaks for, joined
/// with a port of its own: the job `two` submitted with `n` numbered items, its `split` placed on
/// the laptop and its `sum` on the server. The programs come first, so that they are stopped
/// before the pool's directory is removed. `name` names that directory, which no other test of
/// this binary, running in the same process, may share.
struct WithStandIn {
    coordinating: Program,
    laptop: Program,
    at: String,
    start: PathBuf,
    /// Where the stand-in server takes the channels the laptop opens to it.
    answering: Arc<TlsLink>,
    on_server: Credentials,
    /// The stand-in's control channel, held open: dropped, the server is gone.
    _control: Speaks,
    /// The job's submission, as the coordinator told the server.
    submission: u64,
    pool: Pool,
}

fn with_stand_in(name: &str, n: usize) -> WithStandIn {
    let pool = Pool::new(name);
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // Patient: given notice, it ends with its leave recorded, not at its deadline, whatever the
    // load on the machine.
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    let on_server = pool.credentials("server");
    let answering = Arc::new(TlsLink::bind(on_server.clone(), "127.0.0.1:0").unwrap());
    let port = answering.local_addr().unwrap().port();
    let mut control = join_on(
        on_server.clone(),
        &at,
        &join_with("server", Trust::Owner, 16 << 30, Some(port)),
    );
    let items = numbered_items(&pool, n);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let mut placed = placed_of(control.word().unwrap());
    let work = placed.work.remove(0);
    assert_eq!(work.pending, (0..n as u64).collect::<Vec<_>>());
    WithStandIn {
        coordinating,
        laptop,
        at,
        start,
        answering,
        on_server,
        _control: control,
        submission: work.submission,
        pool,
    }
}

/// Says `refused` on `channel`, as a member says why before it closes a channel, and reads and
/// drops what the other end still sends, until it closes the channel: so that what it sent is
/// not left unread, which would reset the channel and lose the refusal with it.
fn refuse_on(channel: mag_mar::TlsChannel, refused: &Refused) {
    let (mut sending, mut receiving) = channel.split();
    sending.send_word(refused).unwrap();
    let _ = sending.close();
    while let Ok(incoming) = receiving.frame() {
        if receiving
            .read_body(&mut vec![0; incoming.body as usize])
            .is_err()
        {
            return;
        }
    }
}

/// The tensor of `split` for `sum` at the next item on `channel`, its body read: its step.
fn next_step(channel: &mut (impl Receiver + Sender)) -> u64 {
    let tensor = channel.recv_tensor().unwrap();
    assert_eq!(
        (tensor.from.as_str(), tensor.to.as_deref()),
        ("split", Some("sum"))
    );
    channel.read_body(&mut [0; 4096]).unwrap();
    tensor.step
}

#[test]
fn a_receiver_that_refuses_a_tensor_for_good_ends_its_job_as_failed_and_the_door_says_why() {
    let mut t = with_stand_in("tensor-refused-for-good", 2);
    // Item 0's, refused for a reason no word from the coordinator lifts, judged by the job's
    // submission: the laptop's part fails, rather than send it for ever.
    let reason = "it is F32 of 4096 bytes, and the edge carries F16 of 2048";
    let mut channel = accept_within(&t.answering, &["laptop"]);
    assert_eq!(next_step(&mut channel), 0);
    let refusal = Refused {
        reason: reason.into(),
        until_told: false,
        submission: Some(t.submission),
        taken: Some(0),
    };
    refuse_on(channel, &refusal);
    let why = format!("`server` refused what it made for `sum` at item 0: {reason}");
    t.laptop.says(&format!(
        "stops the job `two` at item 0: the part `split`: {why}"
    ));
    t.coordinating
        .says("`two` failed: the part `split` failed at item 0 on `laptop`");
    let progress = progress_of(&t.start, "two");
    assert_eq!(
        (progress.results, progress.failed),
        (
            0,
            Some(mag_by::Failure {
                part: "split".into(),
                item: Some(0),
                member: "laptop".into(),
                reason: why.clone(),
            })
        )
    );
    let status = door(&t.start, &["status"]);
    assert!(
        status.said.contains(&format!(
            "`two` failed, 0 of 2 results in: the part `split` failed at item 0 on `laptop`: \
             {why}"
        )),
        "{}",
        status.said
    );
    // Nothing of it is sent again: the laptop opens no channel to the server once it failed.
    let (tx, rx) = mpsc::channel();
    let answering = t.answering.clone();
    thread::spawn(move || {
        let _ = tx.send(answering.accept(&["laptop"]).is_ok());
    });
    assert!(rx.recv_timeout(Duration::from_secs(2)).is_err());
}

#[test]
fn a_tensor_refused_until_its_receiver_is_told_otherwise_is_sent_again_and_its_result_counts_once()
{
    let mut t = with_stand_in("refused-until-told", 2);
    // Twice refused, as a member not yet told what is placed on it refuses: a word from the
    // coordinator could lift it, so the laptop sends it again.
    let reason = "this member does not run the part `sum`";
    for time in 1..=2 {
        let mut channel = accept_within(&t.answering, &["laptop"]);
        assert_eq!(next_step(&mut channel), 0);
        let refusal = Refused {
            reason: reason.into(),
            until_told: true,
            submission: Some(t.submission),
            taken: Some(0),
        };
        refuse_on(channel, &refusal);
        t.laptop.says_times(
            &format!("`server` refused it until it is told otherwise: {reason}"),
            time,
        );
    }
    // Then taken: each item once, in order.
    let mut channel = accept_within(&t.answering, &["laptop"]);
    for item in 0..2u64 {
        assert_eq!(next_step(&mut channel), item);
        channel.send_word(&Taken { tensors: item + 1 }).unwrap();
    }
    // As `sum`, each item's result to the coordinator: each counted once, and the job done.
    let mut to_coordinator = open_on(t.on_server.clone(), &t.at, "two");
    for item in 0..2u64 {
        let result = mag_by::Tensor {
            from: "sum".into(),
            to: None,
            step: item,
            arrangement: 0,
            dtype: Dtype::F32,
            shape: vec![],
            bytes: 4,
        };
        to_coordinator
            .send_tensor(&result, &(item as f32).to_le_bytes())
            .unwrap();
    }
    t.coordinating.says("`two` is done, its 2 results in");
    let mut counted: Vec<u64> = read_ledger(&t.pool)
        .0
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Result { item, .. } => Some(*item),
            _ => None,
        })
        .collect();
    counted.sort_unstable();
    assert_eq!(counted, [0, 1]);
    assert!(!t.laptop.said("stops the job"), "{:#?}", t.laptop.said);
    assert!(
        !t.coordinating.said("`two` failed"),
        "{:#?}",
        t.coordinating.said
    );
}

#[test]
fn a_member_given_notice_leaves_only_once_its_receiver_has_counted_what_it_sent() {
    let mut t = with_stand_in("flush-on-notice", 130);
    // The laptop sends as many as its outbox holds, and its part waits: none is counted.
    let mut channel = accept_within(&t.answering, &["laptop"]);
    for item in 0..128u64 {
        assert_eq!(next_step(&mut channel), item);
    }
    // Its notice comes while all 128 are held. For 300 ms the count does not come, and the
    // laptop does not leave: it waits for the count before it gives its devices back.
    t.laptop.notice();
    t.laptop.says("has its notice");
    assert!(
        !t.coordinating
            .says_within("`laptop` left", Duration::from_millis(300)),
        "{:#?}",
        t.coordinating.said
    );
    // The last count, late: the laptop closes the channel, all it sent counted, and leaves.
    channel.send_word(&Taken { tensors: 128 }).unwrap();
    closed(&mut channel);
    t.coordinating.says("`laptop` left");
    let (status, _) = t.laptop.exits(HUNG);
    assert!(status.success(), "{status:?}");
    t.laptop.says("left: the coordinator recorded it");
}

#[test]
fn a_coordinator_started_again_counts_the_results_in_its_ledger_and_runs_only_the_rest() {
    let pool = Pool::new("restart-results");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    // Stand-ins for both members, which the test speaks for.
    let (on_laptop, on_server) = (pool.credentials("laptop"), pool.credentials("server"));
    let laptop_join = join_with("laptop", Trust::Site, 4 << 30, None);
    let server_join = join_with("server", Trust::Owner, 16 << 30, None);
    let laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let mut server = join_on(on_server.clone(), &at, &server_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    assert_eq!(placed_of(server.word().unwrap()).work[0].pending, [0, 1, 2]);
    let result = |step: u64| mag_by::Tensor {
        from: "sum".into(),
        to: None,
        step,
        arrangement: 0,
        dtype: Dtype::F32,
        shape: vec![],
        bytes: 4,
    };
    let send = |channel: &mut Speaks, step: u64| {
        channel
            .send_tensor(&result(step), &(step as f32).to_le_bytes())
            .unwrap()
    };
    let mut results = open_on(on_server.clone(), &at, "two");
    send(&mut results, 0);
    first.says("takes the result of `sum` for item 0 of `two` from `server`: 1 of 3");
    // Written once the coordinator waits for its next event, after the result's blob is synced.
    let limit = Instant::now() + HUNG;
    while !read_ledger(&pool)
        .0
        .entries
        .iter()
        .any(|e| matches!(e.change, Change::Result { .. }))
    {
        assert!(Instant::now() < limit, "the result is not in the ledger");
        thread::sleep(Duration::from_millis(20));
    }

    // Killed mid-run, and started again on its ledger: it knows item 0's result, and tells the
    // server, joining again, that only items 1 and 2 are pending.
    kill(&mut first);
    drop((laptop, server, results));
    let mut again = Program::spawn(Program::command(Some(&start)));
    again.says("knows 1 results of `two` from the ledger: their items run no more");
    again.says("coordinates");
    let _laptop = say_on(on_laptop, &at, &laptop_join);
    let mut server = say_on(on_server.clone(), &at, &server_join);
    assert!(matches!(server.word().unwrap(), Control::Joined { .. }));
    assert_eq!(placed_of(server.word().unwrap()).work[0].pending, [1, 2]);
    // Item 0 sent again is not counted again; items 1 and 2 finish the job.
    let mut results = open_on(on_server, &at, "two");
    for step in [0, 1, 2] {
        send(&mut results, step);
    }
    again.says("has the result of `sum` for item 0 of `two` already");
    again.says("takes the result of `sum` for item 2 of `two` from `server`: 3 of 3");
    again.says("`two` is done, its 3 results in");
    // One result in the ledger for each item, across both coordinators, and the job done.
    let (ledger, _) = read_ledger(&pool);
    let mut counted: Vec<u64> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Result { item, .. } => Some(*item),
            _ => None,
        })
        .collect();
    counted.sort_unstable();
    assert_eq!(counted, [0, 1, 2]);
    assert!(
        ledger
            .entries
            .iter()
            .any(|e| e.change == Change::Done { job: "two".into() })
    );
}

/// The next `Recorded` the coordinator says on `channel`, past any other word.
/// Reads `channel` until the coordinator says `steps` of the member's steps are recorded. It may
/// say fewer first, a sync falling between two steps said; it never says more, nor fewer than it
/// said before.
fn recorded_to(channel: &mut (impl Receiver + Sender), steps: u64) {
    let mut told = 0;
    loop {
        if let Control::Recorded { steps: now } = channel.word().unwrap() {
            assert!(
                told <= now && now <= steps,
                "told {now} after {told}, waiting for {steps}"
            );
            if now == steps {
                return;
            }
            told = now;
        }
    }
}

#[test]
fn a_member_is_told_its_steps_are_recorded_and_a_step_said_again_is_recorded_once() {
    let pool = Pool::new("recorded");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let (on_laptop, on_server) = (pool.credentials("laptop"), pool.credentials("server"));
    let _laptop = join_on(
        on_laptop,
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let mut server = join_on(
        on_server,
        &at,
        &join_with("server", Trust::Owner, 16 << 30, None),
    );
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    // Said under the arrangement it is told, as its runner would.
    let arrangement = work_placed(&mut server).work[0].arrangement;
    let on = |member: &str| mag_by::DeviceId {
        member: member.into(),
        index: 0,
    };
    let step = |item: u64, seconds: f64| Control::Stepped {
        job: "two".into(),
        part: "sum".into(),
        item,
        device: on("server"),
        arrangement,
        seconds,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
    };
    let steps_of = |pool: &Pool| -> Vec<(u64, f64)> {
        read_ledger(pool)
            .0
            .entries
            .iter()
            .filter_map(|e| match &e.change {
                Change::Step { item, seconds, .. } => Some((*item, *seconds)),
                _ => None,
            })
            .collect()
    };
    // Two steps said: told both are recorded, once they are in the ledger.
    server.send_word(&step(0, 0.25)).unwrap();
    server.send_word(&step(1, 0.25)).unwrap();
    recorded_to(&mut server, 2);
    assert_eq!(steps_of(&pool), [(0, 0.25), (1, 0.25)]);
    // Said again, as a member says what it was not told is recorded: recorded once, and told so.
    // Item 1 run again, in another time, is a step of its own.
    server.send_word(&step(1, 0.25)).unwrap();
    server.send_word(&step(1, 0.5)).unwrap();
    recorded_to(&mut server, 4);
    coordinating.says("`server` says again a step of `sum` on item 1 of `two`: recorded once");
    assert_eq!(steps_of(&pool), [(0, 0.25), (1, 0.25), (1, 0.5)]);
    // A step it says of a device it does not hold is told recorded, and not written.
    let Control::Stepped { job, part, .. } = step(2, 0.25) else {
        unreachable!()
    };
    let elsewhere = Control::Stepped {
        job,
        part,
        item: 2,
        device: on("laptop"),
        arrangement,
        seconds: 0.25,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
    };
    server.send_word(&elsewhere).unwrap();
    recorded_to(&mut server, 5);
    coordinating.says(
        "drops a step of `sum` on item 2 of `two` on laptop/0: said by `server`, which does not \
         hold the device",
    );
    assert_eq!(steps_of(&pool), [(0, 0.25), (1, 0.25), (1, 0.5)]);
}

// What a receiver holds ahead of its runner: tensors for a later item, counted once it is reached.

/// The pool of [`description`], with a fourth member, the phone, at `site`, offering its CPU.
fn with_phone() -> Description {
    let mut pool = description();
    pool.members.push(member("phone", Trust::Site, PATIENT));
    pool.offers.push(offer("phone", 0, 4 << 30));
    pool
}

/// A job of four parts: `a` splits an item of the input `inputs[0]` and `b` one of `inputs[1]`,
/// each input of the bytes given, `a` pinned to `on[0]` and `b` to `on[1]`; on the server, `x`
/// sums what `b` made, then `y` what `a` made, each a result. So the server takes `b`'s first at
/// each item: the reverse of the order a member running both `a` and `b` sends them in. The data
/// is kept at `site`.
fn crossed(pool: &Pool, job: &str, on: [&str; 2], inputs: [(&str, u64); 2]) -> PathBuf {
    let part = |name: &str, unit: &str, member: &str| {
        serde_json::json!({
            "name": name,
            "unit": { "name": unit, "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "exact",
            "pin": { "member": member }
        })
    };
    let mut declared: Vec<serde_json::Value> = Vec::new();
    for (name, bytes) in inputs {
        if !declared.iter().any(|i| i["name"] == name) {
            declared.push(serde_json::json!({ "name": name, "bytes": bytes, "keep": "site" }));
        }
    }
    let edge = |from: &str, to: Option<&str>, bytes: u64| match to {
        Some(to) => serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": bytes }),
        None => serde_json::json!({ "from": from, "dtype": "f32", "bytes": bytes }),
    };
    let [(for_a, a_bytes), (for_b, b_bytes)] = inputs;
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": declared,
        "parts": [
            part("a", "split", on[0]),
            part("b", "split", on[1]),
            part("x", "sum", "server"),
            part("y", "sum", "server"),
        ],
        "chains": [],
        "edges": [
            edge(for_a, Some("a"), a_bytes),
            edge(for_b, Some("b"), b_bytes),
            edge("b", Some("x"), b_bytes),
            edge("a", Some("y"), a_bytes),
            edge("x", None, 4),
            edge("y", None, 4),
        ]
    });
    let path = pool.dir.join(format!("{job}.json"));
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// `n` items of `bytes` bytes each in the pool's directory, `name-i`, item `i` all `i + 1` as
/// `f32`: their paths.
fn items_of(pool: &Pool, name: &str, n: usize, bytes: usize) -> Vec<PathBuf> {
    (0..n)
        .map(|i| {
            let path = pool.dir.join(format!("{name}-{i}"));
            let bytes: Vec<u8> = std::iter::repeat_n((i + 1) as f32, bytes / 4)
                .flat_map(f32::to_le_bytes)
                .collect();
            write_item(&path, &bytes);
            path
        })
        .collect()
}

/// `door submit` of `graph` with the items of each input.
fn submit_inputs(start: &Path, graph: &Path, inputs: &[(&str, &[PathBuf])]) -> Asked {
    let mut args = vec!["submit", path(graph)];
    for (input, items) in inputs {
        for item in *items {
            args.extend(["--item", input, path(item)]);
        }
    }
    door(start, &args)
}

/// Opens the job `job`'s channel to `to`, where `placed` announces it answers, on `credentials`:
/// its sending half, and each word the other end says on it, as JSON, as it comes.
/// A stand-in's sending half on a job's channel, and the arrangement of the job's work it was
/// told: what it sends is made under it.
struct Sending {
    channel: mag_mar::TlsSender,
    arrangement: u64,
}

fn dial_announced(
    credentials: Credentials,
    placed: &mag_mar::placed::Placed,
    to: &str,
    job: &str,
) -> (Sending, mpsc::Receiver<serde_json::Value>) {
    let arrangement = placed
        .work
        .iter()
        .find(|w| w.graph.job.name == job)
        .unwrap_or_else(|| panic!("no work of `{job}` is placed: {placed:?}"))
        .arrangement;
    let address = placed
        .peers
        .iter()
        .find(|p| p.member == to)
        .and_then(|p| p.address.clone())
        .unwrap_or_else(|| panic!("`{to}` is not announced with an address: {placed:?}"));
    let channel = TlsLink::new(credentials)
        .unwrap()
        .open(to, &address, job)
        .unwrap();
    let (sending, mut receiving) = channel.split();
    let (tx, words) = mpsc::channel();
    thread::spawn(move || {
        while let Ok(word) = receiving.recv_word::<serde_json::Value>() {
            if tx.send(word).is_err() {
                return;
            }
        }
    });
    let sending = Sending {
        channel: sending,
        arrangement,
    };
    (sending, words)
}

/// Sends on `sending` what the part `from` made for `to` at `item`, as `split` makes it of an
/// item of `bytes` bytes, under the arrangement `sending` was told.
fn send_split(sending: &mut Sending, (from, to): (&str, &str), item: u64, bytes: u64) {
    let tensor = mag_by::Tensor {
        from: from.into(),
        to: Some(to.into()),
        step: item,
        arrangement: sending.arrangement,
        dtype: Dtype::F32,
        shape: vec![2, bytes / 8],
        bytes,
    };
    let body: Vec<u8> = std::iter::repeat_n((item + 1) as f32, bytes as usize / 4)
        .flat_map(f32::to_le_bytes)
        .collect();
    sending.channel.send_tensor(&tensor, &body).unwrap();
}

/// Sends on a channel what the part `from` made for `to` at `item`, as [`send_split`] does, the
/// channel's tensors sent in the order of their items from item 0, each once fewer than 16 of
/// those before it are uncounted. It keeps to 16, not to the 128 an outbox holds and a receiver
/// refuses a channel past, so that the tests that use it hold little ahead. It waits for counts
/// in what the other end says on the channel, the last heard in `counted`; the test fails if none
/// comes.
fn send_as_outbox(
    (sending, words, counted): (&mut Sending, &mpsc::Receiver<serde_json::Value>, &mut u64),
    (from, to): (&str, &str),
    item: u64,
) {
    let limit = Instant::now() + HUNG;
    while item - *counted >= 16 {
        let left = limit.saturating_duration_since(Instant::now());
        match words.recv_timeout(left) {
            Ok(word) => *counted = count_in(&word).map_or(*counted, |n| n.max(*counted)),
            Err(_) => panic!("item {item} not sent: {counted} counted"),
        }
    }
    send_split(sending, (from, to), item, 4096);
}

/// The count `word` says, if it is one.
fn count_in(word: &serde_json::Value) -> Option<u64> {
    serde_json::from_value::<Taken>(word.clone())
        .ok()
        .map(|t| t.tensors)
}

/// The counts heard in `words` until one reaches `n`; the test fails if none does.
fn counts_to(words: &mpsc::Receiver<serde_json::Value>, n: u64) -> Vec<u64> {
    let limit = Instant::now() + HUNG;
    let mut counts = Vec::new();
    while counts.last() < Some(&n) {
        let left = limit.saturating_duration_since(Instant::now());
        match words.recv_timeout(left) {
            Ok(word) => counts.extend(count_in(&word)),
            Err(_) => panic!("no count of {n}; heard {counts:?}"),
        }
    }
    counts
}

/// Asks on `sending` for a blob the other end gives no one, waits in `words` for its answer, then
/// 1 s more: the counts heard meanwhile. Its answer comes once the thread serving the channel
/// there has handled all that was sent before the ask, and a count due by then is said within the
/// second.
fn counts_once_handled(
    sending: &mut Sending,
    words: &mpsc::Receiver<serde_json::Value>,
) -> Vec<u64> {
    let hash = mag_mar::store::hash_of(b"given to no one");
    sending.channel.send_word(&Fetch::Ask { hash }).unwrap();
    let mut counts = Vec::new();
    loop {
        let word = words.recv_timeout(HUNG).expect("no answer to the ask");
        if let Some(count) = count_in(&word) {
            counts.push(count);
            continue;
        }
        assert!(
            matches!(
                serde_json::from_value(word.clone()),
                Ok(Fetch::NotGiven { .. })
            ),
            "{word}"
        );
        break;
    }
    let until = Instant::now() + Duration::from_secs(1);
    while let Ok(word) = words.recv_timeout(until.saturating_duration_since(Instant::now())) {
        counts.extend(count_in(&word));
    }
    counts
}

/// The steps of `part` the ledger holds once it holds `n` of them and 1 s has gone by since: so
/// that a runner that goes on past them is seen to.
fn steps_after(pool: &Pool, part: &str, n: usize) -> usize {
    let steps = || {
        read_ledger(pool)
            .0
            .entries
            .iter()
            .filter(|e| matches!(&e.change, Change::Step { part: p, .. } if p == part))
            .count()
    };
    let limit = Instant::now() + HUNG;
    while steps() < n {
        assert!(
            Instant::now() < limit,
            "{} steps of `{part}`, not {n}",
            steps()
        );
        thread::sleep(Duration::from_millis(50));
    }
    thread::sleep(Duration::from_secs(1));
    steps()
}

/// Each result in the ledger, by its part and item, in order.
fn results_in(pool: &Pool) -> Vec<(String, u64)> {
    let mut results: Vec<(String, u64)> = read_ledger(pool)
        .0
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Result { part, item, .. } => Some((part.clone(), *item)),
            _ => None,
        })
        .collect();
    results.sort();
    results
}

/// Each of `parts`' results for items `0..n`, in order.
fn every_result(parts: &[&str], n: u64) -> Vec<(String, u64)> {
    parts
        .iter()
        .flat_map(|p| (0..n).map(move |i| (p.to_string(), i)))
        .collect()
}

#[test]
fn a_receiver_counts_a_tensor_for_a_later_item_only_once_its_runner_reaches_it() {
    let pool = Pool::new("ahead");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, with_phone());
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), with_phone());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // Stand-ins for the laptop, which runs `a`, and the phone, which runs `b`: the test speaks
    // for both.
    let (on_laptop, on_phone) = (pool.credentials("laptop"), pool.credentials("phone"));
    let mut laptop = join_on(
        on_laptop.clone(),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let _phone = join_on(
        on_phone.clone(),
        &at,
        &join_with("phone", Trust::Site, 4 << 30, None),
    );
    let items = numbered_items(&pool, 40);
    let graph = crossed(&pool, "held", ["laptop", "phone"], [("numbers", 4096); 2]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    server.says("runs `x`, `y` of the job `held` on 40 items");

    // What `a` made for `y` at items 0 to 16, as an outbox sends it: 16 at once, and the 17th once
    // item 0's is counted. The server's runner is held at item 0, where `x` waits for what `b`
    // made, which the phone has not sent: only item 0's is counted.
    let (mut from_laptop, laptop_words) = dial_announced(on_laptop, &placed, "server", "held");
    for item in 0..16 {
        send_split(&mut from_laptop, ("a", "y"), item, 4096);
    }
    assert_eq!(counts_to(&laptop_words, 1), [1]);
    send_split(&mut from_laptop, ("a", "y"), 16, 4096);
    assert_eq!(
        counts_once_handled(&mut from_laptop, &laptop_words),
        Vec::<u64>::new()
    );
    // Item 0's of `b`: the runner goes on to item 1 and is held there. Item 1's of `a` is counted
    // as it does, and no more.
    let (mut from_phone, phone_words) = dial_announced(on_phone, &placed, "server", "held");
    send_split(&mut from_phone, ("b", "x"), 0, 4096);
    assert_eq!(counts_to(&phone_words, 1), [1]);
    assert_eq!(counts_to(&laptop_words, 2), [2]);
    assert_eq!(
        counts_once_handled(&mut from_laptop, &laptop_words),
        Vec::<u64>::new()
    );
    // The runner let go, the rest sent as outboxes send it: each channel's counts reach 40, and
    // each item's results are counted once.
    let (mut phone_counted, mut laptop_counted) = (1, 2);
    for item in 1..40 {
        let phone = (&mut from_phone, &phone_words, &mut phone_counted);
        send_as_outbox(phone, ("b", "x"), item);
        if item + 16 < 40 {
            let laptop = (&mut from_laptop, &laptop_words, &mut laptop_counted);
            send_as_outbox(laptop, ("a", "y"), item + 16);
        }
    }
    assert_eq!(counts_to(&phone_words, 40).last(), Some(&40));
    assert_eq!(counts_to(&laptop_words, 40).last(), Some(&40));
    coordinating.says("`held` is done, its 80 results in");
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
    assert_eq!(results_in(&pool), every_result(&["x", "y"], 40));
}

#[test]
fn a_receiver_refusing_a_tensor_for_good_says_it_took_those_before_it_counted_or_held_ahead() {
    let pool = Pool::new("taken-before");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, with_phone());
    with_state(&pool, &start);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), with_phone());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // Stand-ins for the laptop, which runs `a`, and the phone, which runs `b` and sends nothing:
    // the server's runner is held at item 0, where `x` waits for what `b` made.
    let (on_laptop, on_phone) = (pool.credentials("laptop"), pool.credentials("phone"));
    let mut laptop = join_on(
        on_laptop.clone(),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let _phone = join_on(
        on_phone,
        &at,
        &join_with("phone", Trust::Site, 4 << 30, None),
    );
    let items = numbered_items(&pool, 4);
    let graph = crossed(&pool, "held", ["laptop", "phone"], [("numbers", 4096); 2]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    server.says("runs `x`, `y` of the job `held` on 4 items");

    // What `a` made for `y` at items 0 to 2: item 0's counted, items 1 and 2 held ahead. Then
    // item 3's, of another dtype than the edge carries: refused for good, the refusal saying the
    // three taken before it, counted or not.
    let (mut from_laptop, laptop_words) = dial_announced(on_laptop, &placed, "server", "held");
    for item in 0..3 {
        send_split(&mut from_laptop, ("a", "y"), item, 4096);
    }
    assert_eq!(counts_to(&laptop_words, 1), [1]);
    let tensor = mag_by::Tensor {
        from: "a".into(),
        to: Some("y".into()),
        step: 3,
        arrangement: from_laptop.arrangement,
        dtype: Dtype::F16,
        shape: vec![2, 1024],
        bytes: 4096,
    };
    from_laptop
        .channel
        .send_tensor(&tensor, &[0; 4096])
        .unwrap();
    let refusal = refusal_in(&laptop_words);
    assert_eq!(
        (refusal.reason.as_str(), refusal.until_told, refusal.taken),
        (
            "it is F16 of 4096 bytes, and the edge carries F32 of 4096",
            false,
            Some(3)
        )
    );
}

/// A coordinator, a server and a laptop as programs, and the phone as a stand-in the test speaks
/// for, joined: the job `held`, [`crossed`] with `a` on the laptop and `b` on the phone, submitted
/// with `n` items of `bytes` bytes of the input `big` for `a` and of 4096 bytes of `small` for
/// `b`. The programs come first, so that they are stopped before the pool's directory is removed.
struct HeldByPhone {
    coordinating: Program,
    laptop: Program,
    _server: Program,
    /// The phone's sending half on the job's channel to the server, opened, what the server says
    /// on it, and the last count heard there.
    from_phone: Sending,
    phone_heard: mpsc::Receiver<serde_json::Value>,
    phone_counted: u64,
    /// The phone's control channel, held open: dropped, the phone is gone, and the job waits.
    _phone: Speaks,
    pool: Pool,
}

fn held_by_phone(name: &str, n: usize, bytes: usize) -> HeldByPhone {
    let pool = Pool::new(name);
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, with_phone());
    with_state(&pool, &start);
    let (coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), with_phone());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), with_phone());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    let on_phone = pool.credentials("phone");
    let mut phone = join_on(
        on_phone.clone(),
        &at,
        &join_with("phone", Trust::Site, 4 << 30, None),
    );
    let (big, small) = (
        items_of(&pool, "big", n, bytes),
        items_of(&pool, "small", n, 4096),
    );
    let graph = crossed(
        &pool,
        "held",
        ["laptop", "phone"],
        [("big", bytes as u64), ("small", 4096)],
    );
    let taken = submit_inputs(&start, &graph, &[("big", &big), ("small", &small)]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(phone.word().unwrap());
    laptop.says(&format!("runs `a` of the job `held` on {n} items"));
    server.says(&format!("runs `x`, `y` of the job `held` on {n} items"));
    let (from_phone, heard) = dial_announced(on_phone, &placed, "server", "held");
    HeldByPhone {
        coordinating,
        laptop,
        _server: server,
        from_phone,
        phone_heard: heard,
        phone_counted: 0,
        _phone: phone,
        pool,
    }
}

#[test]
fn a_sender_to_a_receiver_held_at_an_item_holds_128_tensors_uncounted_and_goes_on_as_it_does() {
    let mut t = held_by_phone("ahead-128", 150, 4096);
    // The server held at item 0, the laptop's runner makes items 0 to 129 of `a` and waits: item
    // 0's counted, 128 held uncounted, and the 130th made and not yet handed to its outbox.
    assert_eq!(steps_after(&t.pool, "a", 130), 130);
    // Items 0 to 4 of `b`: the server's runner goes on to item 5, and the laptop's to item 134.
    for item in 0..5 {
        send_split(&mut t.from_phone, ("b", "x"), item, 4096);
    }
    assert_eq!(steps_after(&t.pool, "a", 135), 135);
    // The rest, as an outbox sends it: both run through every item.
    for item in 5..150 {
        let phone = (&mut t.from_phone, &t.phone_heard, &mut t.phone_counted);
        send_as_outbox(phone, ("b", "x"), item);
    }
    t.coordinating.says("`held` is done, its 300 results in");
    t.laptop
        .says("ran its parts of the job `held` through its 150 pending items");
    assert_eq!(results_in(&t.pool), every_result(&["x", "y"], 150));
}

#[test]
fn a_sender_to_a_receiver_held_at_an_item_holds_one_tensor_of_40_mib_uncounted() {
    let mut t = held_by_phone("ahead-40-mib", 4, 40 << 20);
    // Item 0's counted, item 1's held, item 2's made: 80 MiB would be more than an outbox holds.
    assert_eq!(steps_after(&t.pool, "a", 3), 3);
    for item in 0..4 {
        send_split(&mut t.from_phone, ("b", "x"), item, 4096);
    }
    t.coordinating.says("`held` is done, its 8 results in");
    t.laptop
        .says("ran its parts of the job `held` through its 4 pending items");
    assert_eq!(results_in(&t.pool), every_result(&["x", "y"], 4));
}

#[test]
fn two_tensors_of_40_mib_one_item_needs_sent_in_the_reverse_of_the_order_it_takes_them_arrive() {
    let pool = Pool::new("crossed-40-mib");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    // The laptop runs `a` and `b`, and sends what `a` made, for `y`, before what `b` made, for
    // `x`; the server takes `x`'s first. Together they are more than the laptop's outbox holds:
    // were neither counted before it is taken, each would wait for the other for ever.
    let big = items_of(&pool, "big", 2, 40 << 20);
    let graph = crossed(&pool, "pair", ["laptop", "laptop"], [("big", 40 << 20); 2]);
    let began = Instant::now();
    let taken = submit_inputs(&start, &graph, &[("big", &big)]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `a`, `b` of the job `pair` on 2 items");
    coordinating.says("`pair` is done, its 4 results in");
    println!("`pair` done {:?} after it was submitted", began.elapsed());
    assert_eq!(results_in(&pool), every_result(&["x", "y"], 2));
}

#[test]
fn a_tensor_sent_again_after_its_channel_was_lost_for_an_input_taken_is_counted_at_once() {
    let pool = Pool::new("again-taken");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // A stand-in laptop, which runs `split`: the test speaks for it.
    let on_laptop = pool.credentials("laptop");
    let mut laptop = join_on(
        on_laptop.clone(),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let items = numbered_items(&pool, 2);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    // Told after the laptop, the server takes no channel for the job until it is.
    server.says("runs `sum` of the job `two` on 2 items");
    // Item 0's, taken by the server's runner, which sends its result; the channel is lost before
    // the laptop hears it counted.
    let (mut first, _) = dial_announced(on_laptop.clone(), &placed, "server", "two");
    send_split(&mut first, ("split", "sum"), 0, 4096);
    coordinating.says("takes the result of `sum` for item 0 of `two` from `server`: 1 of 2");
    drop(first);
    // Sent again on a new channel: counted at once, though the runner takes it no more.
    let (mut again, words) = dial_announced(on_laptop, &placed, "server", "two");
    send_split(&mut again, ("split", "sum"), 0, 4096);
    assert_eq!(counts_to(&words, 1), [1]);
    send_split(&mut again, ("split", "sum"), 1, 4096);
    assert_eq!(counts_to(&words, 2), [2]);
    coordinating.says("`two` is done, its 2 results in");
    server.says("ran its parts of the job `two` through its 2 pending items");
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
    assert_eq!(results_in(&pool), every_result(&["sum"], 2));
}

#[test]
fn a_refusal_for_good_of_a_tensor_behind_others_held_ahead_fails_the_part_at_its_own_item() {
    let mut t = with_stand_in("refused-behind", 4);
    // Items 0 to 2 taken and none counted, as a receiver holds what is ahead of its runner; item
    // 2's refused for good: the part fails at item 2, not at the first sent and not counted.
    let reason = "it is F32 of 4096 bytes, and the edge carries F16 of 2048";
    let mut channel = accept_within(&t.answering, &["laptop"]);
    for item in 0..3 {
        assert_eq!(next_step(&mut channel), item);
    }
    let refusal = Refused {
        reason: reason.into(),
        until_told: false,
        submission: Some(t.submission),
        taken: Some(2),
    };
    refuse_on(channel, &refusal);
    let why = format!("`server` refused what it made for `sum` at item 2: {reason}");
    t.laptop.says(&format!(
        "stops the job `two` at item 2: the part `split`: {why}"
    ));
    t.coordinating
        .says("`two` failed: the part `split` failed at item 2 on `laptop`");
    let status = door(&t.start, &["status"]);
    assert!(
        status.said.contains(&format!(
            "the part `split` failed at item 2 on `laptop`: {why}"
        )),
        "{}",
        status.said
    );
}

// The arrangement of its job a tensor is made under.

/// A relay of the bytes between a member and the coordinator it dials: what the coordinator says
/// waits in it while it is held, so that the member is told late, as over a slow network. What
/// the member says goes through, unless the relay is cut: then nothing goes either way.
struct Relay {
    /// Where the member dials.
    at: String,
    held: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    /// When it last passed anything on over the member's control channel, just before it did: to
    /// the member, and to the coordinator. That channel is the first the member dials; one it
    /// fetches a blob on may say its last word after it, and no silence counts from that.
    passed: [Arc<Mutex<Instant>>; 2],
}

impl Relay {
    fn to(coordinator: &str) -> Relay {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap().to_string();
        let held = Arc::new(AtomicBool::new(false));
        let muted = Arc::new(AtomicBool::new(false));
        let (coordinator, h, m) = (coordinator.to_string(), held.clone(), muted.clone());
        let passed = [(); 2].map(|()| Arc::new(Mutex::new(Instant::now())));
        let [to_member, to_coordinator] = passed.clone();
        thread::spawn(move || {
            for (i, member) in listener.incoming().enumerate() {
                let Ok(member) = member else { return };
                let Ok(to) = TcpStream::connect(&coordinator) else {
                    continue;
                };
                let kept = |passed: &Arc<Mutex<Instant>>| (i == 0).then(|| passed.clone());
                relay(
                    member.try_clone().unwrap(),
                    to.try_clone().unwrap(),
                    m.clone(),
                    kept(&to_coordinator),
                );
                relay(to, member, h.clone(), kept(&to_member));
            }
        });
        Relay {
            at,
            held,
            muted,
            passed,
        }
    }

    fn hold(&self, held: bool) {
        self.held.store(held, std::sync::atomic::Ordering::SeqCst);
    }

    /// Nothing goes either way while it is cut, as over a link that stalls; what was said
    /// meanwhile goes once it is not.
    fn cut(&self, cut: bool) {
        self.hold(cut);
        self.muted.store(cut, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Copies what `from` says to `to`, on a thread of its own, each piece waiting while `held` is,
/// the time kept in `passed`, if it is given one, just before it goes.
fn relay(
    mut from: TcpStream,
    mut to: TcpStream,
    held: Arc<AtomicBool>,
    passed: Option<Arc<Mutex<Instant>>>,
) {
    thread::spawn(move || {
        let mut bytes = [0; 1 << 14];
        while let Ok(n @ 1..) = from.read(&mut bytes) {
            while held.load(std::sync::atomic::Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(10));
            }
            if let Some(passed) = &passed {
                *passed.lock().unwrap() = Instant::now();
            }
            if to.write_all(&bytes[..n]).is_err() {
                break;
            }
        }
        let _ = to.shutdown(std::net::Shutdown::Both);
    });
}

/// The refusal heard in `words`; the test fails if none comes.
fn refusal_in(words: &mpsc::Receiver<serde_json::Value>) -> Refused {
    let limit = Instant::now() + HUNG;
    loop {
        let left = limit.saturating_duration_since(Instant::now());
        let word = words.recv_timeout(left).expect("no refusal");
        if let Ok(refused) = serde_json::from_value::<Refused>(word) {
            return refused;
        }
    }
}

/// The next word on a member's control channel that places work on it, past any that place none.
fn work_placed(control: &mut (impl Receiver + Sender)) -> mag_mar::placed::Placed {
    loop {
        let word = control.word().unwrap();
        if matches!(word, Control::Placed { .. }) {
            let placed = placed_of(word);
            if !placed.work.is_empty() {
                return placed;
            }
        }
    }
}

/// The place in `pool`'s ledger of the last entry `what` holds of.
fn last_entry(pool: &Pool, what: fn(&Change) -> bool) -> u64 {
    let (ledger, text) = read_ledger(pool);
    ledger
        .entries
        .iter()
        .rposition(|e| what(&e.change))
        .unwrap_or_else(|| panic!("no such entry: {text}")) as u64
}

#[test]
fn a_receiver_told_late_refuses_what_is_made_under_a_later_arrangement_until_told_and_loses_none() {
    let pool = Pool::new("told-late");
    // Patient members: a word the relay holds for seconds is late, not a cut, which half a
    // grace of silence would be.
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, description());
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // The server dials the coordinator through a relay the test holds.
    let relay = Relay::to(&at);
    let server_start = pool.start_in(
        "server",
        Some("127.0.0.1:0"),
        Some(&relay.at),
        description(),
    );
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // A stand-in laptop, which runs `split`: the test speaks for it. It offers two devices, each
    // of a backend no other member has.
    let on_laptop = pool.credentials("laptop");
    let backends = [Backend::Mlx, Backend::Rocm];
    let laptop_join = Control::Join {
        member: member("laptop", Trust::Site, PATIENT),
        offers: (0..2)
            .map(|i| Offer {
                backend: backends[i as usize],
                ..offer("laptop", i, 4 << 30)
            })
            .collect(),
        port: None,
        runs: vec![],
    };
    let mut laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    // Each arrangement numbered by the place in the ledger of the entry that made it.
    let mut before = placed_of(laptop.word().unwrap());
    let first = before.work[0].arrangement;
    assert_eq!(
        first,
        last_entry(&pool, |c| matches!(c, Change::Submit { .. }))
    );
    server.says("runs `sum` of the job `two` on 3 items");

    // Held, the server is told nothing more. The device `split` runs on is taken back by need:
    // `split` goes at once to the laptop's other device, under an arrangement of its own, which
    // the laptop is told. The server's runner of `sum` under the one before runs on.
    let on = match &status_at(&start).jobs[0].arrangement.places[0] {
        Place::On(d) => d.clone(),
        other => panic!("{other:?}"),
    };
    let kind = [r#"{"backend":"mlx"}"#, r#"{"backend":"rocm"}"#][on.index as usize];
    relay.hold(true);
    // A deadline longer than the members' time, or the door refuses it; the laptop gives the
    // device at once.
    let asking = {
        let start = start.clone();
        thread::spawn(move || take_back(&start, kind, "90"))
    };
    let placed = loop {
        match laptop.word().unwrap() {
            Control::GiveBack { device: d, .. } => {
                assert_eq!(d, on);
                laptop.send_word(&Control::GaveBack { device: d }).unwrap();
            }
            word @ Control::Placed { .. } => {
                before = placed_after(word, &before);
                if before.work.first().is_some_and(|w| w.arrangement != first) {
                    break before;
                }
            }
            _ => {}
        }
    };
    assert_eq!(asking.join().unwrap().0, on);
    let later = placed.work[0].arrangement;
    assert_eq!(
        later,
        last_entry(&pool, |c| matches!(c, Change::GiveUp { .. }))
    );
    assert!(first < later, "{first}, {later}");

    // What `split` makes under it, sent while the server is told the one before: the runner
    // there takes none of it, and the server refuses it until it is told otherwise.
    let began = Instant::now();
    let (mut sending, words) = dial_announced(on_laptop.clone(), &placed, "server", "two");
    send_split(&mut sending, ("split", "sum"), 0, 4096);
    let refusal = refusal_in(&words);
    let reason = format!(
        "it was made under the arrangement {later} of `two`, and this member is told {first}"
    );
    assert_eq!(
        (refusal.reason.as_str(), refusal.until_told, refusal.taken),
        (reason.as_str(), true, Some(0))
    );
    server.says(&format!(
        "{reason}, until it is told otherwise, on the job `two`'s channel: closed"
    ));

    // Told 5 s after the laptop began to send under it, the server's next runner starts.
    thread::sleep((began + Duration::from_secs(5)).saturating_duration_since(Instant::now()));
    assert!(results_in(&pool).is_empty());
    relay.hold(false);
    server.says_times("runs `sum` of the job `two` on 3 items", 2);
    // What a sender not yet told of the later arrangement sends: counted at once, and dropped,
    // so no result comes of it.
    let (mut stale, stale_words) = dial_announced(on_laptop.clone(), &placed, "server", "two");
    stale.arrangement = first;
    send_split(&mut stale, ("split", "sum"), 0, 4096);
    assert_eq!(counts_to(&stale_words, 1), [1]);
    server.says(&format!(
        "counts and drops what `laptop` sent of `split` for `sum` at item 0, on the job `two`'s \
         channel: it was made under its arrangement {first}"
    ));
    assert!(
        !coordinating.says_within("takes the result of `sum`", Duration::from_secs(1)),
        "{:#?}",
        coordinating.said
    );
    // Sent again under the later one, it is taken: the job ends done, each result counted once.
    let (mut sending, words) = dial_announced(on_laptop, &placed, "server", "two");
    for item in 0..3 {
        send_split(&mut sending, ("split", "sum"), item, 4096);
    }
    assert_eq!(counts_to(&words, 3).last(), Some(&3));
    coordinating.says("`two` is done, its 3 results in");
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
    assert_eq!(results_in(&pool), every_result(&["sum"], 3));
}

#[test]
fn a_receiver_told_another_arrangement_counts_what_it_held_ahead_under_the_one_before() {
    let pool = Pool::new("told-first");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    with_state(&pool, &start);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), brief());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // A stand-in laptop, which runs `split`: the test speaks for it. It offers two devices, each
    // of a backend no other member has.
    let on_laptop = pool.credentials("laptop");
    let backends = [Backend::Mlx, Backend::Rocm];
    let laptop_join = Control::Join {
        member: member("laptop", Trust::Site, GIVE_BACK),
        offers: (0..2)
            .map(|i| Offer {
                backend: backends[i as usize],
                ..offer("laptop", i, 4 << 30)
            })
            .collect(),
        port: None,
        runs: vec![],
    };
    let mut laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let mut before = placed_of(laptop.word().unwrap());
    let first = before.work[0].arrangement;
    server.says("runs `sum` of the job `two` on 3 items");

    // What `split` made for `sum` at items 1 and 2: the server's runner, at item 0, holds them
    // ahead and counts none.
    let (mut sending, words) = dial_announced(on_laptop, &before, "server", "two");
    for item in 1..3 {
        send_split(&mut sending, ("split", "sum"), item, 4096);
    }
    assert_eq!(counts_once_handled(&mut sending, &words), Vec::<u64>::new());

    // The device `split` runs on taken back by need: `split` goes to the laptop's other device,
    // under an arrangement of its own, which the server is told at once. Its runner of `sum`
    // under the one before ends, and what that one held ahead is counted on the same channel,
    // no item reached.
    let on = match &status_at(&start).jobs[0].arrangement.places[0] {
        Place::On(d) => d.clone(),
        other => panic!("{other:?}"),
    };
    let kind = [r#"{"backend":"mlx"}"#, r#"{"backend":"rocm"}"#][on.index as usize];
    let asking = {
        let start = start.clone();
        thread::spawn(move || take_back(&start, kind, "10"))
    };
    loop {
        match laptop.word().unwrap() {
            Control::GiveBack { device: d, .. } => {
                assert_eq!(d, on);
                laptop.send_word(&Control::GaveBack { device: d }).unwrap();
            }
            word @ Control::Placed { .. } => {
                before = placed_after(word, &before);
                if before.work.first().is_some_and(|w| w.arrangement != first) {
                    break;
                }
            }
            _ => {}
        }
    }
    assert_eq!(asking.join().unwrap().0, on);
    server.says_times("runs `sum` of the job `two` on 3 items", 2);
    assert_eq!(counts_to(&words, 2), [2]);
    assert!(results_in(&pool).is_empty());
}

#[test]
fn a_coordinator_started_again_tells_an_arrangement_by_the_same_number_and_no_runner_starts_again()
{
    let pool = Pool::new("restart-arranged");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // A stand-in laptop, which runs `split`: the test speaks for it.
    let on_laptop = pool.credentials("laptop");
    let laptop_join = join_with("laptop", Trust::Site, 4 << 30, None);
    let mut laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    server.says("runs `sum` of the job `two` on 3 items");
    // Item 0's, and its result counted and in the ledger.
    let (mut sending, words) = dial_announced(on_laptop.clone(), &placed, "server", "two");
    send_split(&mut sending, ("split", "sum"), 0, 4096);
    assert_eq!(counts_to(&words, 1), [1]);
    first.says("takes the result of `sum` for item 0 of `two` from `server`: 1 of 3");
    let limit = Instant::now() + HUNG;
    while results_in(&pool).is_empty() {
        assert!(Instant::now() < limit, "the result is not in the ledger");
        thread::sleep(Duration::from_millis(20));
    }

    // Killed mid-run, and started again on its ledger: the members join again, each saying its
    // runner, live, each told the job's arrangement by the number it had, and the server's runner
    // goes on.
    kill(&mut first);
    drop(laptop);
    server.says("the control channel ended");
    let mut second = Program::spawn(Program::command(Some(&start)));
    second.says("takes up the ledger");
    let laptop_again = running(laptop_join, &placed.work[0], &["split"]);
    let mut laptop = say_on(on_laptop, &at, &laptop_again);
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let told = work_placed(&mut laptop);
    assert_eq!(told.work[0].arrangement, placed.work[0].arrangement);
    assert_eq!(told.work[0].pending, [1, 2]);
    server.says_times("joined the pool", 2);
    // Items 1 and 2, on the channel opened before: the runner that took item 0 takes them.
    for item in [1, 2] {
        send_split(&mut sending, ("split", "sum"), item, 4096);
    }
    second.says("`two` is done, its 3 results in");
    server.says("ran its parts of the job `two` through its 3 pending items");
    let started = server
        .said
        .iter()
        .filter(|l| l.contains("runs `sum` of the job `two`"))
        .count();
    assert_eq!(started, 1, "{:#?}", server.said);
    assert_eq!(results_in(&pool), every_result(&["sum"], 3));
}

// What a member runs, said as it joins, weighed against where the ledger places the jobs' parts.

/// The record of the last entry of `pool`'s ledger that says what `member` runs against it: the
/// change, the jobs whose runners it began again, and its place.
fn last_differs(pool: &Pool, member: &str) -> (Change, Vec<String>, u64) {
    let (ledger, text) = read_ledger(pool);
    let (place, entry) = ledger
        .entries
        .iter()
        .enumerate()
        .rfind(|(_, e)| matches!(&e.change, Change::Differs { member: m, .. } if m == member))
        .unwrap_or_else(|| panic!("nothing of `{member}` runs against the ledger: {text}"));
    let Event::Differs { began, .. } = &entry.record.event else {
        panic!("{:?}", entry.record);
    };
    (entry.change.clone(), began.clone(), place as u64)
}

/// How many entries of `pool`'s ledger say what a member runs against it.
fn differing(pool: &Pool) -> usize {
    read_ledger(pool)
        .0
        .entries
        .iter()
        .filter(|e| matches!(e.change, Change::Differs { .. }))
        .count()
}

/// What a member runs of `job`, under `arrangement` of `submission`, running `parts`.
fn runs(job: &str, (submission, arrangement): (u64, u64), parts: &[&str]) -> mag_by::Runs {
    mag_by::Runs {
        job: job.into(),
        submission,
        arrangement,
        parts: parts.iter().map(|p| p.to_string()).collect(),
    }
}

/// `join`, saying it runs `said`.
fn saying(join: &Control, said: Vec<mag_by::Runs>) -> Control {
    let Control::Join {
        member,
        offers,
        port,
        ..
    } = join.clone()
    else {
        panic!("not a join: {join:?}");
    };
    Control::Join {
        member,
        offers,
        port,
        runs: said,
    }
}

/// The next word on `control` that places `job`'s work on it under an arrangement other than
/// `not`, read against `before`.
fn placed_anew(
    control: &mut (impl Receiver + Sender),
    before: &mag_mar::placed::Placed,
    job: &str,
    not: u64,
) -> mag_mar::placed::Placed {
    let mut before = before.clone();
    loop {
        let word = control.word().unwrap();
        if matches!(word, Control::Placed { .. }) {
            before = placed_after(word, &before);
            if before
                .work
                .iter()
                .any(|w| w.graph.job.name == job && w.arrangement != not)
            {
                return before;
            }
        }
    }
}

#[test]
fn a_member_killed_and_started_again_within_its_grace_begins_its_jobs_runners_again() {
    let pool = Pool::new("member-again");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_at = steady_address();
    let server_start = pool.start_in("server", Some(&server_at), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // A stand-in laptop, which runs `split`: the test speaks for it.
    let on_laptop = pool.credentials("laptop");
    let laptop_join = join_with("laptop", Trust::Site, 4 << 30, None);
    let mut laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    let first = placed.work[0].arrangement;
    server.says("runs `sum` of the job `two` on 3 items");
    // Items 0 and 1, sent and counted, and their results in the ledger.
    let (mut sending, words) = dial_announced(on_laptop.clone(), &placed, "server", "two");
    send_split(&mut sending, ("split", "sum"), 0, 4096);
    assert_eq!(counts_to(&words, 1), [1]);
    send_split(&mut sending, ("split", "sum"), 1, 4096);
    assert_eq!(counts_to(&words, 2), [2]);
    let limit = Instant::now() + HUNG;
    while results_in(&pool).len() < 2 {
        assert!(Instant::now() < limit, "the results are not in the ledger");
        thread::sleep(Duration::from_millis(20));
    }

    // The server's program killed, and started again on the same start file and address within
    // its grace: its devices are held still, and its runner, with what it counted, is gone. The
    // new program states the rate of its own probe, which the pool does not hold: written as its
    // report, its devices held already, so that no move is weighed for a rate.
    kill(&mut server);
    let mut again = Program::start(Some(&server_start));
    again.says("timed a probe");
    again.says("joined the pool");
    coordinating.says(
        "`server` joined again with 2 devices, at trust owner: 2 held already, 0 joined, 0 left, \
         its report written",
    );
    coordinating.says(&format!(
        "`server` runs nothing of `two`, placed on it under the arrangement {first}: what it held \
         of it is gone, and the job's runners begin again"
    ));
    let (change, began, entry) = last_differs(&pool, "server");
    assert_eq!(
        change,
        Change::Differs {
            member: "server".into(),
            placed: vec![runs("two", (placed.work[0].submission, first), &["sum"])],
            said: vec![],
        }
    );
    assert_eq!(began, ["two"]);
    // Every runner of the job begins again under the entry's place, on the items without a
    // result: the laptop's, which the test stands in for, is told so, and the server's begins at
    // item 2.
    let told = placed_anew(&mut laptop, &placed, "two", first);
    assert_eq!(told.work[0].arrangement, entry);
    assert_eq!(told.work[0].pending, [2]);
    again.says("runs `sum` of the job `two` on 1 items");
    let (mut sending, _words) = dial_announced(on_laptop, &told, "server", "two");
    send_split(&mut sending, ("split", "sum"), 2, 4096);
    coordinating.says("`two` is done, its 3 results in");
    assert_eq!(results_in(&pool), every_result(&["sum"], 3));
}

#[test]
fn a_join_is_weighed_against_the_ledger_and_only_a_runner_gone_begins_the_jobs_runners_again() {
    let pool = Pool::new("weighed");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // Two stand-ins, the test speaking for each.
    let (on_server, on_laptop) = (pool.credentials("server"), pool.credentials("laptop"));
    let mut server = join_on(
        on_server,
        &at,
        &join_with("server", Trust::Owner, 16 << 30, Some(7070)),
    );
    let laptop_join = join_with("laptop", Trust::Site, 4 << 30, None);
    let mut laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "server"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let placed = placed_of(laptop.word().unwrap());
    let server_placed = placed_of(server.word().unwrap());
    let (submission, first) = (placed.work[0].submission, placed.work[0].arrangement);
    let live = runs("two", (submission, first), &["split"]);
    // 1. Its runner live, of the ledger's arrangement: nothing is written.
    drop(laptop);
    coordinating.says("`laptop` went without leaving");
    let mut laptop = say_on(
        on_laptop.clone(),
        &at,
        &saying(&laptop_join, vec![live.clone()]),
    );
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    assert_eq!(work_placed(&mut laptop).work[0].arrangement, first);
    assert_eq!(differing(&pool), 0);

    // 2. Its runner of an earlier arrangement: it missed a word. Written, no number changes, and
    // it is told the ledger's.
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 2);
    let earlier = runs("two", (submission, first - 1), &["split"]);
    let mut laptop = say_on(
        on_laptop.clone(),
        &at,
        &saying(&laptop_join, vec![earlier.clone()]),
    );
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    assert_eq!(work_placed(&mut laptop).work[0].arrangement, first);
    let (change, began, _) = last_differs(&pool, "laptop");
    assert_eq!(
        change,
        Change::Differs {
            member: "laptop".into(),
            placed: vec![live.clone()],
            said: vec![earlier],
        }
    );
    assert!(began.is_empty());
    coordinating.says(&format!(
        "`laptop` runs `two` under the arrangement {}",
        first - 1
    ));

    // 3. A job the ledger does not place on it, beside its runner live: written, and it is told
    // what is placed, which does not hold that job.
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 3);
    let gone = runs("gone", (1, 1), &["split"]);
    let mut laptop = say_on(
        on_laptop.clone(),
        &at,
        &saying(&laptop_join, vec![gone.clone(), live.clone()]),
    );
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let told = work_placed(&mut laptop);
    assert_eq!(
        told.jobs.iter().map(|a| a.job.as_str()).collect::<Vec<_>>(),
        ["two"]
    );
    assert_eq!(told.work[0].arrangement, first);
    let (change, began, _) = last_differs(&pool, "laptop");
    assert_eq!(
        change,
        Change::Differs {
            member: "laptop".into(),
            placed: vec![],
            said: vec![gone],
        }
    );
    assert!(began.is_empty());
    coordinating
        .says("`laptop` runs `gone` under the arrangement 1, which the ledger does not place");
    assert_eq!(differing(&pool), 2);

    // 4. No runner: what its program held of the job is gone. The job's runners begin again, on
    // every member, under the entry's place, no part moving.
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 4);
    let mut laptop = say_on(on_laptop.clone(), &at, &saying(&laptop_join, vec![]));
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let (change, began, entry) = last_differs(&pool, "laptop");
    assert_eq!(
        change,
        Change::Differs {
            member: "laptop".into(),
            placed: vec![live],
            said: vec![],
        }
    );
    assert_eq!(began, ["two"]);
    let told = work_placed(&mut laptop);
    assert_eq!(told.work[0].arrangement, entry);
    assert_eq!(told.jobs, placed.jobs);
    assert_eq!(told.work[0].pending, [0, 1, 2]);
    let told = placed_anew(&mut server, &server_placed, "two", first);
    assert_eq!(told.work[0].arrangement, entry);
    assert_eq!(differing(&pool), 3);

    // 5. Its runner live, of the ledger's arrangement as it joins, offering another device in
    // place of the one `split` is on: the join places the job anew, which begins its runners
    // anyway, and what it runs is weighed against the ledger as it joined: nothing is written.
    drop(laptop);
    coordinating.says_times("`laptop` went without leaving", 5);
    let elsewhere = Control::Join {
        member: member("laptop", Trust::Site, PATIENT),
        offers: vec![offer("laptop", 1, 4 << 30)],
        port: None,
        runs: vec![runs("two", (submission, entry), &["split"])],
    };
    let mut laptop = say_on(on_laptop, &at, &elsewhere);
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let told = work_placed(&mut laptop);
    assert!(told.work[0].arrangement > entry, "{told:?}");
    assert_eq!(
        told.jobs[0].places[0],
        Place::On(device("laptop", 1)),
        "{told:?}"
    );
    assert_eq!(differing(&pool), 3);
}

#[test]
fn a_coordinator_started_again_begins_the_runners_of_a_job_with_a_part_on_its_own_devices() {
    let pool = Pool::new("restart-own");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut first, at) = coordinator_from(Program::command(Some(&start)));
    // A stand-in laptop, which runs `split`; `sum` runs on the coordinator's own device.
    let on_laptop = pool.credentials("laptop");
    let laptop_join = join_with("laptop", Trust::Site, 4 << 30, None);
    let laptop = join_on(on_laptop.clone(), &at, &laptop_join);
    let items = numbered_items(&pool, 3);
    let graph = two_parts_on(&pool, "two", ["laptop", "workstation"]);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    first.says("runs `sum` of the job `two` on 3 items");
    let (submission, arranged) = {
        let mut laptop = laptop;
        let placed = work_placed(&mut laptop);
        drop(laptop);
        (placed.work[0].submission, placed.work[0].arrangement)
    };

    // Killed, and started again on its ledger: its own runners are all new, so the job's begin
    // again, written before any member joins.
    kill(&mut first);
    let mut second = Program::spawn(Program::command(Some(&start)));
    second.says("takes up the ledger");
    second.says("`workstation` runs nothing of `two`");
    let (change, began, entry) = last_differs(&pool, "workstation");
    assert_eq!(
        change,
        Change::Differs {
            member: "workstation".into(),
            placed: vec![runs("two", (submission, arranged), &["sum"])],
            said: vec![],
        }
    );
    assert_eq!(began, ["two"]);
    second.says("runs `sum` of the job `two` on 3 items");
    // The laptop joins again, its runner live under the arrangement before: written, and it is
    // told the new one, under which its runner is replaced.
    let live = runs("two", (submission, arranged), &["split"]);
    let mut laptop = say_on(on_laptop, &at, &saying(&laptop_join, vec![live.clone()]));
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    assert_eq!(work_placed(&mut laptop).work[0].arrangement, entry);
    let (change, began, _) = last_differs(&pool, "laptop");
    assert_eq!(
        change,
        Change::Differs {
            member: "laptop".into(),
            placed: vec![runs("two", (submission, entry), &["split"])],
            said: vec![live],
        }
    );
    assert!(began.is_empty());
}

// Copies that share a job's items: each copy's runner pulls batches of them from the coordinator.

/// A job of one part, `sum`, replicable and pinned to the server, which reads the input `numbers`
/// and makes the result: its copies, one on each of the server's devices, share the items.
fn copies_graph(pool: &Pool, job: &str) -> PathBuf {
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [{
            "name": "sum",
            "unit": { "name": "sum", "version": 1 },
            "mark": "replicable",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "exact",
            "pin": { "member": "server" }
        }],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let path = pool.dir.join(format!("{job}.json"));
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// A stand-in server, joined with its devices and holding a copy on each, of a job of
/// [`copies_graph`].
struct WithCopies {
    coordinating: Program,
    /// The server's control channel.
    control: Speaks,
    on_server: Credentials,
    /// Where the coordinator answers.
    at: String,
    /// The job's work, as the server was told it.
    work: mag_by::Work,
    /// Its files, removed when it is dropped: kept by a test until it ends.
    _pool: Pool,
}

/// [`WithCopies`], of the job `job` over `n` items, the server offering two devices.
fn with_copies(name: &str, job: &str, n: usize) -> WithCopies {
    with_copies_on(name, job, n, 2)
}

/// The server's join, offering `devices` devices.
fn join_server(devices: u32) -> Control {
    Control::Join {
        member: member("server", Trust::Owner, PATIENT),
        offers: (0..devices)
            .map(|i| offer("server", i, (16 + 8 * u64::from(i)) << 30))
            .collect(),
        port: None,
        runs: vec![],
    }
}

/// [`WithCopies`], the server offering `devices` devices.
fn with_copies_on(name: &str, job: &str, n: usize, devices: u32) -> WithCopies {
    with_copies_held(name, job, n, devices, false).0
}

/// The same, and the hold on the coordinator's ledger writer, if `held`: while it is on, nothing
/// the coordinator hands its writer is written.
fn with_copies_held(
    name: &str,
    job: &str,
    n: usize,
    devices: u32,
    held: bool,
) -> (WithCopies, Hold, PathBuf) {
    let pool = Pool::new(name);
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, description());
    with_state(&pool, &start);
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    if held {
        command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    }
    let (coordinating, at) = coordinator_from(command);
    let on_server = pool.credentials("server");
    let mut control = join_on(on_server.clone(), &at, &join_server(devices));
    let items = numbered_items(&pool, n);
    let graph = copies_graph(&pool, job);
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let mut placed = placed_of(control.word().unwrap());
    assert_eq!(
        placed.jobs[0].places,
        [Place::Copies(
            (0..devices).map(|i| device("server", i)).collect()
        )]
    );
    let work = placed.work.remove(0);
    assert_eq!(work.pending, (0..n as u64).collect::<Vec<_>>());
    (
        WithCopies {
            coordinating,
            control,
            on_server,
            at,
            work,
            _pool: pool,
        },
        hold,
        start,
    )
}

/// The pull of the copy on `device` of `sum` of `work`'s job, holding nothing.
fn pull(work: &mag_by::Work, device: DeviceId) -> Control {
    pull_holding(work, device, &[])
}

/// The same, holding `holds`.
fn pull_holding(work: &mag_by::Work, device: DeviceId, holds: &[u64]) -> Control {
    let Control::Pull {
        job,
        submission,
        arrangement,
        part,
        device,
        ..
    } = pull_under(work, (work.submission, work.arrangement), device)
    else {
        unreachable!()
    };
    let runs = holds.iter().map(|&i| [i, i + 1]).collect();
    Control::Pull {
        job,
        submission,
        arrangement,
        part,
        device,
        holds: runs,
        copy: 0,
    }
}

/// The same, under the submission and the arrangement `under`.
fn pull_under(
    work: &mag_by::Work,
    (submission, arrangement): (u64, u64),
    device: DeviceId,
) -> Control {
    Control::Pull {
        job: work.graph.job.name.clone(),
        submission,
        arrangement,
        part: "sum".into(),
        device,
        holds: Vec::new(),
        copy: 0,
    }
}

/// The next `Given` the coordinator says on `channel`, past any other word: its device and items.
fn next_given(channel: &mut (impl Receiver + Sender)) -> (DeviceId, Vec<[u64; 2]>) {
    loop {
        if let Control::Given { device, items, .. } = channel.word().unwrap() {
            return (device, items);
        }
    }
}

#[test]
fn copies_are_given_each_free_item_once_in_order_and_a_void_pull_is_dropped() {
    let WithCopies {
        mut coordinating,
        mut control,
        work,
        _pool,
        ..
    } = with_copies("copies-free", "shared", 6);
    // Void: under another arrangement or submission, for a device that holds no copy, or for
    // another member's device. Dropped, and answered with nothing.
    let (s, a) = (work.submission, work.arrangement);
    let void = [
        pull_under(&work, (s, a + 1), device("server", 0)),
        pull_under(&work, (s + 1, a), device("server", 0)),
        pull(&work, device("server", 2)),
        pull(&work, device("laptop", 0)),
    ];
    for word in &void {
        control.send_word(word).unwrap();
    }
    for why in [
        format!(
            "on server/0 under the arrangement {}: not the job's arrangement now",
            a + 1
        ),
        format!("on server/0 under the arrangement {a}: not the job's submission now"),
        format!(
            "on server/2 under the arrangement {a}: no copy of a part sharing the job's items is \
             placed there"
        ),
        format!(
            "on laptop/0 under the arrangement {a}: said by `server`, which does not hold the \
             device"
        ),
    ] {
        coordinating.says(&format!("drops the pull of `sum` of `shared` {why}"));
    }
    // Each copy's pull, in turn, is given the first free item: no step said yet, one at a time,
    // and no item twice. The first `Given` answers the first pull that was not void.
    // Each copy holds what it was given, none of it run yet.
    for item in 0..6u64 {
        let on = device("server", (item % 2) as u32);
        let holds: Vec<u64> = (0..item).filter(|i| i % 2 == item % 2).collect();
        control
            .send_word(&pull_holding(&work, on.clone(), &holds))
            .unwrap();
        assert_eq!(next_given(&mut control), (on, vec![[item, item + 1]]));
    }
}

#[test]
fn a_pull_with_nothing_to_give_is_held_and_answered_once_its_copy_is_idle() {
    let WithCopies {
        mut coordinating,
        mut control,
        on_server,
        at,
        work,
        _pool,
        ..
    } = with_copies("copies-held", "held", 2);
    let (first, second) = (device("server", 0), device("server", 1));
    control.send_word(&pull(&work, first.clone())).unwrap();
    assert_eq!(next_given(&mut control), (first.clone(), vec![[0, 1]]));
    control.send_word(&pull(&work, second.clone())).unwrap();
    assert_eq!(next_given(&mut control), (second.clone(), vec![[1, 2]]));
    // None free, and each copy holds an item without a result: each pull is held, not answered
    // empty.
    control
        .send_word(&pull_holding(&work, first.clone(), &[0]))
        .unwrap();
    coordinating.says("holds the pull of `sum` of `held` on server/0: nothing to give it yet");
    control
        .send_word(&pull_holding(&work, second.clone(), &[1]))
        .unwrap();
    coordinating.says("holds the pull of `sum` of `held` on server/1: nothing to give it yet");
    // Item 0's result in, the first copy is idle: its held pull is given item 1, which the second
    // holds still.
    let result = |step: u64| mag_by::Tensor {
        from: "sum".into(),
        to: None,
        step,
        arrangement: work.arrangement,
        dtype: Dtype::F32,
        shape: vec![],
        bytes: 4,
    };
    let mut results = open_on(on_server, &at, "held");
    results
        .send_tensor(&result(0), &1024f32.to_le_bytes())
        .unwrap();
    assert_eq!(next_given(&mut control), (first, vec![[1, 2]]));
    // Item 1's result, from either: the job is done, and the second's pull, held, is dropped
    // with it, never answered.
    results
        .send_tensor(&result(1), &2048f32.to_le_bytes())
        .unwrap();
    coordinating.says("`held` is done, its 2 results in");
    loop {
        match control.word().unwrap() {
            Control::Placed { jobs, .. } if jobs.is_empty() => break,
            Control::Given { device, items, .. } => panic!("{device} given {items:?}"),
            _ => {}
        }
    }
}

#[test]
fn a_copy_alone_that_lost_its_batch_with_its_channel_is_given_it_again_by_what_it_holds() {
    let WithCopies {
        mut coordinating,
        mut control,
        on_server,
        at,
        work,
        _pool,
    } = with_copies_on("copies-lost", "lost", 4, 1);
    let copy = device("server", 0);
    control.send_word(&pull(&work, copy.clone())).unwrap();
    assert_eq!(next_given(&mut control), (copy.clone(), vec![[0, 1]]));
    control
        .send_word(&pull_holding(&work, copy.clone(), &[0]))
        .unwrap();
    assert_eq!(next_given(&mut control), (copy.clone(), vec![[1, 2]]));
    // Its control channel ends before it runs either, as if neither word reached it; it joins
    // again within its grace, its copy's runner live, holding nothing, and pulls.
    drop(control);
    coordinating.says("`server` went without leaving");
    let mut control = say_on(
        on_server.clone(),
        &at,
        &running(join_server(1), &work, &["sum"]),
    );
    assert!(matches!(control.word().unwrap(), Control::Joined { .. }));
    coordinating.says("`server` joined again with 1 devices, at trust owner: 1 held already");
    // Told its work again, under the same arrangement.
    let again = placed_of(control.word().unwrap());
    assert_eq!(again.work[0].arrangement, work.arrangement);
    // Given the same items again, in order: what it said it holds is what the queue holds.
    for item in 0..4u64 {
        let holds: Vec<u64> = (0..item).collect();
        control
            .send_word(&pull_holding(&work, copy.clone(), &holds))
            .unwrap();
        assert_eq!(
            next_given(&mut control),
            (copy.clone(), vec![[item, item + 1]])
        );
    }
    let result = |step: u64| mag_by::Tensor {
        from: "sum".into(),
        to: None,
        step,
        arrangement: work.arrangement,
        dtype: Dtype::F32,
        shape: vec![],
        bytes: 4,
    };
    let mut results = open_on(on_server, &at, "lost");
    for item in 0..4 {
        results
            .send_tensor(&result(item), &(item as f32).to_le_bytes())
            .unwrap();
    }
    coordinating.says("`lost` is done, its 4 results in");
}

#[test]
fn a_result_is_counted_to_its_sender_only_once_its_ledger_line_is_synced() {
    let WithCopies {
        coordinating: _coordinating,
        mut control,
        on_server,
        at,
        work,
        _pool,
    } = with_copies_on("written", "written", 3, 1);
    let copy = device("server", 0);
    control.send_word(&pull(&work, copy.clone())).unwrap();
    assert_eq!(next_given(&mut control), (copy, vec![[0, 1]]));
    let mut results = open_on(on_server, &at, "written");
    // Each count says a result is in the ledger: one counted before then is lost with the
    // coordinator, its sender having dropped it and its runner passed its item.
    for item in 0..3u64 {
        let tensor = mag_by::Tensor {
            from: "sum".into(),
            to: None,
            step: item,
            arrangement: work.arrangement,
            dtype: Dtype::F32,
            shape: vec![],
            bytes: 4,
        };
        results
            .send_tensor(&tensor, &(item as f32).to_le_bytes())
            .unwrap();
        assert_eq!(
            results.recv_word::<Taken>().unwrap(),
            Taken { tensors: item + 1 }
        );
        let written: Vec<u64> = read_ledger(&_pool)
            .0
            .entries
            .iter()
            .filter_map(|e| match &e.change {
                Change::Result { item, .. } => Some(*item),
                _ => None,
            })
            .collect();
        assert_eq!(written, (0..=item).collect::<Vec<_>>());
    }
}

// A sync held: what rests on a line waits for it, and what does not, does not.

/// A file at the place the coordinator's `HOLD_SYNC` names: while it is there, the coordinator's
/// ledger writer holds what it was handed, written and synced once it is gone.
struct Hold(PathBuf);

impl Hold {
    fn on(&self) {
        std::fs::write(&self.0, b"").unwrap();
    }

    fn off(&self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

/// How long a test waits to see that a word held is not said: long beside the coordinator's
/// answers when nothing is held, a few milliseconds here.
const HELD: Duration = Duration::from_millis(600);

/// The words read on `channel`'s receiving half, on a thread of their own, so that a test can
/// wait for one with a limit; and its sending half.
fn words_of<C: Channel, W>(channel: C) -> (C::SendHalf, mpsc::Receiver<W>)
where
    W: serde::de::DeserializeOwned + Send + 'static,
{
    let (sending, mut receiving) = channel.split();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        // Past each `Alive`, which no test waits for.
        while let Ok(incoming) = receiving.frame() {
            let word = if incoming.header.is_empty() {
                let mut body = vec![0; incoming.body as usize];
                if receiving.read_body(&mut body).is_err() {
                    return;
                }
                serde_json::from_slice::<W>(&body)
            } else {
                serde_json::from_slice::<W>(&incoming.header)
            };
            let Ok(word) = word else { return };
            if tx.send(word).is_err() {
                return;
            }
        }
    });
    (sending, rx)
}

/// The next `Given` in `words` within `within`, past any other word: its device and items.
fn given_within(
    words: &mpsc::Receiver<Control>,
    within: Duration,
) -> Option<(DeviceId, Vec<[u64; 2]>)> {
    let by = Instant::now() + within;
    loop {
        match words.recv_timeout(by.saturating_duration_since(Instant::now())) {
            Ok(Control::Given { device, items, .. }) => return Some((device, items)),
            Ok(_) => {}
            Err(_) => return None,
        }
    }
}

/// The next `Recorded` in `words` within `within`, past any other word.
fn recorded_within(words: &mpsc::Receiver<Control>, within: Duration) -> Option<u64> {
    let by = Instant::now() + within;
    loop {
        match words.recv_timeout(by.saturating_duration_since(Instant::now())) {
            Ok(Control::Recorded { steps }) => return Some(steps),
            Ok(_) => {}
            Err(_) => return None,
        }
    }
}

/// The result of `sum` for `item` under `arrangement`.
fn sum_of(item: u64, arrangement: u64) -> mag_by::Tensor {
    mag_by::Tensor {
        from: "sum".into(),
        to: None,
        step: item,
        arrangement,
        dtype: Dtype::F32,
        shape: vec![],
        bytes: 4,
    }
}

#[test]
fn while_a_sync_is_held_a_pull_is_answered_and_a_result_and_a_step_wait_for_it() {
    let (
        WithCopies {
            mut coordinating,
            control,
            on_server,
            at,
            work,
            _pool,
        },
        hold,
        _,
    ) = with_copies_held("held-noted", "noted", 4, 1, true);
    let copy = device("server", 0);
    let (mut to, words) = words_of::<_, Control>(control);
    to.send_word(&pull(&work, copy.clone())).unwrap();
    assert_eq!(
        given_within(&words, HUNG),
        Some((copy.clone(), vec![[0, 1]]))
    );
    hold.on();
    // Item 0's result and its step, noted: neither counted nor told recorded while their lines
    // are held.
    let (mut results, taken) = words_of::<_, Taken>(open_on(on_server, &at, "noted"));
    results
        .send_tensor(&sum_of(0, work.arrangement), &0f32.to_le_bytes())
        .unwrap();
    to.send_word(&Control::Stepped {
        job: "noted".into(),
        part: "sum".into(),
        item: 0,
        device: copy.clone(),
        arrangement: work.arrangement,
        seconds: 0.01,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
    })
    .unwrap();
    coordinating.says("takes the result of `sum` for item 0 of `noted` from `server`: 1 of 4");
    // A pull is answered while they are held: the items it gives rest on the arrangement, synced
    // long since, and on no result or step.
    to.send_word(&pull(&work, copy.clone())).unwrap();
    assert_eq!(
        given_within(&words, HUNG),
        Some((copy.clone(), vec![[1, 3]]))
    );
    assert_eq!(recorded_within(&words, HELD), None);
    assert!(taken.recv_timeout(HELD).is_err());
    // Released: written, then counted and told.
    hold.off();
    assert_eq!(taken.recv_timeout(HUNG).unwrap(), Taken { tensors: 1 });
    assert_eq!(recorded_within(&words, HUNG), Some(1));
    let results = |ledger: &Ledger| {
        ledger
            .entries
            .iter()
            .filter(|e| matches!(e.change, Change::Result { .. }))
            .count()
    };
    assert_eq!(results(&read_ledger(&_pool).0), 1);
}

#[test]
fn while_a_sync_is_held_a_pull_waits_for_a_decision_taken_before_it() {
    let (
        WithCopies {
            mut coordinating,
            control,
            at,
            work,
            _pool,
            ..
        },
        hold,
        start,
    ) = with_copies_held("held-taken", "taken", 4, 1, true);
    let copy = device("server", 0);
    let (mut to, words) = words_of::<_, Control>(control);
    to.send_word(&pull(&work, copy.clone())).unwrap();
    assert_eq!(
        given_within(&words, HUNG),
        Some((copy.clone(), vec![[0, 1]]))
    );
    hold.on();
    // The laptop's join, taken and not yet synced (the pool's status, which waits on no line,
    // names it): a decision, which a pull taken after it waits for, whatever it gives; and the
    // coordinator says it joined only once its line is synced.
    let laptop = say_on(
        _pool.credentials("laptop"),
        &at,
        &join_with("laptop", Trust::Site, 4 << 30, None),
    );
    let by = Instant::now() + HUNG;
    while !status_at(&start).members.iter().any(|m| m.name == "laptop") {
        assert!(Instant::now() < by, "the join not taken");
        thread::sleep(Duration::from_millis(20));
    }
    to.send_word(&pull_holding(&work, copy.clone(), &[0]))
        .unwrap();
    assert_eq!(given_within(&words, HELD), None);
    assert!(!coordinating.says_within("`laptop` joined", Duration::from_millis(200)));
    hold.off();
    assert_eq!(given_within(&words, HUNG), Some((copy, vec![[1, 2]])));
    coordinating.says("`laptop` joined");
    drop(laptop);
}

#[test]
fn while_a_sync_is_held_the_door_s_status_answers_and_a_submission_and_its_placement_wait() {
    let pool = Pool::new("held-door");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, description());
    with_state(&pool, &start);
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    let (_coordinating, at) = coordinator_from(command);
    let control = join_on(pool.credentials("server"), &at, &join_server(1));
    let (_to, words) = words_of::<_, Control>(control);
    let items = numbered_items(&pool, 2);
    let graph = copies_graph(&pool, "first");
    let entries = read_ledger(&pool).0.entries.len();
    hold.on();
    // A submission and its end, each answered once its line is synced: neither is, while held.
    let asked = |args: Vec<String>| {
        let start = start.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let _ = tx.send(door(&start, &args));
        });
        rx
    };
    let mut submit = vec!["submit".to_string(), path(&graph).to_string()];
    for item in &items {
        submit.extend(["--item".to_string(), "numbers".into(), path(item).into()]);
    }
    // The pool's status rests on no line: it is answered while they are held, each submission in
    // it once taken.
    let taken = |jobs: usize| {
        let by = Instant::now() + HUNG;
        while status_at(&start).jobs.len() < jobs {
            assert!(Instant::now() < by, "not taken");
            thread::sleep(Duration::from_millis(20));
        }
    };
    let taken_end = || {
        let by = Instant::now() + HUNG;
        while !status_at(&start).jobs.is_empty() {
            assert!(Instant::now() < by, "its end not taken");
            thread::sleep(Duration::from_millis(20));
        }
    };
    let first = asked(submit);
    taken(1);
    let second = asked(vec!["end".into(), "first".into()]);
    taken_end();
    assert!(first.recv_timeout(HELD).is_err());
    assert!(second.try_recv().is_err());
    // Nothing placed on the server is told it before its line is on the disk.
    assert!(words.recv_timeout(HELD).is_err());
    assert_eq!(read_ledger(&pool).0.entries.len(), entries);
    hold.off();
    for answer in [first, second] {
        let asked = answer.recv_timeout(HUNG).unwrap();
        assert_eq!(asked.code, Some(0), "{}", asked.said);
    }
    // Two words, the second made against the first as it was held, not against what the server
    // had heard then: the job placed, then nothing.
    let one = placed_of(words.recv_timeout(HUNG).unwrap());
    assert_eq!(
        one.work
            .iter()
            .map(|w| w.graph.job.name.as_str())
            .collect::<Vec<_>>(),
        ["first"]
    );
    let two = placed_after(words.recv_timeout(HUNG).unwrap(), &one);
    assert!(two.jobs.is_empty(), "{two:?}");
}

#[test]
fn while_a_sync_is_held_a_member_s_time_to_give_a_device_back_does_not_run() {
    let pool = Pool::new("held-give-back");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    let (mut coordinating, at) = coordinator_from(command);
    let server = join_as(
        &pool,
        "server",
        &at,
        &Control::Join {
            member: member("server", Trust::Owner, GIVE_BACK),
            offers: vec![offer("server", 0, 16 << 30)],
            port: None,
            runs: vec![],
        },
    );
    ledger_of(&pool, 1);
    let (mut to, words) = words_of::<_, Control>(server);
    hold.on();
    // Within 2 s; the device's leave, once taken, held longer than that: the server is not told
    // meanwhile, and its seconds do not run.
    let asking = {
        let start = start.clone();
        thread::spawn(move || (take_back(&start, "{}", "2"), Instant::now()))
    };
    taken_back(&start, &device("server", 0));
    assert!(words.recv_timeout(Duration::from_secs(3)).is_err());
    let released = Instant::now();
    hold.off();
    assert_eq!(
        words.recv_timeout(HUNG).unwrap(),
        Control::GiveBack {
            device: device("server", 0),
            deadline_seconds: 2.0
        }
    );
    to.send_word(&Control::GaveBack {
        device: device("server", 0),
    })
    .unwrap();
    let ((taken, _, given_back, said, _), answered) = asking.join().unwrap();
    assert_eq!(taken, device("server", 0));
    // It gave the device back within its 2 s, all of them left to it when it was told; or, where
    // the machine held it or the coordinator still for longer than that, the door was answered
    // for it once they had passed since, not before, and what it says is noted as late.
    if !given_back {
        let took = answered - released;
        assert!(took >= limit(), "answered for after {took:?}: {said}");
        coordinating.says("says it gave server/0 back, which no take-back waits for");
    }
}

/// Waits until the pool's status, which waits on no line, no longer offers `device`: its
/// take-back is taken.
fn taken_back(start: &Path, device: &DeviceId) {
    let by = Instant::now() + HUNG;
    while offered(&status_at(start)).contains(device) {
        assert!(Instant::now() < by, "{device} not taken back");
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_member_gone_before_it_is_told_to_give_a_device_back_is_answered_for_at_the_deadline() {
    let pool = Pool::new("held-give-back-gone");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    let (mut coordinating, at) = coordinator_from(command);
    let server = join_as(
        &pool,
        "server",
        &at,
        &Control::Join {
            member: member("server", Trust::Owner, GIVE_BACK),
            offers: vec![offer("server", 0, 16 << 30)],
            port: None,
            runs: vec![],
        },
    );
    ledger_of(&pool, 1);
    hold.on();
    let (tx, asked) = mpsc::channel();
    {
        let start = start.clone();
        thread::spawn(move || {
            let answer = take_back(&start, "{}", "2");
            let _ = tx.send((answer, Instant::now()));
        })
    };
    taken_back(&start, &device("server", 0));
    // Gone while the word that would tell it waits for the leave's sync: the word goes with its
    // channel, and the door is answered at the deadline, from then.
    let gone = Instant::now();
    drop(server);
    coordinating.says("`server` went without leaving");
    hold.off();
    let ((taken, _, given_back, said, _), answered) =
        asked.recv_timeout(HUNG).expect("not answered");
    let took = answered - gone;
    assert_eq!(taken, device("server", 0));
    assert!(!given_back, "{said}");
    assert!(took >= Duration::from_millis(1900), "{took:?}");
}

#[test]
fn a_submission_taken_while_a_sync_is_held_is_answered_though_the_notice_comes_before_its_sync() {
    let pool = Pool::new("held-notice");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    let (mut coordinating, _) = coordinator_from(command);
    let graph = graph_file(&pool, "tally", false);
    hold.on();
    let asking = {
        let start = start.clone();
        thread::spawn(move || door(&start, &["submit", path(&graph)]))
    };
    let by = Instant::now() + HUNG;
    while status_at(&start).jobs.is_empty() {
        assert!(Instant::now() < by, "not taken");
        thread::sleep(Duration::from_millis(20));
    }
    // The notice, before the submission's line is synced: the coordinator syncs it with its own
    // leave, and answers the door before it returns.
    coordinating.notice();
    thread::sleep(Duration::from_millis(300));
    hold.off();
    let asked = asking.join().unwrap();
    assert_eq!(asked.code, Some(0), "{}", asked.said);
    let (status, _) = coordinating.exits(HUNG);
    assert_eq!(status.code(), Some(0), "{:#?}", coordinating.said);
    // The answer was written before the coordinator returned, not left behind at its limit.
    assert!(
        !coordinating.said("not written within"),
        "{:#?}",
        coordinating.said
    );
    assert!(
        read_ledger(&pool)
            .0
            .entries
            .iter()
            .any(|e| matches!(e.change, Change::Submit { .. }))
    );
}

// A move on trial whose steps end it by going back.

/// `member`'s device 0, of `memory_bytes`, with `sum` at `seconds` a step: stated, or estimated
/// with the estimate's band, 100%, if `estimated`.
fn offer_of_sum(member: &str, memory_bytes: u64, seconds: f64, estimated: bool) -> Offer {
    Offer {
        costs: vec![mag_by::Cost {
            unit: mag_by::Unit {
                name: "sum".into(),
                version: 1,
            },
            seconds_per_step: seconds,
            band: if estimated { 1.0 } else { 0.05 },
            estimate: estimated,
        }],
        ..offer(member, 0, memory_bytes)
    }
}

/// A job of one part, `sum`, pinned to no member, the data kept at `site`.
fn movable_graph(pool: &Pool, job: &str) -> PathBuf {
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [{
            "name": "sum",
            "unit": { "name": "sum", "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "exact"
        }],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let path = pool.dir.join(format!("{job}.json"));
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn members_are_told_at_once_when_a_step_ends_a_trial_by_going_back_with_no_door_request() {
    // The server states `sum` at 1 s a step, the workstation at 10 s; the laptop estimates it at
    // 0.5 s, band 100%. With 200 items left at the server's 1 s, the laptop's join saves 100 s
    // within a band of 200 s: the bands overlap, and the move is tried for 5% of the 200 s left,
    // 10 s, against two stops of half a step in flight each, nothing to fetch.
    let mut described = description();
    described.offers[0] = offer_of_sum("workstation", 8 << 30, 10.0, false);
    let pool = Pool::new("tried-back");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, described);
    with_state(&pool, &start);
    let (_coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let mut server = join_on(
        pool.credentials("server"),
        &at,
        &Control::Join {
            member: member("server", Trust::Owner, PATIENT),
            offers: vec![offer_of_sum("server", 16 << 30, 1.0, false)],
            port: None,
            runs: vec![],
        },
    );
    let items = numbered_items(&pool, 200);
    let graph = movable_graph(&pool, "tried");
    let taken = submit_with(&start, &graph, &items);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let submitted = work_placed(&mut server).work[0].arrangement;

    // The laptop joins: `sum` is moved onto it, on trial.
    let mut laptop = say_on(
        pool.credentials("laptop"),
        &at,
        &Control::Join {
            member: member("laptop", Trust::Site, PATIENT),
            offers: vec![offer_of_sum("laptop", 4 << 30, 0.5, true)],
            port: None,
            runs: vec![],
        },
    );
    assert!(matches!(laptop.word().unwrap(), Control::Joined { .. }));
    let on_trial = work_placed(&mut laptop);
    let joined = last_entry(&pool, |c| matches!(c, Change::Join { .. }));
    assert_eq!(on_trial.work[0].arrangement, joined);
    let (ledger, text) = read_ledger(&pool);
    let record = &ledger.entries[joined as usize].record;
    let chosen = &record.candidates[record.chosen.expect("a candidate chosen")];
    let trial = chosen.moved.iter().find(|m| m.job == "tried");
    assert!(
        trial.is_some_and(|m| m.trial_seconds.is_some()),
        "not on trial: {text}"
    );

    // Sixteen steps of 5 s each on the laptop, said with nothing asked at the door after them:
    // the runner's settled window of eight and eight past it, the last ending the trial, the job
    // measured at 0.2 a second against 1 before, and it goes back to the server. Both are told so
    // at once, under the last step's entry.
    for item in 0..16 {
        laptop
            .send_word(&Control::Stepped {
                job: "tried".into(),
                part: "sum".into(),
                item,
                device: mag_by::DeviceId {
                    member: "laptop".into(),
                    index: 0,
                },
                arrangement: on_trial.work[0].arrangement,
                seconds: 5.0,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
            })
            .unwrap();
    }
    let gone = loop {
        match laptop.word() {
            Ok(word @ Control::Placed { .. }) => break placed_after(word, &on_trial),
            Ok(_) => {}
            Err(e) => panic!(
                "the laptop was not told the job went back ({e}): {}",
                read_ledger(&pool).1
            ),
        }
    };
    assert!(gone.work.is_empty(), "{:?}", gone.work);
    let back = work_placed(&mut server).work[0].arrangement;
    let (ledger, text) = read_ledger(&pool);
    let stepped = last_entry(&pool, |c| matches!(c, Change::Step { .. }));
    assert_eq!(back, stepped, "{text}");
    assert!(back > joined && joined > submitted);
    let trials = &ledger.entries[stepped as usize].record.trials;
    assert_eq!(trials.len(), 1, "{text}");
    assert!(trials[0].went_back, "{:?}", trials[0]);
    assert_eq!(
        ledger
            .entries
            .iter()
            .filter(|e| matches!(e.change, Change::Step { .. }))
            .count(),
        16
    );
}

/// An item of the input `numbers` whose 1024 `f32`s are each `value`, at `name` in the pool's
/// directory: its sum is 1024 `value`.
fn valued_item(pool: &Pool, name: &str, value: f32) -> PathBuf {
    let path = pool.dir.join(name);
    let bytes: Vec<u8> = std::iter::repeat_n(value, 1024)
        .flat_map(f32::to_le_bytes)
        .collect();
    write_item(&path, &bytes);
    path
}

/// `door ask JOB --key KEY --item numbers ITEM`: the number the item was given, and whether it
/// was asked before.
fn ask_one(start: &Path, job: &str, key: &str, item: &Path) -> (u64, bool) {
    let asked = door(
        start,
        &["ask", job, "--key", key, "--item", "numbers", path(item)],
    );
    match asked.answer {
        Some(DoorAnswer::Asked {
            first,
            count: 1,
            again,
            ..
        }) if asked.code == Some(0) => (first, again),
        other => panic!("{other:?}: {}", asked.said),
    }
}

/// The sum the job's `sum` gave item `item`, read from the file `door answer` wrote it to in
/// `directory`: asked again while its results are not all in.
fn answered_sum(start: &Path, job: &str, item: u64, directory: &Path) -> f32 {
    let limit = Instant::now() + HUNG;
    let number = item.to_string();
    loop {
        let asked = door(start, &["answer", job, &number, path(directory)]);
        match asked.answer {
            Some(DoorAnswer::Answered { files, .. }) => {
                assert_eq!(files.len(), 1, "{files:?}");
                assert_eq!((files[0].part.as_str(), files[0].item), ("sum", item));
                let bytes = std::fs::read(&files[0].path).unwrap();
                let read = safetensors::SafeTensors::deserialize(&bytes).unwrap();
                let data = read.tensor("sum").unwrap().data().to_vec();
                return f32::from_le_bytes(data.try_into().unwrap());
            }
            Some(DoorAnswer::Refused {
                refusal: DoorRefusal::NotAnswered { .. },
            }) if Instant::now() < limit => thread::sleep(Duration::from_millis(20)),
            other => panic!("item {item}: {other:?}: {}", asked.said),
        }
    }
}

#[test]
fn a_service_divided_over_two_members_answers_each_item_two_clients_ask_and_none_twice() {
    let pool = Pool::new("service");
    let start = pool.start("workstation", Some(&steady_address()), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");

    // A service handed no items: placed, its parts on the laptop and the server, running none.
    let graph = two_parts_on(&pool, "serve", ["laptop", "server"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `serve` on 0 items");
    server.says("runs `sum` of the job `serve` on 0 items");
    // Asked of what is not a service, or of no job: refused. The one waits, pinned to a member
    // the pool does not hold, so that it is not done before it is ended.
    let one = valued_item(&pool, "one", 1.0);
    let plain = two_parts_on(&pool, "plain", ["nobody", "nobody"]);
    let plain_items = numbered_items(&pool, 1);
    let code = submit_with(&start, &plain, &plain_items).code;
    assert_eq!(code, Some(3));
    assert_eq!(
        refused_at(
            &start,
            &[
                "ask",
                "plain",
                "--key",
                "k",
                "--item",
                "numbers",
                path(&one)
            ]
        ),
        DoorRefusal::NotService {
            job: "plain".into()
        }
    );
    assert_eq!(
        refused_at(
            &start,
            &["ask", "none", "--key", "k", "--item", "numbers", path(&one)]
        ),
        DoorRefusal::NoJob { job: "none".into() }
    );
    assert_eq!(door(&start, &["end", "plain"]).code, Some(0));

    // Two clients at once, 25 asks each of one item, each answered before its next ask: every
    // item numbered once, its sum the one asked.
    let answers = pool.dir.join("answers");
    let numbered: Vec<(String, u64, f32)> = thread::scope(|scope| {
        let client = |name: &'static str, base: f32| {
            let (pool, start, answers) = (&pool, &start, &answers);
            scope.spawn(move || {
                (0..25)
                    .map(|k| {
                        let key = format!("{name}-{k}");
                        let value = base + k as f32;
                        let item = valued_item(pool, &key, value);
                        let (first, again) = ask_one(start, "serve", &key, &item);
                        assert!(!again, "{key}");
                        let sum = answered_sum(start, "serve", first, &answers.join(&key));
                        assert_eq!(sum, 1024.0 * value, "{key}, item {first}");
                        (key, first, value)
                    })
                    .collect::<Vec<_>>()
            })
        };
        let (a, b) = (client("a", 1.0), client("b", 101.0));
        [a.join().unwrap(), b.join().unwrap()].concat()
    });
    let mut items: Vec<u64> = numbered.iter().map(|(_, first, _)| *first).collect();
    items.sort_unstable();
    assert_eq!(items, (0..50).collect::<Vec<u64>>());

    // Each item stepped once by each part. A step is said apart from the result it made: the last
    // can reach the ledger after their items' answers, so they are waited for, and nothing more is
    // on its way to the ledger after them.
    let steps = || {
        let mut steps: Vec<(String, u64)> = (read_ledger(&pool).0.entries.iter())
            .filter_map(|e| match &e.change {
                Change::Step {
                    job, part, item, ..
                } if job == "serve" => Some((part.clone(), *item)),
                _ => None,
            })
            .collect();
        steps.sort();
        steps
    };
    let once = every_result(&["split", "sum"], 50);
    let limit = Instant::now() + HUNG;
    while steps().len() < once.len() && Instant::now() < limit {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(steps(), once);

    // An ask said again, its answer lost: the same number, nothing written; under a key held,
    // other items, or the same items of the other class, are refused.
    let lines = read_ledger(&pool).1.lines().count();
    let (key, first, value) = &numbered[3];
    let same = valued_item(&pool, "same", *value);
    assert_eq!(ask_one(&start, "serve", key, &same), (*first, true));
    assert_eq!(read_ledger(&pool).1.lines().count(), lines);
    assert_eq!(
        refused_at(
            &start,
            &[
                "ask",
                "serve",
                "--key",
                key,
                "--item",
                "numbers",
                path(&one)
            ]
        ),
        DoorRefusal::KeyReused {
            job: "serve".into(),
            key: key.clone(),
        }
    );
    assert_eq!(
        refused_at(
            &start,
            &[
                "ask",
                "serve",
                "--key",
                key,
                "--interactive",
                "--item",
                "numbers",
                path(&same)
            ]
        ),
        DoorRefusal::KeyReused {
            job: "serve".into(),
            key: key.clone(),
        }
    );
    assert_eq!(read_ledger(&pool).1.lines().count(), lines);
    // An item it does not have, and the ledger: each item stepped once by each part still, and
    // the service not done.
    assert!(matches!(
        refused_at(&start, &["answer", "serve", "50", path(&answers)]),
        DoorRefusal::NoItem { items: 50, .. }
    ));
    let ledger = read_ledger(&pool).0;
    assert_eq!(steps(), once);
    assert!(
        !ledger
            .entries
            .iter()
            .any(|e| matches!(&e.change, Change::Done { job } if job == "serve"))
    );

    // The coordinator killed and started again: it knows the asks from its ledger, numbers the
    // next from 50, and the members run it.
    kill(&mut coordinating);
    laptop.says("the control channel ended");
    let start = pool.start("workstation", Some(&at), None);
    with_state(&pool, &start);
    let (_second, answers_at) = coordinator_from(Program::command(Some(&start)));
    assert_eq!(answers_at, at);
    laptop.says_times("joined the pool", 2);
    server.says_times("joined the pool", 2);
    assert_eq!(ask_one(&start, "serve", key, &same), (*first, true));
    let late = valued_item(&pool, "late", 7.0);
    let (late_item, _) = ask_one(&start, "serve", "late", &late);
    assert_eq!(late_item, 50);
    assert_eq!(
        answered_sum(&start, "serve", 50, &answers.join("late")),
        1024.0 * 7.0
    );
    assert_eq!(
        answered_sum(&start, "serve", 3, &answers.join("three")),
        numbered.iter().find(|(_, f, _)| *f == 3).unwrap().2 * 1024.0
    );
    // Ended, it is no job here: what it ran is answered no more.
    let ended = door(&start, &["end", "serve"]);
    assert_eq!(ended.code, Some(0), "{}", ended.said);
    assert_eq!(
        refused_at(&start, &["answer", "serve", "0", path(&answers)]),
        DoorRefusal::NoJob {
            job: "serve".into()
        }
    );
}

#[test]
fn a_service_whose_first_part_is_the_coordinators_own_hands_its_next_part_each_item_asked() {
    // `split` on the coordinator's own device, which reads each item where it is, and `sum` on
    // the laptop, which waits for each ask: what `split` sends for an item the laptop's runner has
    // not reached yet waits for it in its mailbox, however soon it comes.
    let pool = Pool::new("served");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    // The laptop answers, so that the coordinator sends it what `split` makes.
    let laptop_start = pool.start_in("laptop", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "near", ["workstation", "laptop"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("runs `split` of the job `near` on 0 items");
    laptop.says("runs `sum` of the job `near` on 0 items");
    let answers = pool.dir.join("answers");
    for k in 0..20u64 {
        let key = format!("k{k}");
        let item = valued_item(&pool, &key, k as f32);
        assert_eq!(ask_one(&start, "near", &key, &item), (k, false));
        let sum = answered_sum(&start, "near", k, &answers.join(&key));
        assert_eq!(sum, 1024.0 * k as f32, "item {k}");
    }
}

#[test]
fn an_ask_asked_again_under_its_key_is_answered_once_the_first_ask_s_line_is_synced() {
    // A client whose answer is slow asks again as it was: the answer repeats the first ask's
    // numbers, which a crash before that ask's line is synced would lose, and the next ask take.
    let pool = Pool::new("asked-again-held");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let hold = Hold(pool.dir.join("hold"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::coordinator::HOLD_SYNC, &hold.0);
    let (mut coordinating, at) = coordinator_from(command);
    let laptop_start = pool.start_in("laptop", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &laptop_start);
    let mut laptop = Program::start(Some(&laptop_start));
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "near", ["workstation", "laptop"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    coordinating.says("runs `split` of the job `near` on 0 items");
    laptop.says("runs `sum` of the job `near` on 0 items");
    let entries = read_ledger(&pool).0.entries.len();

    hold.on();
    let item = valued_item(&pool, "k", 3.0);
    let asking = |item: PathBuf| {
        let start = start.clone();
        thread::spawn(move || ask_one(&start, "near", "k", &item))
    };
    let first = asking(item.clone());
    coordinating.says("takes 1 items asked of `near` under `k`, from item 0");
    let again = asking(item);
    // Longer than a door's answer takes when nothing is held, its program's start included.
    thread::sleep(Duration::from_secs(2));
    assert!(
        !first.is_finished(),
        "the first ask answered before its line"
    );
    assert!(
        !again.is_finished(),
        "the ask asked again answered before the first's line"
    );
    assert_eq!(read_ledger(&pool).0.entries.len(), entries);

    hold.off();
    assert_eq!(first.join().unwrap(), (0, false));
    assert_eq!(again.join().unwrap(), (0, true));
    let (ledger, _) = read_ledger(&pool);
    let asks = ledger
        .entries
        .iter()
        .filter(|e| matches!(&e.change, Change::Ask { key, .. } if key == "k"))
        .count();
    assert_eq!(asks, 1);
    let answers = pool.dir.join("answers");
    assert_eq!(answered_sum(&start, "near", 0, &answers), 1024.0 * 3.0);
}

/// How many results of a divided service's batch may be written after an item asked
/// interactively was asked and before its own: the item the first member is on, those already
/// sent on to the next, at most an outbox's window, the item the next is on, and its results on
/// their way to the coordinator, at most a window more (`outbox::WINDOW`, 128).
const AHEAD_OF_INTERACTIVE: usize = 2 * 128 + 2;

#[test]
fn an_item_asked_interactively_passes_the_first_member_ahead_of_a_batch() {
    // A batch the service works through, two members over, and an item asked interactively
    // while it does: the first member runs it at its next item, and the next member as it comes,
    // behind what was already sent to it. The first member's step is held from the ask until the
    // item is there, so that how much of the batch goes before it is not how long the ask took.
    let pool = Pool::new("interactive");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", None, Some(&at), description());
    with_state(&pool, &laptop_start);
    let hold = pool.dir.join("hold-step");
    let mut command = Program::command(Some(&laptop_start));
    command.env(mag_mar::member::HOLD_STEP, &hold);
    let mut laptop = Program::spawn(command);
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "serve", ["laptop", "server"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `serve` on 0 items");
    server.says("runs `sum` of the job `serve` on 0 items");

    // A batch, and an item asked interactively while the service works through it.
    const BATCH: u64 = 3000;
    let items: Vec<PathBuf> = (0..BATCH)
        .map(|k| valued_item(&pool, &format!("b{k}"), (k % 7) as f32))
        .collect();
    // Asked 300 at a time: the coordinator reads each item into its store before it answers, all
    // in a second of a CPU, and a door command waits a minute for its answer.
    for (n, some) in (0u64..).zip(items.chunks(300)) {
        let key = format!("batch-{n}");
        let mut args = vec!["ask", "serve", "--key", &key];
        for item in some {
            args.extend(["--item", "numbers", path(item)]);
        }
        let asked = door(&start, &args);
        assert!(
            matches!(
                asked.answer,
                Some(DoorAnswer::Asked { first, count: 300, .. }) if first == n * 300
            ),
            "{:?}: {}",
            asked.answer,
            asked.said
        );
    }
    // Asked once the batch's results come.
    let limit = Instant::now() + HUNG;
    while !read_ledger(&pool)
        .0
        .entries
        .iter()
        .any(|e| matches!(e.change, Change::Result { .. }))
    {
        assert!(Instant::now() < limit, "no result of the batch came");
        thread::sleep(Duration::from_millis(5));
    }
    std::fs::write(&hold, b"").unwrap();
    let now = valued_item(&pool, "now", 9.0);
    let asked = door(
        &start,
        &[
            "ask",
            "serve",
            "--key",
            "now",
            "--interactive",
            "--item",
            "numbers",
            path(&now),
        ],
    );
    assert!(
        matches!(
            asked.answer,
            Some(DoorAnswer::Asked {
                first: BATCH,
                count: 1,
                ..
            })
        ),
        "{:?}: {}",
        asked.answer,
        asked.said
    );
    // Its blob is the tensor's bytes: 1024 of its value.
    let hash = mag_mar::store::hash_of(&9.0f32.to_le_bytes().repeat(1024));
    laptop.says(&format!("fetched {hash}"));
    std::fs::remove_file(&hold).unwrap();
    let answers = pool.dir.join("answers");
    assert_eq!(
        answered_sum(&start, "serve", BATCH, &answers.join("now")),
        9216.0
    );
    // The batch goes on to its end, waited for as long as results come.
    let (mut came, mut limit) = (0, Instant::now() + HUNG);
    while came <= BATCH as usize {
        thread::sleep(Duration::from_millis(100));
        let now = results_in(&pool).len();
        if now > came {
            (came, limit) = (now, Instant::now() + HUNG);
        }
        assert!(Instant::now() < limit, "no result came after {came}");
    }
    assert_eq!(
        answered_sum(&start, "serve", BATCH - 1, &answers.join("last")),
        1024.0 * ((BATCH - 1) % 7) as f32
    );

    // In the ledger: the batch's results written after the interactive ask, and of them, those
    // written before its result.
    let (ledger, _) = read_ledger(&pool);
    let asked_at = ledger
        .entries
        .iter()
        .position(|e| matches!(&e.change, Change::Ask { key, .. } if key == "now"))
        .unwrap();
    let results: Vec<u64> = ledger.entries[asked_at..]
        .iter()
        .filter_map(|e| match &e.change {
            Change::Result { item, .. } => Some(*item),
            _ => None,
        })
        .collect();
    let ahead = results.iter().position(|&i| i == BATCH).unwrap();
    let after = results.len() - ahead - 1;
    eprintln!(
        "batch results after the ask: {} ahead of it, {after} after",
        ahead
    );
    assert!(
        ahead <= AHEAD_OF_INTERACTIVE,
        "{ahead} of the batch ahead of it"
    );
    // The batch had more left than may be ahead of it: run in order, it would have waited for
    // them all.
    assert!(
        ahead + after > AHEAD_OF_INTERACTIVE,
        "the batch had {} items left when it was asked: too few to tell",
        ahead + after
    );
    coordinating.says("1 items asked of `serve` under `now`");
}

/// J5: a member cut off from the coordinator, a step of its held past its grace. It stops its
/// parts at half its grace, at their step boundary, before the coordinator gives its devices up a
/// grace after its side of the channel ended; what the held step made, under the arrangement
/// before, is counted nowhere, and the item asked meanwhile is answered once, from the placing
/// after the member came back.
#[test]
fn a_member_cut_off_stops_its_parts_at_half_its_grace_before_the_pool_places_them_again() {
    within(Duration::from_secs(4), a_member_cut_off);
}

/// How long after the member last heard the coordinator it said it stops its parts.
fn a_member_cut_off() -> Duration {
    let pool = Pool::new("cut-off");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    // The laptop dials through a relay the test cuts, and its steps wait while a file is there.
    // Its own start file gives it 60 s to give a device back; the coordinator's, 2 s, which the
    // pool holds it to and tells it as it joins.
    let relay = Relay::to(&at);
    let laptop_start = pool.start_in(
        "laptop",
        Some("127.0.0.1:0"),
        Some(&relay.at),
        description(),
    );
    with_state(&pool, &laptop_start);
    let hold = pool.dir.join("hold-step");
    let mut command = Program::command(Some(&laptop_start));
    command.env(mag_mar::member::HOLD_STEP, &hold);
    let mut laptop = Program::spawn(command);
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "serve", ["laptop", "server"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `serve` on 0 items");
    server.says("runs `sum` of the job `serve` on 0 items");
    let answers = pool.dir.join("answers");
    let k0 = valued_item(&pool, "k0", 1.0);
    assert_eq!(ask_one(&start, "serve", "k0", &k0), (0, false));
    assert_eq!(
        answered_sum(&start, "serve", 0, &answers.join("k0")),
        1024.0
    );

    // Item 1's step on the laptop held, and the laptop cut off as it holds it.
    std::fs::write(&hold, b"").unwrap();
    let k1 = valued_item(&pool, "k1", 2.0);
    assert_eq!(ask_one(&start, "serve", "k1", &k1), (1, false));
    laptop.says_times("fetched sha256:", 2);
    thread::sleep(Duration::from_millis(500));
    relay.cut(true);
    // The grace here is the least, 5 s: the laptop stops at its half, counted from the last word
    // it heard.
    let grace = mag_mar::coordinator::LEAST_GRACE;
    laptop.says("has heard nothing from the coordinator for 2.5 s, half its grace");
    let [to_laptop, to_coordinator] = [0, 1].map(|i| *relay.passed[i].lock().unwrap());
    let stopped = to_laptop.elapsed();
    assert!(stopped >= grace / 2, "{stopped:?}");
    // The coordinator ends its side half a grace after it last heard the laptop, and gives the
    // laptop's device up a grace after that: so the laptop, stopped at half a grace, has a grace
    // to spare.
    let limit = Instant::now() + HUNG;
    let left = loop {
        let (ledger, _) = read_ledger(&pool);
        if ledger
            .entries
            .iter()
            .any(|e| matches!(&e.change, Change::Leave { device } if device.member == "laptop"))
        {
            break to_coordinator.elapsed();
        }
        assert!(
            Instant::now() < limit,
            "the laptop's device was never given up"
        );
        thread::sleep(Duration::from_millis(20));
    };
    assert!(left >= grace / 2 + grace, "{left:?}");
    // The server is told so once the leave is synced, and stops its part: it has, once it begins
    // a job placed on it after.
    let after = two_parts_on(&pool, "after", ["server", "server"]);
    let taken = submit_with(&start, &after, &numbered_items(&pool, 1));
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    server.says("runs `split`, `sum` of the job `after`");
    // The held step ends after the grace, and its runner stops there, no one taking what it made;
    // then the laptop comes back.
    std::fs::remove_file(&hold).unwrap();
    laptop.says("stopped its parts of `serve`");
    relay.cut(false);
    laptop.says_times("joined the pool", 2);
    // Item 1 answered once, from the placing after.
    assert_eq!(
        answered_sum(&start, "serve", 1, &answers.join("k1")),
        2048.0
    );
    let (ledger, _) = read_ledger(&pool);
    let results = ledger
        .entries
        .iter()
        .filter(|e| matches!(&e.change, Change::Result { item: 1, .. }))
        .count();
    assert_eq!(results, 1);
    // The step held under the arrangement before is said once the laptop is back: item 1's
    // `split` ran twice, once on each side of the cut, and no more.
    let steps = |part: &str| {
        read_ledger(&pool)
            .0
            .entries
            .iter()
            .filter(|e| matches!(&e.change, Change::Step { part: p, item: 1, .. } if p == part))
            .count()
    };
    assert!(steps("split") <= 2, "{}", steps("split"));
    assert_eq!(steps("sum"), 1);
    coordinating.says("`laptop` went without leaving (nothing came from the other end for 2.5 s");
    coordinating.says_times("`laptop` joined with 1 devices", 2);
    stopped
}

/// J5: a service's member killed without warning while items asked are in flight on it. Its part,
/// pinned to no member, goes to the device left a grace after the member went, and each item is
/// answered once, its steps run again there.
#[test]
fn a_service_whose_member_is_killed_runs_on_the_rest_each_request_in_flight_answered_once() {
    // The server states `sum` at 1 s a step on each of its devices, the workstation at 10 s: the
    // service goes to the server.
    let mut described = brief();
    described.offers[0] = offer_of_sum("workstation", 8 << 30, 10.0, false);
    described.offers[1] = offer_of_sum("server", 16 << 30, 1.0, false);
    described.offers[2] = Offer {
        device: DeviceId {
            member: "server".into(),
            index: 1,
        },
        ..offer_of_sum("server", 24 << 30, 1.0, false)
    };
    let pool = Pool::new("killed-runs-on");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, described.clone());
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", None, Some(&at), described);
    with_state(&pool, &server_start);
    let hold = pool.dir.join("hold-step");
    let mut command = Program::command(Some(&server_start));
    command.env(mag_mar::member::HOLD_STEP, &hold);
    let mut server = Program::spawn(command);
    server.says("joined the pool");
    let graph = movable_graph(&pool, "serve");
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    server.says("runs `sum` of the job `serve` on 0 items");
    // Three items asked while the server holds its steps: in flight on it.
    std::fs::write(&hold, b"").unwrap();
    let values = [1.0, 2.0, 3.0];
    for (i, value) in values.iter().enumerate() {
        let item = valued_item(&pool, &format!("k{i}"), *value);
        assert_eq!(
            ask_one(&start, "serve", &format!("k{i}"), &item),
            (i as u64, false)
        );
    }
    server.says_times("fetched sha256:", 3);
    thread::sleep(Duration::from_millis(500));
    assert!(results_in(&pool).is_empty());
    server.child.kill().unwrap();
    let killed = Instant::now();
    coordinating.says("`server` went without leaving");
    coordinating.says("`server` did not join again within its grace");
    // Each answered once, from the workstation's device.
    let answers = pool.dir.join("answers");
    for (i, value) in values.iter().enumerate() {
        let sum = answered_sum(&start, "serve", i as u64, &answers.join(format!("k{i}")));
        assert_eq!(sum, value * 1024.0);
    }
    let answered = killed.elapsed();
    // The grace is the least, 5 s, counted from the coordinator's end of the channel, which a
    // killed program's system closes at once.
    assert!(answered >= Duration::from_secs(5), "{answered:?}");
    assert_eq!(results_in(&pool), every_result(&["sum"], 3));
    assert_eq!(
        status_at(&start).jobs[0].arrangement.places,
        [Place::On(DeviceId {
            member: "workstation".into(),
            index: 0,
        })]
    );
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
}

/// J5: a service's member killed without warning, its part pinned to it: the service pauses a
/// grace after, the part kept off every other device for its pin, and each item asked meanwhile
/// is answered once when the member's program is started again.
#[test]
fn a_service_whose_pinned_member_is_killed_pauses_with_its_reason_and_answers_once_back() {
    let pool = Pool::new("killed-pauses");
    let start = pool.start_in("workstation", Some("127.0.0.1:0"), None, brief());
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), brief());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", Some("127.0.0.1:0"), Some(&at), brief());
    with_state(&pool, &laptop_start);
    let hold = pool.dir.join("hold-step");
    let laptop_command = || {
        let mut command = Program::command(Some(&laptop_start));
        command.env(mag_mar::member::HOLD_STEP, &hold);
        command
    };
    let mut laptop = Program::spawn(laptop_command());
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "serve", ["laptop", "server"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `serve` on 0 items");
    std::fs::write(&hold, b"").unwrap();
    let item = valued_item(&pool, "k0", 2.0);
    assert_eq!(ask_one(&start, "serve", "k0", &item), (0, false));
    laptop.says("fetched sha256:");
    thread::sleep(Duration::from_millis(500));
    laptop.child.kill().unwrap();
    coordinating.says("`laptop` did not join again within its grace");
    // Paused: `split` is waiting, kept off every device left for its pin, and the server's part
    // with it.
    assert_eq!(
        status_at(&start).jobs[0].arrangement.places,
        [Place::Waiting, Place::Waiting]
    );
    // The leave's line is written on a thread of its own: read once it is in.
    let limit = Instant::now() + HUNG;
    let ledger = loop {
        let (ledger, _) = read_ledger(&pool);
        let left = (ledger.entries.iter())
            .any(|e| matches!(&e.change, Change::Leave { device } if device.member == "laptop"));
        if left {
            break ledger;
        }
        assert!(
            Instant::now() < limit,
            "no leave of the laptop in the ledger"
        );
        thread::sleep(Duration::from_millis(20));
    };
    let pinned: Vec<String> = (ledger.kept_off("serve").iter())
        .filter_map(|r| match r {
            Removal::Pin { part, device } if part == "split" => Some(device.member.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(pinned, ["server", "server", "workstation"]);
    // Its program started again, and its steps no longer held: answered once.
    std::fs::remove_file(&hold).unwrap();
    let mut laptop = Program::spawn(laptop_command());
    laptop.says("joined the pool");
    let sum = answered_sum(&start, "serve", 0, &pool.dir.join("answers"));
    assert_eq!(sum, 2048.0);
    assert_eq!(results_in(&pool), every_result(&["sum"], 1));
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
}

/// Step e: a service running, an item asked in flight on its step held, stopped whole for a job of
/// twice its priority that needs its device. The job runs and ends; the service is placed again,
/// and each item asked, before the stop and while stopped, is answered once.
#[test]
fn a_service_stopped_for_a_job_answers_each_item_asked_once_when_placed_again() {
    let pool = Pool::new("stopped-service");
    let start = pool.start("workstation", Some("127.0.0.1:0"), None);
    with_state(&pool, &start);
    let (mut coordinating, at) = coordinator_from(Program::command(Some(&start)));
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let laptop_start = pool.start_in("laptop", Some("127.0.0.1:0"), Some(&at), description());
    with_state(&pool, &laptop_start);
    let hold = pool.dir.join("hold-step");
    let mut command = Program::command(Some(&laptop_start));
    command.env(mag_mar::member::HOLD_STEP, &hold);
    let mut laptop = Program::spawn(command);
    laptop.says("joined the pool");
    let graph = two_parts_on(&pool, "serve", ["laptop", "server"]);
    let taken = door(&start, &["submit", path(&graph), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    laptop.says("runs `split` of the job `serve` on 0 items");
    let answers = pool.dir.join("answers");
    let k0 = valued_item(&pool, "k0", 1.0);
    assert_eq!(ask_one(&start, "serve", "k0", &k0), (0, false));
    assert_eq!(
        answered_sum(&start, "serve", 0, &answers.join("k0")),
        1024.0
    );
    // Item 1's step held on the laptop as the job arrives: of priority 2, its one part pinned to
    // the laptop and needing all its device's memory, which the service holds a part of.
    std::fs::write(&hold, b"").unwrap();
    let k1 = valued_item(&pool, "k1", 2.0);
    assert_eq!(ask_one(&start, "serve", "k1", &k1), (1, false));
    laptop.says_times("fetched sha256:", 2);
    thread::sleep(Duration::from_millis(300));
    let urgent = pool.dir.join("urgent.json");
    let text = serde_json::to_string_pretty(&serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "urgent", "priority": 2 },
        "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
        "parts": [{
            "name": "sum",
            "unit": { "name": "sum", "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 4u64 << 30,
            "weights": [],
            "tolerance": "exact",
            "pin": { "member": "laptop" }
        }],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    }))
    .unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    std::fs::write(&urgent, text).unwrap();
    let taken = submit_with(&start, &urgent, &numbered_items(&pool, 3));
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let (ledger, _) = read_ledger(&pool);
    let record = &ledger.entries.last().unwrap().record;
    let chosen = &record.candidates[record.chosen.unwrap()];
    assert!(chosen.moves.contains(&mag_by::Move::Stop), "{chosen:?}");
    assert_eq!(
        status_at(&start).jobs[0].arrangement.places,
        [Place::Waiting, Place::Waiting]
    );
    // Asked while stopped: written, and waits.
    let k2 = valued_item(&pool, "k2", 3.0);
    assert_eq!(ask_one(&start, "serve", "k2", &k2), (2, false));
    // The held step ends; the laptop's runner of `split` stops there, and the job runs.
    std::fs::remove_file(&hold).unwrap();
    coordinating.says("`urgent` is done, its 3 results in");
    // Placed again: each item answered once, the one in flight at the stop with the rest.
    for (item, (key, value)) in [(1, ("k1", 2.0)), (2, ("k2", 3.0))] {
        let sum = answered_sum(&start, "serve", item, &answers.join(key));
        assert_eq!(sum, value * 1024.0);
    }
    let (ledger, _) = read_ledger(&pool);
    let serve_results: Vec<u64> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Result { job, item, .. } if job == "serve" => Some(*item),
            _ => None,
        })
        .collect();
    assert_eq!(serve_results, [0, 1, 2]);
    assert!(!coordinating.said("already"), "{:#?}", coordinating.said);
    // The step held at the stop is the one run twice: under the arrangement before, and again.
    let steps = ledger
        .entries
        .iter()
        .filter(|e| {
            matches!(&e.change,
                Change::Step { job, part, item: 1, .. } if job == "serve" && part == "split")
        })
        .count();
    assert!((1..=2).contains(&steps), "{steps}");
}

/// A pool whose service's chain is divided over three devices ([`squeezable`]), and a job that
/// squeezes it.
struct Squeezable {
    pool: Pool,
    described: Description,
    start: PathBuf,
    at: String,
    coordinating: Program,
    server: Program,
    /// The coordinator's steps wait while this file is there.
    hold: PathBuf,
    /// Its ledger's syncs, held while this is on, if it was made to hold them.
    sync: Hold,
    answers: PathBuf,
    /// `urgent`'s graph: one part of 8 GiB, of priority 2, which no device holds beside a part of
    /// the chain.
    urgent: PathBuf,
    /// The chain over three devices, one part on each.
    spread: [Place; 3],
    asked: u64,
}

/// The service `serve`, whose chain, `s0` and `s1` of `split` and `sum`, is divided over the
/// workstation's device and the server's two, one part on each, the coordinator answering at
/// `listen`; its ledger's syncs held by `sync` if `syncs` is true.
fn squeezable(name: &str, listen: &str, syncs: bool) -> Squeezable {
    let costs = |member: &str, index: u32, gib: u64, split: f64, sum: f64| Offer {
        device: DeviceId {
            member: member.into(),
            index,
        },
        costs: [("split", split), ("sum", sum)]
            .into_iter()
            .map(|(unit, seconds)| mag_by::Cost {
                unit: mag_by::Unit {
                    name: unit.into(),
                    version: 1,
                },
                seconds_per_step: seconds,
                band: 0.05,
                estimate: false,
            })
            .collect(),
        ..offer(member, index, gib << 30)
    };
    let mut described = description();
    described.members.retain(|m| m.name != "laptop");
    described.offers = vec![
        costs("workstation", 0, 8, 0.01, 0.005),
        costs("server", 0, 8, 0.02, 0.01),
        costs("server", 1, 12, 0.04, 0.01),
    ];
    let pool = Pool::new(name);
    let start = pool.start_in("workstation", Some(listen), None, described.clone());
    with_state(&pool, &start);
    let hold = pool.dir.join("hold-step");
    let sync = Hold(pool.dir.join("hold-sync"));
    let mut command = Program::command(Some(&start));
    command.env(mag_mar::member::HOLD_STEP, &hold);
    if syncs {
        command.env(mag_mar::coordinator::HOLD_SYNC, &sync.0);
    }
    let (coordinating, at) = coordinator_from(command);
    let server_start = pool.start_in("server", Some("127.0.0.1:0"), Some(&at), described.clone());
    with_state(&pool, &server_start);
    let mut server = Program::start(Some(&server_start));
    server.says("joined the pool");
    let part = |name: &str, unit: &str, gib: u64| {
        serde_json::json!({
            "name": name,
            "unit": { "name": unit, "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": gib << 30,
            "weights": [],
            "tolerance": "exact"
        })
    };
    let write = |file: &str, graph: serde_json::Value| {
        let path = pool.dir.join(file);
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    };
    let serve = write(
        "serve.json",
        serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": "serve", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
            "parts": [part("s0", "split", 5), part("s1", "split", 5), part("sum", "sum", 5)],
            "chains": [{ "name": "layers", "parts": ["s0", "s1", "sum"] }],
            "edges": [
                { "from": "numbers", "to": "s0", "dtype": "f32", "bytes": 4096 },
                { "from": "s0", "to": "s1", "dtype": "f32", "bytes": 4096 },
                { "from": "s1", "to": "sum", "dtype": "f32", "bytes": 4096 },
                { "from": "sum", "dtype": "f32", "bytes": 4 }
            ]
        }),
    );
    let urgent = write(
        "urgent.json",
        serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": "urgent", "priority": 2 },
            "inputs": [{ "name": "numbers", "bytes": 4096, "keep": "site" }],
            "parts": [part("sum", "sum", 8)],
            "chains": [],
            "edges": [
                { "from": "numbers", "to": "sum", "dtype": "f32", "bytes": 4096 },
                { "from": "sum", "dtype": "f32", "bytes": 4 }
            ]
        }),
    );
    let taken = door(&start, &["submit", path(&serve), "--service"]);
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    let on = |member: &str, index: u32| {
        Place::On(DeviceId {
            member: member.into(),
            index,
        })
    };
    let spread = [on("workstation", 0), on("server", 0), on("server", 1)];
    assert_eq!(status_at(&start).jobs[0].arrangement.places, spread);
    let answers = pool.dir.join("answers");
    Squeezable {
        pool,
        described,
        start,
        at,
        coordinating,
        server,
        hold,
        sync,
        answers,
        urgent,
        spread,
        asked: 0,
    }
}

impl Squeezable {
    /// Asks `n` items more, each of the value one past its number.
    fn ask(&mut self, n: u64) {
        for _ in 0..n {
            let key = format!("k{}", self.asked);
            let item = valued_item(&self.pool, &key, (self.asked + 1) as f32);
            assert_eq!(
                ask_one(&self.start, "serve", &key, &item),
                (self.asked, false)
            );
            self.asked += 1;
        }
    }

    /// Each of `items` answered, its sum right.
    fn answered(&self, items: std::ops::Range<u64>) {
        for item in items {
            let at = self.answers.join(format!("k{item}"));
            assert_eq!(
                answered_sum(&self.start, "serve", item, &at),
                (item + 1) as f32 * 1024.0
            );
        }
    }

    /// The items with a result of `serve` in the ledger, in its order: each once.
    fn results(&self) -> Vec<u64> {
        (read_ledger(&self.pool).0.entries.iter())
            .filter_map(|e| match &e.change {
                Change::Result { job, item, .. } if job == "serve" => Some(*item),
                _ => None,
            })
            .collect()
    }

    /// The devices `job` is placed on now.
    fn devices(&self, job: &str) -> std::collections::BTreeSet<DeviceId> {
        (status_at(&self.start).jobs.iter())
            .filter(|j| j.arrangement.job == job)
            .flat_map(|j| j.arrangement.places.clone())
            .filter_map(|p| match p {
                Place::On(d) => Some(d),
                _ => None,
            })
            .collect()
    }

    /// Waits until the service is over three devices again.
    fn spread_back(&self) {
        let limit = Instant::now() + HUNG;
        while status_at(&self.start).jobs[0].arrangement.places != self.spread {
            assert!(Instant::now() < limit, "{:?}", status_at(&self.start));
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// The coordinator killed, and started again at the same address, its steps held as before.
    fn restart(&mut self) {
        kill(&mut self.coordinating);
        self.server.says("the control channel ended");
        let start = self
            .pool
            .start_in("workstation", Some(&self.at), None, self.described.clone());
        with_state(&self.pool, &start);
        let mut command = Program::command(Some(&start));
        command.env(mag_mar::member::HOLD_STEP, &self.hold);
        let (coordinating, at) = coordinator_from(command);
        assert_eq!(at, self.at);
        self.coordinating = coordinating;
        self.start = start;
    }
}

/// J3 on the pool test: the service of [`squeezable`]; a job of twice its priority arrives
/// needing a whole device, its steps held on the coordinator's device so that it runs long enough
/// to be seen. The loop squeezes the chain off one device, onto the other two, with each other
/// way it had in the record; the service answers on two meanwhile; when the job ends, it spreads
/// back over three. Each item asked, before, during and after, is answered once.
#[test]
fn a_divided_service_is_squeezed_for_a_job_answers_on_two_and_spreads_back() {
    let mut s = squeezable("squeezed", "127.0.0.1:0", false);
    s.ask(3);
    s.answered(0..3);
    std::fs::write(&s.hold, b"").unwrap();
    let taken = submit_with(&s.start, &s.urgent, &numbered_items(&s.pool, 3));
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    s.ask(3);
    // The squeeze, and each other way the loop had: off the workstation's device or the server's
    // first; not its second, as the other two do not hold the chain.
    let (ledger, _) = read_ledger(&s.pool);
    let record = &(ledger.entries.iter())
        .find(|e| matches!(&e.change, Change::Submit { graph, .. } if graph.job.name == "urgent"))
        .unwrap()
        .record;
    let squeezed: std::collections::BTreeSet<DeviceId> = (record.candidates.iter())
        .flat_map(|c| &c.moves)
        .filter_map(|m| match m {
            mag_by::Move::Squeeze { taken } => taken.first().map(|(_, d)| d.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(squeezed.len(), 2, "{squeezed:?}");
    let chosen = &record.candidates[record.chosen.unwrap()];
    assert!(
        (chosen.moves.iter()).any(|m| matches!(m, mag_by::Move::Squeeze { .. })),
        "{chosen:?}"
    );
    assert_eq!(s.devices("serve").len(), 2);
    assert_eq!(s.devices("urgent").len(), 1);
    assert!(s.devices("serve").is_disjoint(&s.devices("urgent")));
    // It answers on two while the job runs, the items asked as it arrived and since.
    s.answered(3..6);
    // The job's steps let go: it ends, and the service spreads back over three.
    std::fs::remove_file(&s.hold).unwrap();
    s.coordinating.says("`urgent` is done, its 3 results in");
    s.spread_back();
    s.ask(3);
    s.answered(6..9);
    assert_eq!(s.results(), (0..9).collect::<Vec<_>>());
    assert!(
        !s.coordinating.said("already"),
        "{:#?}",
        s.coordinating.said
    );
}

/// Restart during a squeeze (8.8): the coordinator of [`squeezable`] killed with the job's entry,
/// which squeezes the service, handed to its ledger and not synced; and again with it synced and
/// the members told. Started again on its ledger, it has the service where the ledger has it:
/// over three devices, the job never taken, where the entry was not synced; squeezed onto two
/// beside the job where it was, and spread back once the job ends. Every part is on one device,
/// and each item asked is answered once.
#[test]
fn a_coordinator_killed_during_a_squeeze_has_each_part_on_one_device_and_answers_each_once() {
    // Killed with the squeeze's entry not synced.
    let mut s = squeezable("squeeze-unsynced", &steady_address(), true);
    s.ask(3);
    s.answered(0..3);
    s.sync.on();
    let submitting = {
        let (start, urgent, items) = (
            s.start.clone(),
            s.urgent.clone(),
            numbered_items(&s.pool, 3),
        );
        thread::spawn(move || submit_with(&start, &urgent, &items))
    };
    // Taken, and the squeeze made in the coordinator's pool, its entry handed to the writer
    // that holds it: the status does not wait for a sync.
    let limit = Instant::now() + HUNG;
    while s.devices("urgent").len() != 1 {
        assert!(Instant::now() < limit, "{:?}", status_at(&s.start));
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(s.devices("serve").len(), 2);
    thread::sleep(HELD);
    s.restart();
    s.sync.off();
    assert_ne!(submitting.join().unwrap().code, Some(0));
    s.server.says_times("joined the pool", 2);
    assert!(
        !(read_ledger(&s.pool).0.entries.iter()).any(
            |e| matches!(&e.change, Change::Submit { graph, .. } if graph.job.name == "urgent")
        )
    );
    assert_eq!(status_at(&s.start).jobs[0].arrangement.places, s.spread);
    s.ask(3);
    s.answered(3..6);
    assert_eq!(s.results(), (0..6).collect::<Vec<_>>());

    // Killed with the squeeze synced and told, the job's steps held.
    let mut s = squeezable("squeeze-synced", &steady_address(), false);
    s.ask(3);
    s.answered(0..3);
    std::fs::write(&s.hold, b"").unwrap();
    let taken = submit_with(&s.start, &s.urgent, &numbered_items(&s.pool, 3));
    assert_eq!(taken.code, Some(0), "{}", taken.said);
    s.ask(3);
    s.restart();
    s.server.says_times("joined the pool", 2);
    // Where the ledger has it: the chain on two devices, the job on the third.
    assert_eq!(s.devices("serve").len(), 2);
    assert_eq!(s.devices("urgent").len(), 1);
    assert!(s.devices("serve").is_disjoint(&s.devices("urgent")));
    s.answered(3..6);
    std::fs::remove_file(&s.hold).unwrap();
    s.coordinating.says("`urgent` is done, its 3 results in");
    s.spread_back();
    s.ask(3);
    s.answered(6..9);
    assert_eq!(s.results(), (0..9).collect::<Vec<_>>());
}
