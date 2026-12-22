//! The door: a local socket on the coordinator's machine, at the start file's `door`, where a
//! command run there asks the pool to take a job, to end one, for its status, or to give a device
//! back for the host's need.
//!
//! - **The coordinator serves it** ([`Door::open`]). It is a Unix socket of mode 0600, so that
//!   only the coordinator's user can connect to it. It is bound inside a new directory of mode
//!   0700 beside the door's path, made 0600 there, and only then renamed to the door's path, so
//!   that no one else can reach it at any moment. Beside it, `DOOR.lock` (the door's path and
//!   `.lock`) is held locked while the coordinator serves the door; it is never removed.
//! - **A door's path is short** ([`LONGEST_PATH`]): a socket's path holds at most 107 bytes on
//!   Linux and 103 on macOS, and the socket is bound first at the door's path with `.new/s`
//!   added, so a door's path is at most 101 bytes on Linux and 97 on macOS. It counts as
//!   written: a relative path is its own bytes, whatever directory it is taken from, since the
//!   socket's address holds it as written. A longer one is refused before anything is made
//!   ([`DoorError::TooLong`]).
//! - **One coordinator at a door.** A door whose lock another process holds, or at whose path a
//!   socket answers, is refused ([`DoorError::Held`]). A socket at the path that no one answers
//!   is a door a coordinator left when it stopped, and is replaced. Anything else at the path is
//!   refused and left as it is ([`DoorError::NotASocket`]): it is not a door.
//! - **One request a connection.** The command writes one [`DoorRequest`] as a line of JSON; the
//!   coordinator answers with one [`DoorAnswer`] as a line of JSON, and closes. A request that
//!   changes the pool is applied to it and written to its ledger, and synced, before the answer
//!   is written. A coordinator that stops before then closes the connection with no answer.
//! - **Taking a device back by need.** The pool chooses the device of the kind asked for whose
//!   loss costs it least (`mag_mortar::Pool::give_up`), the coordinator's own last; its leave is
//!   written to the ledger; its member is told to give it back within the deadline
//!   (`mag_by::Control::GiveBack`); and the door answers once the member says it has, or at the
//!   deadline, when the device is the host's whatever the member says. A need nothing in the pool
//!   meets is refused, and so is a take-back by name, which is the host's SIGTERM to the member.
//! - **The command** ([`command`], `mag-mar door`) finds the door by the start file `MAG_START`
//!   names, asks, prints the answer and exits with a status that says what it was. With no
//!   coordinator at the door it fails at once.

use std::fmt;
use std::io;
use std::time::Duration;

use mag_by::{Asks, DeviceKind, DoorAnswer, DoorRequest, Graph, Items, TakeBack};

/// The longest request line the coordinator reads, in bytes: a graph is a few kilobytes, and
/// even a large one far less than this.
pub const REQUEST_LIMIT: u64 = 64 << 20;

/// How long the coordinator waits for a request's line once a command has connected.
pub const REQUEST_WAIT: Duration = Duration::from_secs(10);

/// How long the command waits for the coordinator's answer once its request is written; for a
/// take-back, this beyond its deadline, since the answer waits for the device's member.
pub const ANSWER_WAIT: Duration = Duration::from_secs(60);

/// How long the command waits for the answer to `request` once it is written: [`ANSWER_WAIT`],
/// and for a take-back its deadline besides, since the answer waits for the device's member.
pub fn answer_wait(request: &DoorRequest) -> Duration {
    let deadline = match request {
        DoorRequest::TakeBack(t) => {
            Duration::try_from_secs_f64(t.deadline_seconds()).unwrap_or(Duration::MAX)
        }
        _ => Duration::ZERO,
    };
    ANSWER_WAIT.saturating_add(deadline)
}

/// Why the coordinator cannot serve its door.
#[derive(Debug)]
pub enum DoorError {
    /// Another coordinator serves this door: it holds the door's lock, or a socket at its path
    /// answers.
    Held,
    /// Something other than a socket is at the door's path. It is left as it is.
    NotASocket,
    /// The door's path is `bytes` long, more than the `longest` a socket can be bound at here
    /// ([`LONGEST_PATH`]). Nothing is made.
    TooLong { bytes: usize, longest: usize },
    /// The door's socket, its lock or the directory it is bound in could not be made.
    Io(io::Error),
}

impl fmt::Display for DoorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DoorError::Held => write!(f, "another coordinator serves this door"),
            DoorError::NotASocket => write!(
                f,
                "something other than a socket is at the door's path, and is left as it is"
            ),
            DoorError::TooLong { bytes, longest } => write!(
                f,
                "the door's path is {bytes} bytes, and may be at most {longest} on this platform: \
                 a socket's path holds at most {} bytes, and the door's socket is bound first at \
                 its path with `{STAGED}` added",
                longest + STAGED.len()
            ),
            DoorError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DoorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DoorError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for DoorError {
    fn from(e: io::Error) -> DoorError {
        DoorError::Io(e)
    }
}

/// Why the command had no answer from the door.
#[derive(Debug)]
pub enum AskError {
    /// No coordinator answers at the door: nothing is at its path, a socket is there that no one
    /// answers, or it cannot be reached. Nothing was asked.
    NoCoordinator(io::Error),
    /// The coordinator took the request and closed without answering: it stopped, perhaps on a
    /// ledger it could not write. Whether a change it asked for was taken is for status to say.
    NoAnswer,
    /// The coordinator gave no answer in the time the command waits for one ([`answer_wait`]). It
    /// may take the request all the same, before or after: as for `NoAnswer`, status says.
    NoAnswerIn(Duration),
    /// The request could not be written, or the answer read: why. As for `NoAnswer`, status
    /// says whether a change was taken.
    Io(io::Error),
    /// The answer is not an answer this command reads.
    Unreadable(serde_json::Error),
}

impl fmt::Display for AskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AskError::NoCoordinator(e) => write!(f, "no coordinator answers at the door ({e})"),
            AskError::NoAnswer => write!(
                f,
                "the coordinator closed the door without answering; ask its status to see whether \
                 the request was taken"
            ),
            AskError::NoAnswerIn(wait) => write!(
                f,
                "no answer in {} s; ask its status to see whether the request was taken",
                wait.as_secs_f64()
            ),
            AskError::Io(e) => write!(
                f,
                "the door failed while asking ({e}); ask its status to see whether the request \
                 was taken"
            ),
            AskError::Unreadable(e) => write!(f, "the coordinator's answer is not read ({e})"),
        }
    }
}

impl std::error::Error for AskError {}

/// What the door's socket is first bound at, added to the door's path: a socket `s` inside the
/// new directory `DOOR.new`.
const STAGED: &str = ".new/s";

/// The longest door path, in bytes as written, that the coordinator serves: the longest path a
/// socket's address holds on this platform, less `STAGED`, since the socket is bound there
/// first. 101 on Linux and 97 on macOS. A relative path counts its own bytes: the address holds it
/// as written, and the directory it is taken from is not in it.
#[cfg(unix)]
pub const LONGEST_PATH: usize = {
    use std::mem::{offset_of, size_of};
    // The address's `sun_path`, less the zero that ends it, as the standard library requires.
    size_of::<libc::sockaddr_un>() - offset_of!(libc::sockaddr_un, sun_path) - 1 - STAGED.len()
};

#[cfg(unix)]
pub use unix::{Door, ask};

#[cfg(unix)]
pub(crate) use unix::serve;

#[cfg(unix)]
mod unix {
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::Duration;

    use mag_by::{DoorAnswer, DoorRefusal, DoorRequest};

    use super::{AskError, DoorError, LONGEST_PATH, REQUEST_LIMIT, REQUEST_WAIT, STAGED};
    use crate::member::say;

    /// The door, as the coordinator serves it: its socket, bound and of mode 0600, and its lock,
    /// held. Dropped, it removes its socket, if the socket at its path is still its own.
    pub struct Door {
        listener: UnixListener,
        path: PathBuf,
        /// The socket's file, by device and inode, as it was put at the path.
        file: (u64, u64),
        /// Held locked for as long as the door is served; unlocked as it is closed.
        _lock: File,
    }

    fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        PathBuf::from(name)
    }

    impl Door {
        /// Serves the door at `path`: takes its lock, binds its socket where no one else can
        /// reach it, makes it 0600, and puts it at `path` in place of a door left by a
        /// coordinator that stopped. A door another coordinator serves is refused, and so is
        /// anything at `path` that is not a socket, and before anything is made, a path longer
        /// than [`LONGEST_PATH`].
        pub fn open(path: &str) -> Result<Door, DoorError> {
            if path.len() > LONGEST_PATH {
                return Err(DoorError::TooLong {
                    bytes: path.len(),
                    longest: LONGEST_PATH,
                });
            }
            let path = PathBuf::from(path);
            let lock = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .open(with_suffix(&path, ".lock"))?;
            // SAFETY: flock(2) on a descriptor this function owns.
            if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
                let e = io::Error::last_os_error();
                return Err(if e.kind() == io::ErrorKind::WouldBlock {
                    DoorError::Held
                } else {
                    DoorError::Io(e)
                });
            }
            match fs::symlink_metadata(&path) {
                Ok(m) if !m.file_type().is_socket() => return Err(DoorError::NotASocket),
                // A socket that answers is a door served without its lock, such as by a
                // coordinator whose lock file was removed: it is not taken from it.
                Ok(_) if UnixStream::connect(&path).is_ok() => return Err(DoorError::Held),
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            // A new directory only this user can enter, the socket bound and made 0600 in it,
            // and only then moved to the door's path: no one else can reach it at any moment.
            // The lock is held, so a directory already there was left by a coordinator that
            // stopped while it opened its door.
            let bound = with_suffix(&path, STAGED);
            let staging = bound
                .parent()
                .expect("a path with `.new/s` added")
                .to_owned();
            if fs::symlink_metadata(&staging).is_ok() {
                match fs::remove_file(&bound) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
                    _ => fs::remove_dir(&staging)?,
                }
            }
            fs::DirBuilder::new().mode(0o700).create(&staging)?;
            let placed = (|| {
                let listener = UnixListener::bind(&bound)?;
                fs::set_permissions(&bound, fs::Permissions::from_mode(0o600))?;
                fs::rename(&bound, &path)?;
                let m = fs::symlink_metadata(&path)?;
                Ok::<_, io::Error>((listener, (m.dev(), m.ino())))
            })();
            let _ = fs::remove_file(&bound);
            fs::remove_dir(&staging)?;
            let (listener, file) = placed?;
            Ok(Door {
                listener,
                path,
                file,
                _lock: lock,
            })
        }

        /// Where it is.
        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Door {
        fn drop(&mut self) {
            if let Ok(m) = fs::symlink_metadata(&self.path)
                && (m.dev(), m.ino()) == self.file
            {
                let _ = fs::remove_file(&self.path);
            }
        }
    }

    /// Answers the door on threads of its own, each connection on one: reads its request, has
    /// `answer` answer it, and writes the answer. `answer` returns `None` when the coordinator
    /// has stopped without answering, and the connection is then closed with no answer.
    /// `written` is called once for each answer `answer` gave, once it is written to its
    /// connection or the connection failed, so that the coordinator can wait for it before it
    /// returns.
    pub(crate) fn serve<W, F>(door: &Door, name: String, written: W, answer: F) -> io::Result<()>
    where
        W: Fn() + Clone + Send + 'static,
        F: Fn(DoorRequest) -> Option<DoorAnswer> + Clone + Send + 'static,
    {
        let listener = door.listener.try_clone()?;
        thread::spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => {
                        let answer = answer.clone();
                        let written = written.clone();
                        let name = name.clone();
                        thread::spawn(move || {
                            if let Err(e) = answer_one(stream, answer, written) {
                                say(&name, format_args!("the door: a request failed ({e})"));
                            }
                        });
                    }
                    Err(e) => {
                        say(&name, format_args!("the door takes no connection ({e})"));
                        thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
        });
        Ok(())
    }

    /// Calls its function once it is dropped: an answer the coordinator gave is written, or its
    /// connection failed on the way.
    struct Written<W: Fn()>(W);

    impl<W: Fn()> Drop for Written<W> {
        fn drop(&mut self) {
            (self.0)()
        }
    }

    fn answer_one<F, W>(stream: UnixStream, answer: F, written: W) -> io::Result<()>
    where
        F: Fn(DoorRequest) -> Option<DoorAnswer>,
        W: Fn(),
    {
        let mut given = None;
        stream.set_read_timeout(Some(REQUEST_WAIT))?;
        let mut line = Vec::new();
        BufReader::new((&stream).take(REQUEST_LIMIT + 1)).read_until(b'\n', &mut line)?;
        let reply = if line.len() as u64 > REQUEST_LIMIT {
            Some(DoorAnswer::Refused {
                refusal: DoorRefusal::Unreadable {
                    error: format!("the request is longer than {REQUEST_LIMIT} bytes"),
                },
            })
        } else {
            match serde_json::from_slice::<DoorRequest>(&line) {
                Ok(request) => {
                    let reply = answer(request);
                    if reply.is_some() {
                        given = Some(Written(written));
                    }
                    reply
                }
                Err(e) => Some(DoorAnswer::Refused {
                    refusal: DoorRefusal::Unreadable {
                        error: e.to_string(),
                    },
                }),
            }
        };
        let Some(reply) = reply else {
            return Ok(());
        };
        let mut text = serde_json::to_vec(&reply).expect("an answer always serialises");
        text.push(b'\n');
        (&stream).write_all(&text)?;
        // The answer's end, then what the asker still sends, read and let go until it closes:
        // a socket closed with bytes of the request still unread, as after a request too long,
        // ends the asker's reading as reset, and the asker loses the answer it had.
        stream.shutdown(std::net::Shutdown::Write)?;
        drop(given);
        drain(&stream);
        Ok(())
    }

    /// Reads what `stream` still brings until its end, and lets it go: at most
    /// [`REQUEST_LIMIT`] bytes more, over at most [`REQUEST_WAIT`].
    fn drain(stream: &UnixStream) {
        let until = std::time::Instant::now() + REQUEST_WAIT;
        let mut left = REQUEST_LIMIT;
        let mut buffer = [0; 64 << 10];
        while left > 0 {
            let wait = until.saturating_duration_since(std::time::Instant::now());
            if wait.is_zero() || stream.set_read_timeout(Some(wait)).is_err() {
                return;
            }
            let most = buffer
                .len()
                .min(usize::try_from(left).unwrap_or(usize::MAX));
            match (&*stream).read(&mut buffer[..most]) {
                Ok(0) | Err(_) => return,
                Ok(n) => left -= n as u64,
            }
        }
    }

    /// Asks the coordinator at the door at `path`, and returns its answer. Fails at once when no
    /// coordinator answers there, and waits at most [`ANSWER_WAIT`](super::ANSWER_WAIT) for the
    /// answer, beyond the deadline of a take-back.
    pub fn ask(path: &str, request: &DoorRequest) -> Result<DoorAnswer, AskError> {
        ask_waiting(path, request, super::answer_wait(request))
    }

    /// [`ask`], waiting `wait` for the answer.
    pub(super) fn ask_waiting(
        path: &str,
        request: &DoorRequest,
        wait: Duration,
    ) -> Result<DoorAnswer, AskError> {
        let mut stream = UnixStream::connect(path).map_err(AskError::NoCoordinator)?;
        let mut line = serde_json::to_vec(request).expect("a request always serialises");
        line.push(b'\n');
        stream.write_all(&line).map_err(AskError::Io)?;
        stream
            .shutdown(std::net::Shutdown::Write)
            .map_err(AskError::Io)?;
        stream.set_read_timeout(Some(wait)).map_err(AskError::Io)?;
        let mut text = Vec::new();
        stream.read_to_end(&mut text).map_err(|e| match e.kind() {
            // The time set above, as Linux and macOS report it, and as others do.
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => AskError::NoAnswerIn(wait),
            _ => AskError::Io(e),
        })?;
        if text.is_empty() {
            return Err(AskError::NoAnswer);
        }
        serde_json::from_slice(&text).map_err(AskError::Unreadable)
    }
}

/// The command's exit status: answered, and the job placed, ended, the status given, or a device
/// taken back.
pub const ANSWERED: u8 = 0;
/// The command could not ask: its arguments, `MAG_START`, the start file, or the graph or stamp
/// file.
pub const CANNOT_ASK: u8 = 2;
/// The job was submitted, is in the pool and its ledger, and waits.
pub const WAITS: u8 = 3;
/// The door refused the request; nothing was written.
pub const REFUSED: u8 = 4;
/// No coordinator answered: none at the door, or it closed without answering, or gave no answer
/// in the time the command waits.
pub const NO_ANSWER: u8 = 5;

const USAGE: &str = "usage: mag-mar door submit GRAPH.json [--stamp STAMP.json] \
                     [--service] [--item INPUT FILE]... [--weight FILE]...\n       \
                     mag-mar door ask JOB --key KEY [--interactive] [--item INPUT FILE]...\n       \
                     mag-mar door answer JOB ITEM DIRECTORY\n       \
                     mag-mar door end JOB\n       mag-mar door status\n       \
                     mag-mar door result JOB DIRECTORY\n       \
                     mag-mar door take-back KIND SECONDS";

/// `mag-mar door`, with the arguments after `door`: asks the coordinator at the door of the start
/// file `MAG_START` names, prints its answer as JSON on standard output and a line for a person
/// on standard error, and returns the exit status.
///
/// `result JOB DIRECTORY` writes the results of a job that is done as files in DIRECTORY, which
/// the coordinator makes if it is not there, each `<part>-<item>`.
///
/// `submit --service` submits a service: it runs until it is ended, and items are asked of it.
/// `ask JOB --key KEY` asks it the items given with `--item`, as a submission gives them, under
/// KEY, which the asker chooses: asked again, the same items under the same key are answered with
/// the numbers they were given, and nothing is asked twice. `answer JOB ITEM DIRECTORY` writes the
/// results of one item, of a service or of any job, once all of them are in.
///
/// `take-back KIND SECONDS` takes a device back by need: KIND is a kind of device in JSON, as
/// `mag_by::DeviceKind` writes it and as status prints the kind the pool wants, `{}` for any
/// device; SECONDS is the deadline.
pub fn command(args: &[String]) -> u8 {
    let request = match request(args) {
        Ok(request) => request,
        Err(e) => {
            eprintln!("mag-mar door: {e}");
            return CANNOT_ASK;
        }
    };
    let start = match crate::member::read_start() {
        Ok(start) => start,
        Err(e) => {
            eprintln!("mag-mar door: {e}");
            return CANNOT_ASK;
        }
    };
    #[cfg(unix)]
    let answer = ask(&start.door, &request);
    #[cfg(not(unix))]
    let answer: Result<DoorAnswer, AskError> = Err(AskError::NoCoordinator(io::Error::new(
        io::ErrorKind::Unsupported,
        "the door is a Unix socket",
    )));
    let answer = match answer {
        Ok(answer) => answer,
        Err(e) => {
            eprintln!("mag-mar door: {}: {e}", start.door);
            return NO_ANSWER;
        }
    };
    let mut text = serde_json::to_string_pretty(&answer).expect("an answer always serialises");
    text.push('\n');
    print!("{text}");
    let (code, said) = match &answer {
        DoorAnswer::Submitted { arrangement, .. } => match answer.placed() {
            Some(true) => (ANSWERED, format!("`{}` is placed", arrangement.job)),
            _ => (WAITS, format!("`{}` waits", arrangement.job)),
        },
        DoorAnswer::Ended { .. } => (ANSWERED, "the job has ended".into()),
        DoorAnswer::Status {
            pool,
            asks,
            progress,
            measured,
        } => (
            ANSWERED,
            format!(
                "{} members, {} devices, {} jobs{}{}{}{}",
                pool.members.len(),
                pool.offers.len(),
                pool.jobs.len(),
                progress
                    .iter()
                    .map(|p| if let Some(failure) = &p.failed {
                        format!(
                            "; `{}` failed, {} of {} results in: {failure}",
                            p.job, p.results, p.of
                        )
                    } else if p.done() {
                        format!("; `{}` done", p.job)
                    } else {
                        format!("; `{}` {} of {} results in", p.job, p.results, p.of)
                    })
                    .collect::<String>(),
                // A job handed in with no data is placed, and runs nothing.
                pool.jobs
                    .iter()
                    .filter(|held| !progress.iter().any(|p| p.job == held.arrangement.job))
                    .map(|held| format!(
                        "; `{}` has no data and runs nothing",
                        held.arrangement.job
                    ))
                    .collect::<String>(),
                asks.as_ref().map(asked).unwrap_or_default(),
                // How far the loop's predictions are from what ran: a line each.
                measured
                    .iter()
                    .map(|m| format!(
                        "\n`{}` version {} on {}: {} s a step predicted, {} s measured over {} \
                         steps, {:+.1}%",
                        m.unit.name,
                        m.unit.version,
                        m.device,
                        m.predicted_seconds,
                        m.mean_seconds,
                        m.count,
                        100.0 * m.difference()
                    ))
                    .collect::<String>()
            ),
        ),
        DoorAnswer::Results { job, files } => (
            ANSWERED,
            format!("the {} results of `{job}` are written", files.len()),
        ),
        DoorAnswer::TakenBack {
            device,
            given_back: true,
            ..
        } => (ANSWERED, format!("{device} is given back")),
        DoorAnswer::TakenBack { device, .. } => (
            ANSWERED,
            format!(
                "{device} is taken back: its member did not say it gave it back before the \
                 deadline, and it is yours now"
            ),
        ),
        DoorAnswer::Asked {
            job,
            first,
            count,
            again,
        } => (
            ANSWERED,
            format!(
                "{count} items asked of `{job}`, numbered from {first}{}",
                if *again { ", asked before" } else { "" }
            ),
        ),
        DoorAnswer::Answered { job, item, files } => (
            ANSWERED,
            format!(
                "the {} results of item {item} of `{job}` written",
                files.len()
            ),
        ),
        DoorAnswer::Refused { refusal } => (REFUSED, format!("refused: {refusal}")),
    };
    eprintln!("mag-mar door: {said}");
    code
}

/// What the pool asks of its host, for a person: the kind of device it wants, as JSON, and the
/// members it would give back.
fn asked(asks: &Asks) -> String {
    let wants = match &asks.wants {
        Some(kind) => format!(
            "wants a device {}",
            serde_json::to_string(kind).expect("a kind always serialises")
        ),
        None => "wants no device".into(),
    };
    let back = if asks.gives_back.is_empty() {
        "would give back no member".into()
    } else {
        format!("would give back {}", asks.gives_back.join(", "))
    };
    format!("; {wants}; {back}")
}

/// The request the arguments ask, its files read.
fn request(args: &[String]) -> Result<DoorRequest, String> {
    let read = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    match args {
        [status] if status == "status" => Ok(DoorRequest::Status),
        [end, job] if end == "end" => Ok(DoorRequest::End { job: job.clone() }),
        [result, job, directory] if result == "result" => Ok(DoorRequest::Result {
            job: job.clone(),
            directory: absolute_directory(directory)?,
        }),
        [take, kind, seconds] if take == "take-back" => {
            let kind: DeviceKind = serde_json::from_str(kind)
                .map_err(|e| format!("{kind}: not a kind of device ({e})"))?;
            let deadline_seconds = seconds
                .parse::<f64>()
                .ok()
                .filter(|s| s.is_finite() && *s >= 0.0)
                .ok_or_else(|| format!("{seconds}: not a number of seconds, 0 or more"))?;
            Ok(DoorRequest::TakeBack(TakeBack::Need {
                kind,
                deadline_seconds,
            }))
        }
        [answer, job, item, directory] if answer == "answer" => Ok(DoorRequest::Answer {
            job: job.clone(),
            item: item
                .parse()
                .map_err(|_| format!("{item}: not an item's number"))?,
            directory: absolute_directory(directory)?,
        }),
        [ask, job, rest @ ..] if ask == "ask" => {
            let mut key = None;
            let mut interactive = false;
            let mut inputs: Vec<Items> = Vec::new();
            let mut rest = rest;
            while !rest.is_empty() {
                rest = match rest {
                    [flag, k, more @ ..] if flag == "--key" && key.is_none() => {
                        key = Some(k.clone());
                        more
                    }
                    [flag, more @ ..] if flag == "--interactive" && !interactive => {
                        interactive = true;
                        more
                    }
                    [flag, input, path, more @ ..] if flag == "--item" => {
                        add_item(&mut inputs, input, absolute(path)?);
                        more
                    }
                    _ => return Err(USAGE.into()),
                };
            }
            Ok(DoorRequest::Ask {
                job: job.clone(),
                key: key.ok_or_else(|| format!("an ask names its key: {USAGE}"))?,
                inputs,
                interactive,
            })
        }
        [submit, graph, rest @ ..] if submit == "submit" => {
            let mut stamp = None;
            let mut service = false;
            let mut inputs: Vec<Items> = Vec::new();
            let mut weights = Vec::new();
            let mut rest = rest;
            while !rest.is_empty() {
                rest = match rest {
                    [flag, more @ ..] if flag == "--service" && !service => {
                        service = true;
                        more
                    }
                    [flag, path, more @ ..] if flag == "--stamp" && stamp.is_none() => {
                        stamp = Some(
                            serde_json::from_str(&read(path)?)
                                .map_err(|e| format!("{path}: not a stamp ({e})"))?,
                        );
                        more
                    }
                    [flag, input, path, more @ ..] if flag == "--item" => {
                        add_item(&mut inputs, input, absolute(path)?);
                        more
                    }
                    [flag, path, more @ ..] if flag == "--weight" => {
                        weights.push(absolute(path)?);
                        more
                    }
                    _ => return Err(USAGE.into()),
                };
            }
            let graph = Graph::from_json(&read(graph)?).map_err(|e| format!("{graph}: {e}"))?;
            Ok(DoorRequest::Submit {
                graph,
                stamp: stamp.unwrap_or_default(),
                inputs,
                weights,
                service,
            })
        }
        _ => Err(USAGE.into()),
    }
}

/// Adds `file` to the items of `input` in `inputs`, in the order given.
fn add_item(inputs: &mut Vec<Items>, input: &str, file: String) {
    match inputs.iter_mut().find(|i| i.input == input) {
        Some(items) => items.files.push(file),
        None => inputs.push(Items {
            input: input.into(),
            files: vec![file],
        }),
    }
}

/// `directory` as the coordinator is to write in it: absolute, whether it is there or not.
fn absolute_directory(directory: &str) -> Result<String, String> {
    std::path::absolute(directory)
        .map_err(|e| format!("{directory}: {e}"))?
        .into_os_string()
        .into_string()
        .map_err(|d| format!("{}: not a path in UTF-8", d.display()))
}

/// `path` as the coordinator is to read it: absolute, since the coordinator does not run in this
/// command's directory, and with every link followed, so that a file not there is said here.
fn absolute(path: &str) -> Result<String, String> {
    let full = std::fs::canonicalize(path).map_err(|e| format!("{path}: {e}"))?;
    full.into_os_string()
        .into_string()
        .map_err(|full| format!("{}: not a path in UTF-8", full.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mag_by::Stamp;

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    /// The longest door path is the platform's, and a path one byte longer is refused before the
    /// coordinator makes anything, while one of exactly that length is served.
    #[cfg(unix)]
    #[test]
    fn a_door_path_longer_than_its_socket_can_be_bound_at_is_refused_and_nothing_made() {
        if cfg!(target_os = "linux") {
            assert_eq!(LONGEST_PATH, 101);
        }
        if cfg!(target_os = "macos") {
            assert_eq!(LONGEST_PATH, 97);
        }
        let dir = std::env::temp_dir().join(format!("mag-mar-door-length-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = format!("{}/", dir.to_str().unwrap());
        let of = |bytes: usize| {
            let rest = bytes
                .checked_sub(prefix.len())
                .filter(|&n| n > 0)
                .expect("a temporary directory short enough to put a door in");
            format!("{prefix}{}", "d".repeat(rest))
        };
        let long = of(LONGEST_PATH + 1);
        match Door::open(&long) {
            Err(e @ DoorError::TooLong { bytes, longest }) => {
                assert_eq!((bytes, longest), (LONGEST_PATH + 1, LONGEST_PATH));
                let said = e.to_string();
                assert!(
                    said.contains(&format!("is {} bytes", LONGEST_PATH + 1))
                        && said.contains(&format!("at most {LONGEST_PATH} on this platform"))
                        && said.contains(&format!("holds at most {} bytes", LONGEST_PATH + 6))
                        && said.contains("`.new/s`"),
                    "{said}"
                );
            }
            other => panic!("{:?}", other.map(|d| d.path().to_owned())),
        }
        // No lock, no directory to bind in, no socket.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        // Exactly the longest: served, a socket at the path that answers.
        let longest = of(LONGEST_PATH);
        let door = Door::open(&longest).unwrap();
        assert!(std::os::unix::net::UnixStream::connect(&longest).is_ok());
        drop(door);
        assert!(!std::path::Path::new(&longest).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A coordinator that takes a request and gives no answer in the time waited for one: the
    /// command says so, and how long it waited, not what the system calls a read that ran out.
    #[cfg(unix)]
    #[test]
    fn a_door_that_gives_no_answer_in_time_is_said_as_that() {
        let dir = std::env::temp_dir().join(format!("mag-mar-door-silent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s");
        // Bound and never answered: a request goes into its queue.
        let _silent = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let wait = Duration::from_millis(250);
        let path = path.to_str().unwrap();
        let unanswered = unix::ask_waiting(path, &DoorRequest::Status, wait).unwrap_err();
        assert!(
            matches!(unanswered, AskError::NoAnswerIn(w) if w == wait),
            "{unanswered:?}"
        );
        assert_eq!(
            unanswered.to_string(),
            "no answer in 0.25 s; ask its status to see whether the request was taken"
        );
        assert_eq!(
            AskError::NoAnswerIn(ANSWER_WAIT).to_string(),
            "no answer in 60 s; ask its status to see whether the request was taken"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_command_waits_for_a_take_backs_answer_beyond_its_deadline() {
        assert_eq!(answer_wait(&DoorRequest::Status), ANSWER_WAIT);
        let back = |deadline_seconds| {
            DoorRequest::TakeBack(TakeBack::Need {
                kind: DeviceKind::default(),
                deadline_seconds,
            })
        };
        assert_eq!(
            answer_wait(&back(120.5)),
            ANSWER_WAIT + Duration::from_secs_f64(120.5)
        );
        assert_eq!(answer_wait(&back(1e300)), Duration::MAX);
    }

    #[test]
    fn the_arguments_name_one_request_and_anything_else_is_its_usage() {
        assert_eq!(request(&args(&["status"])), Ok(DoorRequest::Status));
        assert_eq!(
            request(&args(&["end", "tally"])),
            Ok(DoorRequest::End {
                job: "tally".into()
            })
        );
        assert_eq!(
            request(&args(&["take-back", r#"{"backend":"cuda"}"#, "30"])),
            Ok(DoorRequest::TakeBack(TakeBack::Need {
                kind: DeviceKind {
                    backend: Some(mag_by::Backend::Cuda),
                    ..DeviceKind::default()
                },
                deadline_seconds: 30.0
            }))
        );
        assert_eq!(
            request(&args(&["take-back", "{}", "0.5"])),
            Ok(DoorRequest::TakeBack(TakeBack::Need {
                kind: DeviceKind::default(),
                deadline_seconds: 0.5
            }))
        );
        for (kind, seconds, says) in [
            ("cuda", "30", "not a kind of device"),
            (r#"{"cores":8}"#, "30", "not a kind of device"),
            ("{}", "-1", "not a number of seconds"),
            ("{}", "inf", "not a number of seconds"),
            ("{}", "NaN", "not a number of seconds"),
            ("{}", "soon", "not a number of seconds"),
        ] {
            let refused = request(&args(&["take-back", kind, seconds])).unwrap_err();
            assert!(refused.contains(says), "{kind} {seconds}: {refused}");
        }
        for bad in [
            &[][..],
            &["take-back", "{}"],
            &["take-back", "{}", "1", "2"],
            &["status", "now"],
            &["end"],
            &["end", "a", "b"],
            &["submit"],
            &["stop"],
        ] {
            assert_eq!(request(&args(bad)), Err(USAGE.into()), "{bad:?}");
        }
        let graph = concat!(env!("CARGO_MANIFEST_DIR"), "/../mag-by/graphs/example.json");
        match request(&args(&["submit", graph])) {
            Ok(DoorRequest::Submit {
                graph,
                stamp,
                inputs,
                weights,
                service: false,
            }) => {
                assert_eq!(graph.job.name, "label-frames");
                assert_eq!(stamp, Stamp::default());
                assert!(inputs.is_empty() && weights.is_empty());
            }
            other => panic!("{other:?}"),
        }
        // Items in order, by input, and weights, each made absolute with its links followed.
        let dir = std::env::temp_dir().join(format!("mag-mar-door-args-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["a", "b", "c", "w"] {
            std::fs::write(dir.join(f), f).unwrap();
        }
        let file = |f: &str| {
            std::fs::canonicalize(dir.join(f))
                .unwrap()
                .to_str()
                .unwrap()
                .to_string()
        };
        // Absolute, not yet canonical: `dir/./f`.
        let in_dir = |f: &str| dir.join(".").join(f).to_str().unwrap().to_string();
        std::fs::write(dir.join("stamp.json"), "{}").unwrap();
        let stamp = dir.join("stamp.json");
        let stamp = stamp.to_str().unwrap();
        let words = [
            "submit",
            graph,
            "--item",
            "frames",
            &in_dir("a"),
            "--weight",
            &in_dir("w"),
            "--item",
            "labels",
            &in_dir("c"),
            "--item",
            "frames",
            &in_dir("b"),
        ];
        match request(&args(&words)) {
            Ok(DoorRequest::Submit {
                inputs, weights, ..
            }) => {
                assert_eq!(
                    inputs,
                    [
                        Items {
                            input: "frames".into(),
                            files: vec![file("a"), file("b")],
                        },
                        Items {
                            input: "labels".into(),
                            files: vec![file("c")],
                        },
                    ]
                );
                assert_eq!(weights, [file("w")]);
            }
            other => panic!("{other:?}"),
        }
        let missing = dir.join("missing");
        let refused = request(&args(&[
            "submit",
            graph,
            "--weight",
            missing.to_str().unwrap(),
        ]))
        .unwrap_err();
        assert!(refused.starts_with(missing.to_str().unwrap()), "{refused}");
        // Relative to this command's directory, which the tests run in: made absolute.
        match request(&args(&["submit", graph, "--weight", "Cargo.toml"])) {
            Ok(DoorRequest::Submit { weights, .. }) => assert_eq!(
                weights,
                [concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")]
            ),
            other => panic!("{other:?}"),
        }
        for bad in [
            &["submit", graph, "--item", "frames"][..],
            &["submit", graph, "--weight"],
            &["submit", graph, "--stamp", stamp, "--stamp", stamp],
        ] {
            assert_eq!(request(&args(bad)), Err(USAGE.into()), "{bad:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            request(&args(&["submit", graph, "--stamp"])),
            Err(USAGE.into())
        );
        assert_eq!(
            request(&args(&["submit", graph, "--ceiling", graph])),
            Err(USAGE.into())
        );
        // A stamp file must be a stamp.
        let refused = request(&args(&["submit", graph, "--stamp", graph])).unwrap_err();
        assert!(refused.contains("not a stamp"), "{refused}");
    }
}
