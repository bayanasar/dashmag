//! The member program: what each member of a pool runs, from its start file to the end of its
//! lease.
//!
//! [`run`] is the program, and the crate's binary calls it:
//!
//! 1. The host starts it with `MAG_START` naming a start file ([`read_start`]). It loads the
//!    member's credentials from the files the start file names (`Credentials::from_start`).
//! 2. It binds the start file's `listen` address, where other members are to dial it; with none,
//!    it only dials, as a member behind address translation does.
//! 3. Unless it is the coordinator, it dials the coordinator and opens a control channel, for no
//!    job (`mag_by::CONTROL`), and joins: `mag_by::Control::Join`, with itself as its start file
//!    describes it, what each of its devices offers, the port it answers at, if it answers, and
//!    what its runners run, none for a program just started, and the rate its fetches keep blobs
//!    at; the coordinator announces it at the address the channel came from. Before its first
//!    join, once a program, the control channel open, it times one probe of [`PROBE_BYTES`]
//!    bytes the coordinator makes, on a probe channel of its own (`mag_by::PROBE`,
//!    `mag_by::Fetch::Probe`), and its join states that rate: the rate stands until its own
//!    fetches have kept as many bytes, and from then theirs. A probe that fails, or takes longer
//!    than [`PROBE_WITHIN`], it says, and joins stating none until its fetches have kept blobs. It
//!    measures the link to the coordinator, not to the member a weight will come from: one figure
//!    for every link. A join again does not probe again, and the coordinator probes nothing of its
//!    own. While joined, after a round of fetches that kept blobs, it says that rate
//!    (`mag_by::Control::FetchRate`) when it is its first or has moved by more than
//!    [`RESTATE_FACTOR`] from the one it last said, and joins again stating the one it last said.
//!    The coordinator says
//!    `mag_by::Control::Joined` once the join is in its ledger. While the coordinator cannot be
//!    reached it dials again, after [`REDIAL_FIRST`] and then twice as long each time, up to
//!    [`REDIAL`]; the host tells the coordinator nothing, so the join is this member's to make.
//! 4. **It joins again.** When the control channel ends and the member is not leaving, as when
//!    the coordinator stops or the network between them fails, it runs on, and dials the
//!    coordinator again the same way and joins again, offering the devices it still holds. A
//!    coordinator that comes back, or another that takes up its ledger, takes it back in with
//!    them. A join the coordinator refuses for good, closing the channel without `Joined`, it
//!    does not make again: it stays out of the pool until its lease ends.
//! 5. When the coordinator tells it to give a device back (`mag_by::Control::GiveBack`), the
//!    host having taken a device back by need at the door, it stops its parts on that device at
//!    their next step boundary, stops offering it, and says it has (`mag_by::Control::GaveBack`).
//!    It keeps
//!    its other devices and its lease: a member whose last device is taken stays a member with
//!    none until the host ends its lease, which is the host's to do by name.
//! 6. The coordinator tells it what is placed on it after each join, even if nothing is, and
//!    whenever that changes (`mag_by::Control::Placed`): each job with a part on its devices, and
//!    the members that hold that job's other parts, where they answer and the certificate each
//!    joined on. So a member that joins again keeps nothing of a job ended while it was away. A
//!    channel another member opens to it for a job is taken only as that says
//!    ([`crate::placed`]), and on it the other member fetches blobs or sends what an edge
//!    carries, each only as that allows. What it was told stands while the coordinator cannot be
//!    reached.
//!    After each join it is told the blobs kept above its trust (`mag_by::Control::Drop`): those
//!    its store holds, fetched when its trust was higher, it says it held
//!    (`mag_by::Control::Dropped`) and removes.
//! 7. It runs the parts placed on it (the `work` module), one item at a time, through the items
//!    the coordinator says are pending, and says each step's time (`mag_by::Control::Stepped`),
//!    keeping each until the coordinator says it is recorded (`mag_by::Control::Recorded`): those
//!    it could not say, or was not told are recorded, it says again when it joins again.
//!    When what it is told of a job changes, its parts there stop at their step boundary and run
//!    again on the items pending then. The runner of a copy of a part whose copies share the
//!    items pulls batches of them instead (`mag_by::Control::Pull`, `mag_by::Control::Given`); a
//!    pull not answered on a channel that ended it makes again after the next join.
//! 8. On notice, SIGTERM from the host ([`Notice`]), it stops its parts at their step boundary,
//!    says `mag_by::Control::Leave`, closes its
//!    way of the control channel, and waits for the coordinator to close the other way, the sign
//!    that the leaving is recorded. Then it returns, and the program exits 0. It dials no more.
//!
//! The member the start file names as coordinator dials no one: it runs the coordinator
//! ([`crate::coordinator`]), which takes the other members' joins and leaves into the pool and its
//! ledger, until its own notice.
//!
//! The member's `give_back_seconds` bound step 8 whatever any peer does. The notice sets a
//! deadline on a thread of its own, at a tenth of them before their end and never more than 1 s
//! before it ([`deadline`]), and at that deadline the process exits 0, wherever [`run`] is
//! waiting: on a coordinator that stopped answering, on a dial, on anything. A link's keepalive
//! cannot promise this, since TCP does not probe while data is unacknowledged.
//!
//! Not built yet: giving back with the parts' state, reporting what it measured while the
//! coordinator was gone, and stopping its parts once it has been cut off from the coordinator for
//! as long as the coordinator keeps its devices for it.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::io;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Backend, CONTROL, Control, DeviceId, Offer, Start, StartFileError, Tolerance};

use crate::TlsReceiver;
use crate::unit::Registry;
use crate::{Channel, Credentials, Link, LinkError, Receiver, Sender, TlsChannel, TlsLink};

/// The environment variable that names a member's start file.
pub const MAG_START: &str = "MAG_START";

/// How long a member waits before it dials the coordinator again, after its control channel
/// ended or a dial failed. Each dial that fails doubles it, up to [`REDIAL`].
pub const REDIAL_FIRST: Duration = Duration::from_millis(250);

/// The longest a member waits between two dials to the coordinator: so that it comes back soon
/// after the coordinator does, well within the grace the coordinator gives it
/// ([`crate::coordinator::grace`]).
pub const REDIAL: Duration = Duration::from_secs(2);

/// The bytes of the probe a member's program times from the coordinator once, before its first
/// join (`mag_by::Fetch::Probe`): 8 MB, 8,000,000 bytes. Its rate is the one the program states
/// until its own fetches have kept as many bytes.
///
/// As agreed with the pool's designer: an ask costs about 48 ms besides its bytes, so a probe of
/// 8 MB on a link of 15 MB/s measures 13.8 MB/s, 8.3% below the link's rate, and the first join
/// waits for it, 0.58 s more on a direct link and about 2.9 s more through a relay of 2.8 MB/s. A
/// smaller probe measures the ask more than the link; a larger one holds the first join longer.
pub const PROBE_BYTES: u64 = 8_000_000;

/// The longest a member's program waits for its probe, from dialling its channel to the last of
/// its bytes read, before it joins stating no rate: 30 s, ten times what 8 MB takes through a
/// relay of 2.8 MB/s, so that only a link below 0.27 MB/s, or a coordinator that does not answer,
/// goes without. The coordinator holds a probe channel on which nothing is asked as long.
pub const PROBE_WITHIN: Duration = Duration::from_secs(30);

/// How far the rate a member's fetches keep blobs at may move from the one it last said, as a
/// ratio either way, before it says it again while joined (`mag_by::Control::FetchRate`): 2.
///
/// The pool gives a fetch's seconds at a stated rate a band of 100% (`mag_mortar::ESTIMATE_BAND`):
/// the true seconds anywhere from none to twice those at the rate said. A rate that has halved
/// since it was said puts the true seconds at the band's edge, and one that fell further, past
/// it; one that rose leaves them inside it, the move priced too dear. So up to a factor of 2 the
/// band already covers a stale rate, and a smaller factor would write reports for errors the
/// pool takes as possible; a greater one would leave a fetch slower than the band allows. Moved
/// by more than 2 the other way, the member says it too, so that moves to it are not priced
/// dearer than they are. The rate is the tally of every round since the program started, so the
/// noise of one round moves it little once there are a few.
pub const RESTATE_FACTOR: f64 = 2.0;

/// The rate a member says, if it has one to say: `now`, its fetches' rate, when it has said none
/// (`said`), or when `now` is more than [`RESTATE_FACTOR`] times the one it said, or less than
/// that one over [`RESTATE_FACTOR`].
pub fn restated(said: Option<f64>, now: Option<f64>) -> Option<f64> {
    let now = now?;
    match said {
        Some(said) if now <= said * RESTATE_FACTOR && now * RESTATE_FACTOR >= said => None,
        _ => Some(now),
    }
}

/// The rate a join states: `now`, the rate of the member's fetches
/// ([`crate::fetch::Fetched::rate`]: its probe's until its rounds have kept as many bytes), if it
/// has moved by more than [`RESTATE_FACTOR`] from `said`, the one the program last said, or it
/// said none; and `said` otherwise, so that a member that joins again as the pool holds it writes
/// no join.
fn joins_at(said: Option<f64>, now: Option<f64>) -> Option<f64> {
    restated(said, now).or(said)
}

/// Says the rate the member's fetches keep blobs at on its control channel, `sending`, if it has
/// one to say ([`restated`]): the rate it last said, `said`, becomes it once it is said.
fn say_rate<S: Sender>(name: &str, said: &mut Option<f64>, now: Option<f64>, sending: &mut S) {
    let Some(rate) = restated(*said, now) else {
        return;
    };
    match sending.send_word(&Control::FetchRate {
        bytes_per_second: rate,
    }) {
        Ok(()) => {
            *said = Some(rate);
            say(
                name,
                format_args!("says it fetches at {rate} bytes a second"),
            );
        }
        Err(e) => say(
            name,
            format_args!("its fetch rate was not said ({e}): it states it at its next join"),
        ),
    }
}

/// When, after its notice, a member with `give_back` to give its devices back ends itself: a
/// tenth of `give_back` before its end, and never more than 1 s before it, so that the process
/// has ended by `give_back`.
pub fn deadline(give_back: Duration) -> Duration {
    give_back - (give_back / 10).min(Duration::from_secs(1))
}

/// How a member's lease ended, when [`run`] returns before its deadline.
#[derive(Debug)]
pub enum Ended {
    /// It said it leaves, and the coordinator closed the control channel: the leaving is
    /// recorded.
    Left,
    /// It tried to say it leaves, and the control channel failed: why. Its devices are given back
    /// all the same.
    Unheard(LinkError),
    /// The notice came while it had no control channel: before it joined, or after the channel
    /// ended. There was no one to tell.
    Alone,
    /// It is the coordinator: it took the members' joins and leaves into the pool and its ledger
    /// until its notice, and then recorded its own devices' leave.
    Coordinator,
}

/// Why a member could not start.
#[derive(Debug)]
pub enum MemberError {
    /// `MAG_START` is not set, or is not Unicode.
    NoStart,
    /// The start file could not be read: its path, and why.
    Read { path: String, error: io::Error },
    /// The start file was refused: its path, and why.
    Start { path: String, error: StartFileError },
    /// The member is not in its start file's pool, which a start file read from its file never
    /// allows.
    NotInPool(String),
    /// The member's `give_back_seconds` are not a time it can wait: not finite or below 0, which
    /// a start file read from its file never allows, or 2^64 s or more, which it does.
    GiveBack(f64),
    /// The coordinator is a peer with no address, which a start file read from its file never
    /// allows.
    NoCoordinatorAddress(String),
    /// The member's credentials, or binding its `listen` address.
    Link(LinkError),
    /// The coordinator could not begin its ledger at the start file's `ledger`: the path, and
    /// why. A file that comes there meanwhile is refused, not overwritten.
    Ledger { path: String, error: io::Error },
    /// The coordinator did not take up the ledger at the start file's `ledger`, left by one that
    /// stopped: the path, and why. It is left as it is.
    TakeUp {
        path: String,
        error: crate::coordinator::TakeUpError,
    },
    /// The coordinator could not write a line of its ledger, and stopped: the path, and why.
    /// Nothing after the last line written was acknowledged.
    LedgerUnwritten { path: String, error: io::Error },
    /// The member could not make its store of blobs in the start file's state directory: the
    /// path, and why.
    Store { path: String, error: io::Error },
    /// The coordinator could not serve its door at the start file's `door`: the path, and why.
    /// Another coordinator serving it is one reason.
    Door {
        path: String,
        error: crate::door::DoorError,
    },
    /// A member built for a backend does not run on the devices its start file lists for it.
    Device(DeviceError),
}

/// Why a member built for a backend (`flex`, `cuda`, `rocm` or `mlx`) does not run on the devices
/// its start file lists for it, at most one, of that backend ([`offers`]). A build without one
/// takes what is listed.
#[derive(Debug)]
pub enum DeviceError {
    /// More than one device is listed for the member: they, and the build's backend.
    Several {
        devices: Vec<DeviceId>,
        build: Backend,
    },
    /// The device listed is of another backend than the build's: it, its backend and the build's.
    Backend {
        device: DeviceId,
        backend: Backend,
        build: Backend,
    },
    /// The backend refused the device, choosing it or making a tensor on it: the device, and the
    /// backend's reason.
    Refused { device: DeviceId, why: String },
    /// The device runs f32 products in TF32, and is listed with tolerances TF32 does not meet,
    /// `exact` or `f32`: the device, those tolerances, and the build's backend.
    Tf32 {
        device: DeviceId,
        tolerances: Vec<Tolerance>,
        build: Backend,
    },
}

/// A tolerance's name, as the pool file writes it.
fn tolerance_name(tolerance: Tolerance) -> &'static str {
    match tolerance {
        Tolerance::Exact => "exact",
        Tolerance::F32 => "f32",
        Tolerance::Bf16 => "bf16",
        Tolerance::Int8 => "int8",
    }
}

/// A backend's name, as the pool file writes it.
fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "cuda",
        Backend::Rocm => "rocm",
        Backend::Mlx => "mlx",
        Backend::Flex => "flex",
    }
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::Several { devices, build } => {
                let names: Vec<String> = devices.iter().map(ToString::to_string).collect();
                write!(
                    f,
                    "{} devices are listed for this member ({}): built for {}, it runs on one \
                     device, so each other device of the machine is a member of its own: a CPU \
                     a member built with flex, a second card a member that sees its own card by \
                     CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES",
                    devices.len(),
                    names.join(", "),
                    backend_name(*build)
                )
            }
            DeviceError::Backend {
                device,
                backend,
                build,
            } => write!(
                f,
                "{device} is listed as a {} device, and this member is built for {}: its parts \
                 would run on {1}, while the pool placed them by that device's tolerances and \
                 memory",
                backend_name(*backend),
                backend_name(*build)
            ),
            DeviceError::Refused { device, why } => {
                write!(f, "{device} is refused by its backend: {why}")
            }
            DeviceError::Tf32 {
                device,
                tolerances,
                build,
            } => {
                let names: Vec<&str> = tolerances.iter().map(|&t| tolerance_name(t)).collect();
                write!(
                    f,
                    "{device} runs f32 products in TF32, and is listed with {}, which TF32 does \
                     not meet: list neither for it, or start the member {}",
                    names.join(" and "),
                    match build {
                        Backend::Mlx => "with MLX_ENABLE_TF32=0",
                        _ => "with CUBECL_CUDA_TF32=0, under dash-mag's patch of cubecl-cuda",
                    }
                )
            }
        }
    }
}

impl std::error::Error for DeviceError {}

impl fmt::Display for MemberError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemberError::NoStart => write!(f, "{MAG_START} must name a start file"),
            MemberError::Read { path, error } => write!(f, "{path}: {error}"),
            MemberError::Start { path, error } => write!(f, "{path}: {error}"),
            MemberError::NotInPool(name) => {
                write!(f, "`{name}` is not a member of its start file's pool")
            }
            MemberError::GiveBack(s) => write!(
                f,
                "`give_back_seconds` is {s}; it must be finite, not below 0 and below 2^64"
            ),
            MemberError::NoCoordinatorAddress(name) => {
                write!(f, "the coordinator `{name}` has no address to dial")
            }
            MemberError::Link(e) => write!(f, "{e}"),
            MemberError::Ledger { path, error } => {
                write!(f, "the ledger {path} cannot be begun ({error})")
            }
            MemberError::TakeUp { path, error } => write!(
                f,
                "the ledger {path} is not taken up, and is left as it is: {error}"
            ),
            MemberError::LedgerUnwritten { path, error } => write!(
                f,
                "a line of the ledger {path} was not written ({error}): the coordinator stops, \
                 and nothing after its last line was acknowledged"
            ),
            MemberError::Door { path, error } => {
                write!(f, "the door {path} cannot be served: {error}")
            }
            MemberError::Store { path, error } => {
                write!(
                    f,
                    "the store of blobs {path} cannot be made or read: {error}"
                )
            }
            MemberError::Device(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MemberError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MemberError::Read { error, .. } => Some(error),
            MemberError::Start { error, .. } => Some(error),
            MemberError::Link(e) => Some(e),
            MemberError::Ledger { error, .. } | MemberError::LedgerUnwritten { error, .. } => {
                Some(error)
            }
            MemberError::Door { error, .. } => Some(error),
            MemberError::TakeUp { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// The start file `MAG_START` names, read and checked.
pub fn read_start() -> Result<Start, MemberError> {
    let path = std::env::var(MAG_START).map_err(|_| MemberError::NoStart)?;
    let text = std::fs::read_to_string(&path).map_err(|error| MemberError::Read {
        path: path.clone(),
        error,
    })?;
    Start::from_json(&text).map_err(|error| MemberError::Start { path, error })
}

/// What the start file's pool says this member's devices offer: the offers it joins with, as it
/// starts and before it touches a device.
///
/// A build without a backend feature offers every device listed for the member. A build with one
/// (`flex`, `cuda`, `rocm` or `mlx`) runs on one device, and offers at most one: a second device
/// listed, or a device of another backend, is refused ([`DeviceError`]). It chooses the device by
/// its index (`dash_mag::use_device`), so that the index in the start file is the card it runs
/// on among those the process sees (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`), and makes one
/// tensor on it, refused here where the backend refuses the device, as CUDA does a card that would
/// run f32 products in TF32 while `CUBECL_CUDA_TF32` is unset (`0` keeps them IEEE; `1` runs them
/// in TF32, which no check here refuses, so a member listed with `f32` must not be started so).
/// The offer then offers no more memory than the backend reports of the
/// device (`dash_mag::device_memory`), where it reports any: on CUDA and ROCm the card's total
/// memory, on MLX Metal's recommended working set.
pub fn offers(start: &Start) -> Result<Vec<Offer>, MemberError> {
    let mine = |o: &&Offer| o.device.member == start.member;
    let offers = start.pool.offers.iter().filter(mine).cloned().collect();
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    let offers = crate::dash::take(offers).map_err(MemberError::Device)?;
    Ok(offers)
}

/// The host's notice that a member's lease ends: SIGTERM.
pub struct Notice {
    #[cfg(unix)]
    pipe: std::fs::File,
}

impl Notice {
    /// Takes SIGTERM as the notice from now on, in place of its default, which ends the process
    /// at once. Made once, as the program starts; a second call fails. Unix only.
    pub fn sigterm() -> io::Result<Notice> {
        #[cfg(unix)]
        {
            Ok(Notice {
                pipe: signal::sigterm()?,
            })
        }
        #[cfg(not(unix))]
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "SIGTERM is a Unix signal",
        ))
    }

    /// Waits for the notice, and returns when it was seen. A notice that came before is seen at
    /// once.
    pub(crate) fn wait(self) -> Instant {
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut pipe = self.pipe;
            let mut byte = [0];
            loop {
                match pipe.read(&mut byte) {
                    Ok(1) => return Instant::now(),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    // The pipe's writing end is never closed: no notice can come.
                    _ => break,
                }
            }
        }
        loop {
            thread::park();
        }
    }
}

#[cfg(unix)]
mod signal {
    //! SIGTERM, written as one byte to a pipe by its handler, which does nothing else: writing to
    //! a pipe is safe in a signal handler, and a thread reads the byte at its leisure.

    use std::io;
    use std::os::fd::FromRawFd;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// The pipe's writing end, once SIGTERM is taken.
    static WRITE: AtomicI32 = AtomicI32::new(-1);

    extern "C" fn on_term(_: libc::c_int) {
        let fd = WRITE.load(Ordering::Relaxed);
        if fd >= 0 {
            // SAFETY: write(2) is async-signal-safe; the buffer is one byte that lives in this
            // frame. A full pipe (non-blocking) or any failure is ignored: a byte is there
            // already. errno is not restored; nothing reads it across a SIGTERM.
            unsafe {
                libc::write(fd, [1u8].as_ptr().cast(), 1);
            }
        }
    }

    fn check(r: libc::c_int) -> io::Result<libc::c_int> {
        if r < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(r)
        }
    }

    pub(super) fn sigterm() -> io::Result<std::fs::File> {
        let mut fds = [-1; 2];
        // SAFETY: `fds` has room for the two descriptors pipe(2) writes.
        check(unsafe { libc::pipe(fds.as_mut_ptr()) })?;
        let [read, write] = fds;
        // SAFETY: fcntl(2) on two descriptors this function owns.
        unsafe {
            for fd in fds {
                check(libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC))?;
            }
            let flags = check(libc::fcntl(write, libc::F_GETFL))?;
            check(libc::fcntl(write, libc::F_SETFL, flags | libc::O_NONBLOCK))?;
        }
        // SAFETY: `read` is a new descriptor that nothing else owns.
        let reading = unsafe { std::fs::File::from_raw_fd(read) };
        if WRITE
            .compare_exchange(-1, write, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            // SAFETY: `write` is this call's own, and not published.
            unsafe { libc::close(write) };
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "SIGTERM is taken already",
            ));
        }
        // SAFETY: a zeroed sigaction is a valid one; the handler only loads an atomic and writes
        // to a pipe.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_term as extern "C" fn(libc::c_int) as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            check(libc::sigaction(
                libc::SIGTERM,
                &action,
                std::ptr::null_mut(),
            ))?;
        }
        Ok(reading)
    }
}

/// What the member's one waiting thread is told.
enum Event {
    /// The notice. Its deadline is the notice's own thread's.
    Notice,
    /// A control channel to the coordinator, open.
    Dialled(Box<TlsChannel>),
    /// A word from the coordinator.
    Heard(Control),
    /// The control channel ended, as its receiving half found it.
    Ended(LinkError),
    /// A step a part here ran, to be said to the coordinator.
    Stepped(Control),
    /// A round of its fetches kept blobs: its rate may have moved.
    Fetched,
    /// It has heard nothing from the coordinator for half its grace: its runners' stops are
    /// raised ([`crate::alive::Heard`]).
    Silent,
}

/// Names a file that, while it is there, holds each step a runner begins before its unit steps:
/// for the tests, which so make a step longer than a member's grace. Read once.
pub const HOLD_STEP: &str = "MAG_MAR_HOLD_STEP";

/// The blob of the batch the learner `part` of `job` on `me` was given, `items` results, as
/// `placed` names it a reader of: the one blob for the job read by `me` that is no item of its
/// inputs, no weight of its parts, no version of a weight told (`versions`) and no batch found
/// before (`batches`), of the bytes `items` results of the `take` edge are; found, it is added to
/// `batches`. None for a part that is no learner, or if no blob, or more than one, is so: no word
/// names the batch's hash, which the coordinator writes into its store as it gives it
/// ([`crate::rollouts`]).
fn batch_of(
    placed: &crate::placed::Placed,
    (me, job, part): (&str, &str, &str),
    (items, versions, batches): (u64, &crate::rollouts::Versions, &mut BTreeSet<String>),
) -> Option<String> {
    let work = placed.work(job)?;
    let graph = &work.graph;
    let shape = crate::rollouts::Shape::of(graph)?;
    if graph.parts[shape.learner].name != part {
        return None;
    }
    let bytes = items * graph.edges[shape.take].bytes;
    let mut known: BTreeSet<String> = versions.hashes(job);
    known.extend(work.items.iter().flat_map(|i| i.items.iter().cloned()));
    known.extend(
        graph
            .parts
            .iter()
            .flat_map(|p| p.weights.iter().map(|w| w.hash.clone())),
    );
    let mut found = (placed.blobs.iter())
        .filter(|b| b.job == job && b.reader == me && b.bytes == bytes)
        .filter(|b| !known.contains(&b.hash) && !batches.contains(&b.hash))
        .map(|b| b.hash.clone());
    let hash = found.next()?;
    if found.next().is_some() {
        return None;
    }
    batches.insert(hash.clone());
    Some(hash)
}

pub(crate) fn say(member: &str, what: impl fmt::Display) {
    eprintln!("mag-mar {member}: {what}");
}

/// Waits for the notice on a thread of its own, calls `tell` when it comes, and at the
/// [`deadline`] it sets ends the process with status 0, whatever any other thread waits on: so
/// the process ends by `give_back`.
pub(crate) fn give_back_by(
    notice: Notice,
    give_back: Duration,
    name: String,
    tell: impl FnOnce() + Send + 'static,
) {
    thread::spawn(move || {
        let at = notice.wait();
        tell();
        let end = at + deadline(give_back);
        thread::sleep(end.saturating_duration_since(Instant::now()));
        say(
            &name,
            format_args!(
                "gives its devices back at its deadline, {:.2} s after the notice, without \
                 waiting longer for any peer",
                at.elapsed().as_secs_f64()
            ),
        );
        std::process::exit(0);
    });
}

/// The wait before the next dial, after one of `wait` that failed: twice as long, up to
/// [`REDIAL`].
fn longer(wait: Duration) -> Duration {
    (wait * 2).min(REDIAL)
}

/// Dials the coordinator on a thread of its own until a control channel opens, after `wait`.
/// After each dial that fails it waits twice as long as before, up to [`REDIAL`], or
/// [`REDIAL_FIRST`] after a first dial made at once. With `probe`, the program's first dial, it
/// then times the probe ([`crate::fetch::probe`]) into `probe`, before it hands the channel on to
/// be joined on; a dial again probes nothing.
fn dial(
    link: Arc<TlsLink>,
    member: String,
    coordinator: String,
    address: String,
    wait: Duration,
    events: mpsc::Sender<Event>,
    probe: Option<crate::fetch::Fetched>,
) {
    thread::spawn(move || {
        let mut wait = wait;
        loop {
            thread::sleep(wait);
            match link.open(&coordinator, &address, CONTROL) {
                Ok(channel) => {
                    if let Some(fetched) = &probe {
                        match crate::fetch::probe(&link, &coordinator, &address, PROBE_BYTES) {
                            Ok((bytes, seconds)) => {
                                fetched.probed(bytes, seconds);
                                say(
                                    &member,
                                    format_args!(
                                        "timed a probe of {bytes} bytes from the coordinator \
                                         `{coordinator}` in {seconds} s: it states {} bytes a \
                                         second until its own fetches have kept as many",
                                        bytes as f64 / seconds
                                    ),
                                );
                            }
                            Err(why) => say(
                                &member,
                                format_args!(
                                    "did not time a probe from the coordinator `{coordinator}` \
                                     ({why}): it joins stating no fetch rate until its own \
                                     fetches have kept blobs"
                                ),
                            ),
                        }
                    }
                    let _ = events.send(Event::Dialled(Box::new(channel)));
                    return;
                }
                Err(e) => {
                    wait = if wait.is_zero() {
                        REDIAL_FIRST
                    } else {
                        longer(wait)
                    };
                    say(
                        &member,
                        format_args!(
                            "the coordinator `{coordinator}` at {address} is not reached ({e}); \
                             dialling again in {} s",
                            wait.as_secs_f64()
                        ),
                    );
                }
            }
        }
    });
}

/// Hears the coordinator on the control channel's receiving half, on a thread of its own, each
/// word noted in `heard`; the channel ends once it has received nothing for `heard`'s silence,
/// which the coordinator's `Joined` sets, and every runner's stop is raised then, before the
/// loop hears of it. That the coordinator is there ([`Control::Alive`]) is noted, and goes no
/// further.
fn hear(mut receiving: TlsReceiver, events: mpsc::Sender<Event>, heard: Arc<crate::alive::Heard>) {
    thread::spawn(move || {
        heard.open(true);
        if let Err(e) = receiving.end_after_silence(heard.silence()) {
            heard.open(false);
            let _ = events.send(Event::Ended(LinkError::Io(e)));
            return;
        }
        loop {
            match receiving.recv_word::<Control>() {
                Ok(word) => {
                    heard.heard();
                    if word == Control::Alive {
                        continue;
                    }
                    if let Control::Joined { give_back_seconds } = word {
                        let silence = crate::alive::silence(
                            crate::coordinator::grace(give_back_seconds)
                                .unwrap_or(crate::coordinator::LEAST_GRACE),
                        );
                        heard.set_silence(silence);
                        if let Err(e) = receiving.end_after_silence(silence) {
                            heard.open(false);
                            let _ = events.send(Event::Ended(LinkError::Io(e)));
                            return;
                        }
                    }
                    if events.send(Event::Heard(word)).is_err() {
                        heard.open(false);
                        return;
                    }
                }
                Err(e) => {
                    heard.open(false);
                    if matches!(e, LinkError::Silent { .. }) && heard.silent() {
                        let _ = events.send(Event::Silent);
                    }
                    let _ = events.send(Event::Ended(e));
                    return;
                }
            }
        }
    });
}

/// Runs the member `start` describes until the host ends its lease, joining with `offers`, as
/// [`offers`] gives them, and carrying `units`: it says them as it joins, and makes each part
/// placed on it from them.
///
/// Returns once the member has given back; the program then exits 0. If that has not happened
/// by the [`deadline`] the notice sets, the process exits 0 there, from the notice's own thread,
/// and this never returns. Fails only before the notice can come: on credentials, binding,
/// or a start file that does not hold together.
pub fn run(
    start: &Start,
    mut offers: Vec<Offer>,
    notice: Notice,
    units: Registry,
) -> Result<Ended, MemberError> {
    let name = start.member.clone();
    let mut me = start
        .pool
        .members
        .iter()
        .find(|m| m.name == name)
        .ok_or_else(|| MemberError::NotInPool(name.clone()))?
        .clone();
    // The units this program carries, which it says as it joins, whatever its start file says:
    // the pool places on its devices only parts it can run.
    me.units = Some(units.carried());
    let units = Arc::new(units);
    let give_back = Duration::try_from_secs_f64(me.give_back_seconds)
        .map_err(|_| MemberError::GiveBack(me.give_back_seconds))?;
    let coordinator = (start.coordinator != name)
        .then(|| {
            start
                .peers
                .iter()
                .find(|p| p.member == start.coordinator)
                .and_then(|p| p.address.clone())
                .ok_or_else(|| MemberError::NoCoordinatorAddress(start.coordinator.clone()))
        })
        .transpose()?;
    let credentials = Credentials::from_start(start).map_err(MemberError::Link)?;
    let link = match &start.listen {
        Some(at) => TlsLink::bind(credentials, at.as_str()),
        None => TlsLink::new(credentials),
    }
    .map_err(MemberError::Link)?;
    match link.local_addr() {
        Some(at) => say(&name, format_args!("answers at {at}")),
        None => say(&name, "dials only"),
    }
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    match offers.iter().find(|o| o.device.member == name) {
        Some(offer) => say(
            &name,
            format_args!(
                "runs its units over tensors on {}, its device {}, which reports {}{}",
                dash_mag::describe(),
                offer.device,
                match dash_mag::device_memory() {
                    Some(bytes) => format!("{bytes} bytes"),
                    None => "no memory of its own".into(),
                },
                if dash_mag::f32_products_in_tf32() {
                    ", and runs f32 products in TF32"
                } else {
                    ""
                }
            ),
        ),
        None => say(&name, "offers no device, so runs no unit over tensors"),
    }

    let Some(address) = coordinator else {
        let offers = offers
            .into_iter()
            .filter(|o| o.device.member == name)
            .collect();
        return crate::coordinator::run(start, me, offers, link, notice, give_back, units);
    };

    let (events_tx, events) = mpsc::channel();
    {
        let events = events_tx.clone();
        give_back_by(notice, give_back, name.clone(), move || {
            let _ = events.send(Event::Notice);
        });
    }
    let next = || events.recv().expect("this thread holds a sender");
    // The port it answers at: the coordinator announces it at the address its channel comes from.
    let answers_at = link.local_addr().map(|a| a.port());
    let link = Arc::new(link);
    // What the coordinator last said is placed here; with it, the channels other members open to
    // this one are taken or refused.
    let placed = Arc::new(Mutex::new(crate::placed::Placed::default()));
    // Where it keeps the blobs its parts read, fetched from their holders.
    let store = match &start.state_directory {
        Some(dir) => {
            let blobs = std::path::Path::new(dir).join("blobs");
            let store = crate::store::Store::open(&blobs).map_err(|error| MemberError::Store {
                path: blobs.display().to_string(),
                error,
            })?;
            say(&name, format_args!("keeps blobs in {}", blobs.display()));
            Some(Arc::new(store))
        }
        None => None,
    };
    // What its runners want fetched besides what is placed: the items given to its copies.
    let wants = Arc::new(crate::fetch::Wants::default());
    // The rate its fetches keep blobs at, which it says each time it joins, and while joined, after
    // a round that kept blobs, once it has moved by more than `RESTATE_FACTOR`: the probe's, timed
    // on its first dial, until its rounds have kept as many bytes.
    let fetched = {
        let events = events_tx.clone();
        crate::fetch::Fetched::telling(move || {
            let _ = events.send(Event::Fetched);
        })
    };
    // The rate it last said, at a join or while joined.
    let mut said_rate: Option<f64> = None;
    // Its fetches of those blobs, which look at what is placed here now each time one fails.
    let fetcher = store.clone().map(|store| crate::fetch::Fetcher {
        name: name.clone(),
        link: link.clone(),
        peers: start.peers.clone(),
        placed: placed.clone(),
        store,
        wants: wants.clone(),
        fetching: crate::fetch::Fetching::default(),
        taking: crate::fetch::Taking::default(),
        fetched: fetched.clone(),
    });
    // What other members send this member's parts waits in each job's mailbox until they take it.
    let mailboxes = crate::work::Mailboxes::default();
    // When it last heard the coordinator: once it has heard nothing for half its grace, its
    // runners' stops are raised, whatever this loop is doing, so that they stop at their next
    // step boundary before the pool places their parts again. Until the coordinator says the
    // time it holds this member to, its own.
    let heard = crate::alive::Heard::new(crate::alive::silence(
        crate::coordinator::grace(me.give_back_seconds).unwrap_or(crate::coordinator::LEAST_GRACE),
    ));
    {
        let events = events_tx.clone();
        heard.watch(move || {
            let _ = events.send(Event::Silent);
        });
    }
    // The versions of each weight it is told, which its copies switch to, and the batches its
    // learner was given, whose blobs it found among what is placed on it.
    let versions = Arc::new(crate::rollouts::Versions::default());
    let mut batches: BTreeSet<String> = BTreeSet::new();
    let deliver: crate::placed::Deliver = {
        let (mailboxes, placed) = (mailboxes.clone(), placed.clone());
        Arc::new(move |arrived| crate::work::post(&mailboxes, &placed, arrived))
    };
    // The parts placed here: run if it keeps blobs, which their inputs and weights are.
    let mut runners = store.clone().map(|store| {
        let events = events_tx.clone();
        crate::work::Runners::new(crate::work::Context {
            name: name.clone(),
            coordinator: start.coordinator.clone(),
            link: link.clone(),
            peers: start.peers.clone(),
            store,
            registry: units,
            placed: placed.clone(),
            mailboxes,
            deliver: deliver.clone(),
            tell: Arc::new(move |word| {
                let _ = events.send(Event::Stepped(word));
            }),
            wants: Some(wants.clone()),
            heard: Some(heard.clone()),
            versions: versions.clone(),
        })
    });
    if answers_at.is_some() {
        crate::placed::serve(
            link.clone(),
            name.clone(),
            placed.clone(),
            store.clone(),
            deliver,
        );
    }
    let redial = |wait, probe| {
        dial(
            link.clone(),
            name.clone(),
            start.coordinator.clone(),
            address.clone(),
            wait,
            events_tx.clone(),
            probe,
        )
    };
    // Its first dial times the probe, once a program: no dial after it does.
    redial(Duration::ZERO, Some(fetched.clone()));

    let mut control: Option<crate::alive::Speaking> = None;
    // Whether the coordinator said the join on this control channel is in.
    let mut joined = false;
    let mut steps = Steps::default();
    // Each part's failure said, with its job's work and places as they were then, kept while
    // they are: a word lost with a channel is said again at the next join, as its runner has
    // stopped and is not started again for the same work. Once they change, its runner is
    // replaced, and the failure, if it comes again, is said again.
    type Placing = (Option<mag_by::Work>, Option<Vec<mag_by::Place>>);
    let placing = |p: &crate::placed::Placed, job: &str| -> Placing {
        (
            p.work(job).cloned(),
            p.arrangement(job).map(|a| a.places.clone()),
        )
    };
    let mut failures: Vec<(Control, Placing)> = Vec::new();
    // Joined on a new channel, and not yet told what is placed here on it: the failures kept are
    // said again once that word has pruned them, not before.
    let mut say_failures = false;
    // The fetches ahead of a move the coordinator asked on this channel and not yet answered:
    // each answered once its store holds all its blobs ([`Control::FetchedAhead`]).
    let mut ahead: Vec<(mag_by::DeviceId, Vec<String>)> = Vec::new();
    let answer_ahead = |ahead: &mut Vec<(mag_by::DeviceId, Vec<String>)>,
                        control: &mut Option<crate::alive::Speaking>| {
        let Some(store) = store.as_ref() else {
            return;
        };
        let Some(sending) = control.as_mut() else {
            return;
        };
        ahead.retain(|(device, blobs)| {
            if !blobs.iter().all(|b| store.path(b).is_some()) {
                return true;
            }
            let word = Control::FetchedAhead {
                device: device.clone(),
                blobs: blobs.clone(),
            };
            match sending.send_word(&word) {
                Ok(()) => {
                    say(
                        &name,
                        format_args!(
                            "fetched {} blobs ahead of a move onto {device}",
                            blobs.len()
                        ),
                    );
                    false
                }
                Err(e) => {
                    say(&name, format_args!("could not say it fetched ahead ({e})"));
                    true
                }
            }
        });
    };
    loop {
        match next() {
            Event::Notice => {
                say(&name, "has its notice: giving its devices back");
                if let Some(n) = runners.as_mut().map(crate::work::Runners::stop_all)
                    && n > 0
                {
                    say(
                        &name,
                        format_args!("stopped its parts of {n} jobs at their step boundary"),
                    );
                }
                // Its parts stopped, every step they ran is waiting here: each is said before the
                // leaving, so that the coordinator records every step as it does every result,
                // after those kept from while it had no joined channel.
                if joined
                    && let Some(sending) = control.as_mut()
                    && let Err(e) = steps.say_kept(sending)
                {
                    say(
                        &name,
                        format_args!("steps not yet recorded were not said ({e})"),
                    );
                }
                while let Ok(event) = events.try_recv() {
                    match event {
                        // Leaving, it takes no more items.
                        Event::Stepped(Control::Pull { .. }) => {}
                        Event::Stepped(word) => {
                            if let Some(Err(e)) = control.as_mut().map(|s| s.send_word(&word)) {
                                say(
                                    &name,
                                    format_args!(
                                        "a step's time or a part's failure was not said ({e})"
                                    ),
                                );
                            }
                        }
                        Event::Ended(_) => control = None,
                        Event::Notice
                        | Event::Dialled(_)
                        | Event::Heard(_)
                        | Event::Fetched
                        | Event::Silent => {}
                    }
                }
                break;
            }
            Event::Dialled(channel) => {
                let (sending, receiving) = (*channel).split();
                let mut sending = crate::alive::Speaking::new(sending);
                // The rate it last said, unless it has moved since by more than `RESTATE_FACTOR`:
                // so that a member that joins again as the pool holds it writes no join. On the
                // program's first join, its probe's. It becomes the rate said only once the join
                // is sent.
                let rate = joins_at(said_rate, fetched.rate());
                // Open from now: the watch no longer stops a runner the join says runs.
                heard.open(true);
                // What its runners run: none for a program just started, whose runners are all
                // new. Where the ledger places a part on it that none runs, the coordinator
                // begins the job's runners again.
                let join = Control::Join {
                    member: mag_by::Member {
                        fetch_bytes_per_second: rate,
                        ..me.clone()
                    },
                    offers: offers.clone(),
                    port: answers_at,
                    // A runner stopped as cut off runs nothing: taken away first.
                    runs: runners
                        .as_mut()
                        .map(|r| {
                            r.stop_raised();
                            r.runs()
                        })
                        .unwrap_or_default(),
                };
                match sending.send_word(&join) {
                    Ok(()) => {
                        said_rate = rate;
                        say(
                            &name,
                            format_args!(
                                "asks to join the pool at the coordinator `{}`, offering {} \
                                 devices",
                                start.coordinator,
                                offers.len()
                            ),
                        );
                        hear(receiving, events_tx.clone(), heard.clone());
                        control = Some(sending);
                        joined = false;
                    }
                    Err(e) => {
                        heard.open(false);
                        say(&name, format_args!("the join was not sent ({e})"));
                        redial(REDIAL_FIRST, None);
                    }
                }
            }
            Event::Heard(Control::Joined { .. }) => {
                joined = true;
                say(
                    &name,
                    format_args!(
                        "joined the pool at the coordinator `{}`, offering {} devices",
                        start.coordinator,
                        offers.len()
                    ),
                );
                say_failures = !failures.is_empty();
                // A rate that moved while the join was on its way.
                if let Some(sending) = control.as_mut() {
                    say_rate(&name, &mut said_rate, fetched.rate(), sending);
                }
                // A copy's pull said on the channel that ended, or on none, is said again on this
                // one.
                if let Some(runners) = runners.as_mut() {
                    runners.joined();
                }
                let kept = steps.unsaid.len();
                if let Some(sending) = control.as_mut()
                    && kept > 0
                {
                    match steps.say_kept(sending) {
                        Ok(n) => say(&name, format_args!("says the {n} steps not yet recorded")),
                        Err(e) => say(
                            &name,
                            format_args!(
                                "could not say the {kept} steps not yet recorded ({e}): it says \
                                 them at its next join"
                            ),
                        ),
                    }
                }
            }
            Event::Heard(Control::Recorded { steps: n }) => steps.recorded(n),
            // Said while joined; otherwise its next join states it.
            Event::Fetched => {
                if joined && let Some(sending) = control.as_mut() {
                    say_rate(&name, &mut said_rate, fetched.rate(), sending);
                }
                answer_ahead(&mut ahead, &mut control);
            }
            // Fetched as any blob it is named a reader of; answered at once if its store holds
            // them already, and else after the round of fetches that keeps the last of them.
            Event::Heard(Control::FetchAhead { job, device, blobs }) => {
                say(
                    &name,
                    format_args!(
                        "is asked to fetch {} blobs of `{job}` ahead of a move onto {device}",
                        blobs.len()
                    ),
                );
                if !ahead.iter().any(|(d, b)| *d == device && *b == blobs) {
                    ahead.push((device, blobs));
                }
                answer_ahead(&mut ahead, &mut control);
            }
            Event::Heard(Control::Given {
                job,
                submission,
                arrangement,
                part,
                device,
                items,
                copy,
            }) => {
                let items: Vec<u64> = items.iter().flat_map(|&[first, end]| first..end).collect();
                // A learner's batch is the one blob placed on it, for its job, that none of
                // the job's items, weights, versions or batches before it is.
                let batch = batch_of(
                    &placed.lock().unwrap_or_else(|e| e.into_inner()),
                    (&name, &job, &part),
                    (items.len() as u64, &versions, &mut batches),
                );
                match runners.as_mut() {
                    Some(runners) => runners.given(
                        (&job, submission, arrangement),
                        &part,
                        (&device, copy),
                        items,
                        batch,
                    ),
                    None => say(&name, "is given items, and runs no part"),
                }
            }
            Event::Heard(Control::Asked {
                job,
                submission,
                first,
                items,
                interactive,
            }) => {
                // Its runners read the work's items from what is placed here, and wait for these.
                let asked = placed.lock().unwrap_or_else(|e| e.into_inner()).asked(
                    &job,
                    submission,
                    first,
                    (&items, interactive),
                );
                match asked {
                    Ok(()) => {
                        if let Some(fetcher) = &fetcher {
                            crate::fetch::fetch(fetcher);
                        }
                    }
                    Err(why) => say(
                        &name,
                        format_args!(
                            "is told of items asked of `{job}`, and does not hold them: {why}"
                        ),
                    ),
                }
            }
            Event::Heard(Control::GiveBack {
                device,
                deadline_seconds,
            }) => {
                if !offers.iter().any(|o| o.device == device) {
                    say(
                        &name,
                        format_args!("is told to give {device} back, which it does not offer"),
                    );
                    continue;
                }
                // Its parts there stop at their step boundary; then it is given back by offering it
                // no longer. The step in flight finishes, and is counted once.
                let stopped = runners
                    .as_mut()
                    .map(|r| r.stop_on(&device))
                    .unwrap_or_default();
                if !stopped.is_empty() {
                    say(
                        &name,
                        format_args!(
                            "stopped its parts on {device} at their step boundary: {}",
                            stopped
                                .iter()
                                .map(|j| format!("`{j}`"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    );
                }
                offers.retain(|o| o.device != device);
                let within = deadline_seconds.min(me.give_back_seconds);
                let said = match control.as_mut() {
                    Some(sending) => sending.send_word(&Control::GaveBack {
                        device: device.clone(),
                    }),
                    None => Err(LinkError::Closed),
                };
                say(
                    &name,
                    format_args!(
                        "gives {device} back at the coordinator's word, within {within} s{}",
                        match &said {
                            Ok(()) => String::new(),
                            Err(e) => format!(", and could not say so ({e})"),
                        }
                    ),
                );
                if offers.is_empty() {
                    say(
                        &name,
                        "offers no device now, and stays a member until its lease ends",
                    );
                }
            }
            Event::Heard(Control::Placed {
                jobs,
                peers,
                blobs,
                items_held,
                work,
            }) => {
                // Read against what the word before said: a job's items are said once.
                let before = placed.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let now = match crate::placed::Placed::from_word(
                    jobs, peers, blobs, items_held, work, &before,
                ) {
                    Ok(now) => now,
                    Err(why) => {
                        say(
                            &name,
                            format_args!(
                                "is told what is placed on it, and cannot read it ({why}): it \
                                 holds to what it was told before"
                            ),
                        );
                        continue;
                    }
                };
                say(
                    &name,
                    format_args!(
                        "is told what is placed on it: {} jobs, shared with {}",
                        now.jobs.len(),
                        crate::coordinator::sharing(&now)
                    ),
                );
                // A failure is kept while its job is placed as it was: once it is not, the
                // coordinator took it, the job ended or was submitted again, or the part moved,
                // and its runner is gone either way.
                failures.retain(|(word, then)| match word {
                    Control::Failed { job, .. } => placing(&now, job) == *then,
                    _ => false,
                });
                if std::mem::take(&mut say_failures) {
                    for (word, _) in &failures {
                        if let Some(Err(e)) = control.as_mut().map(|s| s.send_word(word)) {
                            say(
                                &name,
                                format_args!("a part's failure was not said again ({e})"),
                            );
                        }
                    }
                }
                // The versions of a job no longer placed here are forgotten.
                versions.keep_jobs(&now.work.iter().map(|w| w.graph.job.name.as_str()).collect());
                // Stored first: a fetch that fails looks at it, under the lock this one takes.
                *placed.lock().unwrap_or_else(|e| e.into_inner()) = now.clone();
                match &fetcher {
                    Some(fetcher) => crate::fetch::fetch(fetcher),
                    None if now.blobs.iter().any(|b| b.reader == name) => say(
                        &name,
                        "keeps no blobs, its start file naming no state directory: the blobs its \
                         parts read are not fetched",
                    ),
                    None => {}
                }
                match runners.as_mut() {
                    Some(runners) => runners.update(&now),
                    None if !now.work.is_empty() => say(
                        &name,
                        "keeps no blobs, its start file naming no state directory: it runs no \
                         part",
                    ),
                    None => {}
                }
            }
            Event::Stepped(word) => {
                // Kept only if the part still runs here, on this submission: a runner stopping as
                // its part moves may fail on its last step, and that word the coordinator refuses.
                if let Control::Failed {
                    job,
                    submission,
                    part,
                    places,
                    arrangement,
                    item,
                    ..
                } = &word
                {
                    let now = placed.lock().unwrap_or_else(|e| e.into_inner());
                    if now.submission(job) == Some(*submission)
                        && now.arrangement(job).is_some_and(|a| a.places == *places)
                        && arrangement.is_none_or(|a| now.arranged(job) == Some(a))
                        && item
                            .is_none_or(|i| now.work(job).is_some_and(|w| w.pending.contains(&i)))
                        && now.makes(job, part, &name)
                    {
                        failures.push((word.clone(), placing(&now, job)));
                    } else {
                        // Not said either: were the part placed back here meanwhile, the word
                        // would end a job its new runner works on.
                        say(
                            &name,
                            format_args!(
                                "the part `{part}` of `{job}` failed as it was placed elsewhere: \
                                 not said"
                            ),
                        );
                        continue;
                    }
                }
                // A pull not said now is made again by its runner once the member joins again.
                if matches!(word, Control::Pull { .. }) {
                    if let Some(Err(e)) = control
                        .as_mut()
                        .filter(|_| joined)
                        .map(|s| s.send_word(&word))
                    {
                        say(
                            &name,
                            format_args!("a copy's pull was not said ({e}): said again on joining"),
                        );
                    }
                    continue;
                }
                if matches!(word, Control::Stepped { .. }) {
                    if let Err(e) = steps.say(word, control.as_mut().filter(|_| joined)) {
                        say(
                            &name,
                            format_args!("a step was not said ({e}): it says it at its next join"),
                        );
                    }
                    continue;
                }
                match control.as_mut().map(|s| s.send_word(&word)) {
                    Some(Err(e)) => say(&name, format_args!("a part's failure was not said ({e})")),
                    None => say(
                        &name,
                        "a part failed while it has no channel to the coordinator: it says so \
                         when it joins again",
                    ),
                    _ => {}
                }
            }
            Event::Heard(Control::Drop { blobs }) => {
                let Some(store) = store.as_ref() else {
                    continue;
                };
                let held: Vec<String> = blobs
                    .into_iter()
                    .filter(|h| store.path(h).is_some())
                    .collect();
                if held.is_empty() {
                    continue;
                }
                // Said first: that it held them is what cannot be had back, and the coordinator
                // records it. Removed even if it could not be said: holding them is worse.
                let said = match control.as_mut() {
                    Some(sending) => sending.send_word(&Control::Dropped {
                        blobs: held.clone(),
                    }),
                    None => Err(LinkError::Closed),
                };
                // The directory synced once for them all: one sync each, thousands of them, would
                // keep this loop from a take-back's word for seconds.
                let (removed, failed) = store.remove_all(&held);
                for (what, e) in failed {
                    say(&name, format_args!("could not remove or sync {what} ({e})"));
                }
                say(
                    &name,
                    format_args!(
                        "held {} blobs above its trust, and removed {removed} of them{}",
                        held.len(),
                        match &said {
                            Ok(()) => String::new(),
                            Err(e) => format!(
                                "; it could not say so ({e}): they were {}",
                                held.join(", ")
                            ),
                        }
                    ),
                );
            }
            Event::Heard(Control::Weights {
                job,
                part,
                blob,
                version,
                hash,
            }) => {
                say(
                    &name,
                    format_args!(
                        "is told version {version} of the weight {blob} of `{part}` of `{job}`: \
                         {hash}"
                    ),
                );
                versions.told((job, part, blob), version, hash);
            }
            Event::Heard(word) => say(
                &name,
                format_args!("a word from the coordinator this member does not take: {word:?}"),
            ),
            // Cut off from the coordinator for half its grace: its runners' stops are raised
            // already, and each is let go at its step boundary. Its join then says it runs none
            // of their jobs, and the coordinator begins them again.
            Event::Silent => {
                say(
                    &name,
                    format_args!(
                        "has heard nothing from the coordinator for {} s, half its grace: its \
                         parts stop at their step boundary",
                        heard.silence().as_secs_f64()
                    ),
                );
                let jobs = runners
                    .as_mut()
                    .map(crate::work::Runners::stop_raised)
                    .unwrap_or_default();
                if !jobs.is_empty() {
                    say(
                        &name,
                        format_args!(
                            "stopped its parts of {}",
                            jobs.iter()
                                .map(|j| format!("`{j}`"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    );
                }
            }
            // Closed before `Joined`: the coordinator refused the join for good.
            Event::Ended(LinkError::Closed) if !joined => {
                steps.ended();
                say(
                    &name,
                    "the coordinator refused its join, closing the control channel: it dials no \
                     more, and stays out of the pool until its lease ends",
                );
                control = None;
            }
            Event::Ended(e) => {
                say(
                    &name,
                    format_args!(
                        "the control channel ended ({e}); it runs on, and dials the coordinator \
                         again"
                    ),
                );
                steps.ended();
                control = None;
                joined = false;
                // The coordinator asks again after the join.
                ahead.clear();
                redial(REDIAL_FIRST, None);
            }
        }
    }

    let Some(sending) = control else {
        say(&name, "has no control channel: no one to tell it leaves");
        return Ok(Ended::Alone);
    };
    Ok(leave(&name, sending, next))
}

/// The steps a member's parts ran, each kept until the coordinator says it is recorded
/// ([`Control::Recorded`]): so that a step said as the coordinator stopped, or run while it was
/// away, is in the ledger once it is back (mag.md 8.8, rule 4). Each is a [`Control::Stepped`].
/// What is kept is not bounded: a step a part runs while the coordinator is away is a word of
/// some tens of bytes, kept until it is back.
#[derive(Debug, Default)]
struct Steps {
    /// Said on the control channel, in the order said, and not yet told recorded.
    said: VecDeque<Control>,
    /// How many said on this channel the coordinator has said are recorded.
    recorded: u64,
    /// Not said, there being no joined channel to say them on: said at the next join, in this
    /// order, before any step after them.
    unsaid: VecDeque<Control>,
}

impl Steps {
    /// Says `step` on `sending`, the channel joined, and keeps it until it is recorded; with no
    /// joined channel, or if it cannot be said, keeps it to say at the next join.
    fn say<S: Sender>(&mut self, step: Control, sending: Option<&mut S>) -> Result<(), LinkError> {
        let Some(sending) = sending else {
            self.unsaid.push_back(step);
            return Ok(());
        };
        match sending.send_word(&step) {
            Ok(()) => {
                self.said.push_back(step);
                Ok(())
            }
            Err(e) => {
                self.unsaid.push_back(step);
                Err(e)
            }
        }
    }

    /// Joined: says each step kept, in order, until one cannot be said.
    fn say_kept<S: Sender>(&mut self, sending: &mut S) -> Result<usize, LinkError> {
        let mut said = 0;
        while let Some(step) = self.unsaid.pop_front() {
            if let Err(e) = sending.send_word(&step) {
                self.unsaid.push_front(step);
                return Err(e);
            }
            self.said.push_back(step);
            said += 1;
        }
        Ok(said)
    }

    /// The coordinator says the first `steps` said on this channel are recorded.
    fn recorded(&mut self, steps: u64) {
        let more = steps.saturating_sub(self.recorded);
        let more = usize::try_from(more)
            .unwrap_or(usize::MAX)
            .min(self.said.len());
        self.said.drain(..more);
        self.recorded = self.recorded.max(steps);
    }

    /// The channel ended: each step said on it and not told recorded is said again at the next
    /// join, before those not said at all, which ran after it.
    fn ended(&mut self) {
        while let Some(step) = self.said.pop_back() {
            self.unsaid.push_front(step);
        }
        self.recorded = 0;
    }
}

/// Says the member leaves on its control channel's sending half, closes it, and waits, by
/// `next`, for the coordinator to close its way: the leaving is recorded then. Only a failed send
/// is a leaving not sent; a failed close is said, and the coordinator's close still decides.
fn leave<S: Sender>(name: &str, mut sending: S, mut next: impl FnMut() -> Event) -> Ended {
    if let Err(e) = sending.send_word(&Control::Leave) {
        say(name, format_args!("its leaving was not sent ({e})"));
        return Ended::Unheard(e);
    }
    // Then its own way closed. The coordinator may have read the leaving, recorded it and closed
    // both ways already, and the close then fails (not connected): whether the leaving was heard
    // is the coordinator's close, which the channel's receiving half reports below, either way.
    if let Err(e) = sending.close() {
        say(
            name,
            format_args!("its own way of the control channel did not close cleanly ({e})"),
        );
    }
    // The coordinator closes its way once the leaving is recorded. Until then this waits, and
    // the deadline bounds it.
    loop {
        match next() {
            Event::Ended(LinkError::Closed) => {
                say(name, "left: the coordinator recorded it");
                return Ended::Left;
            }
            Event::Ended(e) => {
                say(
                    name,
                    format_args!("the control channel failed as it left ({e})"),
                );
                return Ended::Unheard(e);
            }
            Event::Dialled(_)
            | Event::Heard(_)
            | Event::Notice
            | Event::Stepped(_)
            | Event::Fetched
            | Event::Silent => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A control channel's sending half that sends, and fails to close as one whose other end has
    /// closed both ways already does: not connected.
    struct Closing {
        peer: crate::Identity,
        sent: Vec<Vec<u8>>,
    }

    impl crate::ChannelEnd for Closing {
        fn peer(&self) -> &crate::Identity {
            &self.peer
        }
        fn job(&self) -> &str {
            CONTROL
        }
        fn rate(&self) -> crate::Rate {
            crate::Rate::default()
        }
    }

    impl Sender for Closing {
        fn send(&mut self, header: &[u8], _: &[u8]) -> Result<(), LinkError> {
            self.sent.push(header.to_vec());
            Ok(())
        }
        fn close(self) -> Result<(), LinkError> {
            Err(LinkError::Io(io::Error::from(io::ErrorKind::NotConnected)))
        }
    }

    #[test]
    fn a_leave_the_coordinator_closed_on_is_recorded_though_its_own_close_fails() {
        let closing = Closing {
            peer: crate::Identity {
                member: "workstation".into(),
                serial: vec![1],
            },
            sent: vec![],
        };
        let mut heard = vec![Event::Ended(LinkError::Closed)].into_iter();
        let ended = leave("laptop", closing, || heard.next().unwrap());
        assert!(matches!(ended, Ended::Left), "{ended:?}");
        // The coordinator's way failing instead is a leaving unheard.
        let closing = Closing {
            peer: crate::Identity {
                member: "workstation".into(),
                serial: vec![1],
            },
            sent: vec![],
        };
        let mut heard = vec![Event::Ended(LinkError::Truncated)].into_iter();
        let ended = leave("laptop", closing, || heard.next().unwrap());
        assert!(
            matches!(ended, Ended::Unheard(LinkError::Truncated)),
            "{ended:?}"
        );
    }

    /// A control channel's sending half that takes words until it is told to fail.
    struct Wire {
        peer: crate::Identity,
        sent: Vec<Control>,
        fails: bool,
    }

    impl Wire {
        fn new() -> Wire {
            Wire {
                peer: crate::Identity {
                    member: "workstation".into(),
                    serial: vec![1],
                },
                sent: vec![],
                fails: false,
            }
        }
    }

    impl crate::ChannelEnd for Wire {
        fn peer(&self) -> &crate::Identity {
            &self.peer
        }
        fn job(&self) -> &str {
            CONTROL
        }
        fn rate(&self) -> crate::Rate {
            crate::Rate::default()
        }
    }

    impl Sender for Wire {
        fn send(&mut self, header: &[u8], _: &[u8]) -> Result<(), LinkError> {
            if self.fails {
                return Err(LinkError::Closed);
            }
            self.sent.push(serde_json::from_slice(header).unwrap());
            Ok(())
        }
        fn close(self) -> Result<(), LinkError> {
            Ok(())
        }
    }

    /// The designer's third condition on the probe: its rate stands until the member's own rounds
    /// have kept at least its bytes, and from then the rounds' rate, said as any rate is, and not
    /// the two averaged. The probe here is 1000 bytes, not `PROBE_BYTES`: the rate turns on the
    /// bytes the probe timed, whatever they are, so a small one makes the same turn with rounds
    /// of a few bytes.
    #[test]
    fn the_probes_rate_stands_until_the_rounds_kept_its_bytes_and_then_the_rounds_alone() {
        let rate = |r: f64| Control::FetchRate {
            bytes_per_second: r,
        };
        let fetched = crate::fetch::Fetched::default();
        assert_eq!(fetched.rate(), None);
        // A probe of 1000 bytes in 1 s: the first join states 1000 bytes a second.
        fetched.probed(1000, 1.0);
        assert_eq!(fetched.rate(), Some(1000.0));
        let mut said = joins_at(None, fetched.rate());
        assert_eq!(said, Some(1000.0));
        // Rounds at 100 bytes a second, ten times slower, past the factor: 999 bytes of them, short
        // of the probe's, and the probe stands. Nothing is said, and a join again states it.
        let mut wire = Wire::new();
        fetched.add(1, 500, 5.0);
        fetched.add(1, 499, 4.99);
        assert_eq!(fetched.rate(), Some(1000.0));
        say_rate("laptop", &mut said, fetched.rate(), &mut wire);
        assert!(wire.sent.is_empty(), "{:?}", wire.sent);
        assert_eq!(joins_at(said, fetched.rate()), Some(1000.0));
        // One byte more, and the rounds have kept the probe's 1000: their 100 bytes a second
        // stands, the rounds' own and not the two averaged (2000 bytes in 11 s, 182). Said while
        // joined, and stated by the join after.
        fetched.add(1, 1, 0.01);
        let now = fetched.rate().unwrap();
        assert!((now - 100.0).abs() < 1e-9, "{now}");
        say_rate("laptop", &mut said, fetched.rate(), &mut wire);
        assert_eq!(wire.sent, [rate(now)]);
        assert_eq!(joins_at(said, fetched.rate()), Some(now));
        // Not said, a rate that moved past the factor is stated by the next join as well.
        let unsaid = crate::fetch::Fetched::default();
        unsaid.probed(1000, 1.0);
        unsaid.add(1, 1000, 10.0);
        assert_eq!(joins_at(Some(1000.0), unsaid.rate()), Some(100.0));
        // A probe of no bytes or no time is none: the rounds' rate stands from their first blob.
        let none = crate::fetch::Fetched::default();
        none.probed(0, 1.0);
        none.probed(1000, 0.0);
        assert_eq!(none.rate(), None);
        none.add(1, 10, 1.0);
        assert_eq!(none.rate(), Some(10.0));
    }

    #[test]
    fn a_fetch_rate_is_said_first_and_again_only_once_it_moves_by_more_than_the_factor() {
        let rate = |r: f64| Control::FetchRate {
            bytes_per_second: r,
        };
        let mut wire = Wire::new();
        let mut said = None;
        // Nothing fetched: nothing to say.
        say_rate("laptop", &mut said, None, &mut wire);
        assert!(wire.sent.is_empty());
        // Its first rate is said.
        say_rate("laptop", &mut said, Some(16e6), &mut wire);
        assert_eq!(wire.sent, [rate(16e6)]);
        assert_eq!(said, Some(16e6));
        // Within a factor of 2 of it, either way, not again.
        for now in [16e6, 9e6, 8e6, 31e6, 32e6] {
            say_rate("laptop", &mut said, Some(now), &mut wire);
        }
        assert_eq!(wire.sent, [rate(16e6)]);
        // Past it, either way, said; and then measured against the one said last.
        say_rate("laptop", &mut said, Some(2.8e6), &mut wire);
        say_rate("laptop", &mut said, Some(5e6), &mut wire);
        say_rate("laptop", &mut said, Some(5.7e6), &mut wire);
        say_rate("laptop", &mut said, Some(125e6), &mut wire);
        assert_eq!(
            wire.sent,
            [rate(16e6), rate(2.8e6), rate(5.7e6), rate(125e6)]
        );
        // One not said, its channel gone, is not taken as said: the next join states the last
        // said, and the next channel says it.
        wire.fails = true;
        say_rate("laptop", &mut said, Some(16e6), &mut wire);
        assert_eq!(said, Some(125e6));
        assert_eq!(restated(said, Some(16e6)), Some(16e6));
        assert_eq!(restated(said, Some(70e6)), None);
    }

    fn step(item: u64) -> Control {
        Control::Stepped {
            job: "tally".into(),
            part: "total".into(),
            item,
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 0,
            },
            arrangement: 0,
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
        }
    }

    #[test]
    fn a_step_is_kept_until_it_is_recorded_and_said_again_on_the_next_join() {
        let mut steps = Steps::default();
        let mut wire = Wire::new();
        // With no joined channel, kept; joined, said in order, before those after.
        steps.say(step(0), None::<&mut Wire>).unwrap();
        steps.say(step(1), None::<&mut Wire>).unwrap();
        assert!(wire.sent.is_empty());
        assert_eq!(steps.say_kept(&mut wire).unwrap(), 2);
        steps.say(step(2), Some(&mut wire)).unwrap();
        steps.say(step(3), Some(&mut wire)).unwrap();
        assert_eq!(wire.sent, [step(0), step(1), step(2), step(3)]);
        // Two of the four recorded, then the channel ends: the two others are kept, before one
        // that could not be said, and one said with no channel.
        steps.recorded(2);
        steps.recorded(1);
        assert_eq!(Vec::from(steps.said.clone()), [step(2), step(3)]);
        wire.fails = true;
        assert!(steps.say(step(4), Some(&mut wire)).is_err());
        steps.ended();
        steps.say(step(5), None::<&mut Wire>).unwrap();
        // On the next channel, said again in the order run, and counted from 0 again.
        let mut again = Wire::new();
        assert_eq!(steps.say_kept(&mut again).unwrap(), 4);
        assert_eq!(again.sent, [step(2), step(3), step(4), step(5)]);
        steps.recorded(3);
        assert_eq!(Vec::from(steps.said.clone()), [step(5)]);
        // One that cannot be said stops the rest, kept in order.
        steps.ended();
        steps.say(step(6), None::<&mut Wire>).unwrap();
        let mut failing = Wire::new();
        failing.fails = true;
        assert!(steps.say_kept(&mut failing).is_err());
        assert_eq!(Vec::from(steps.unsaid.clone()), [step(5), step(6)]);
        // More recorded than were said is taken as all of them.
        let mut last = Wire::new();
        steps.say_kept(&mut last).unwrap();
        steps.recorded(10);
        assert!(steps.said.is_empty() && steps.unsaid.is_empty());
    }

    #[test]
    fn a_member_waits_twice_as_long_after_each_dial_that_fails_up_to_the_longest() {
        let mut wait = REDIAL_FIRST;
        let mut waits = vec![wait];
        for _ in 0..5 {
            wait = longer(wait);
            waits.push(wait);
        }
        let ms = |m| Duration::from_millis(m);
        assert_eq!(
            waits,
            [ms(250), ms(500), ms(1000), ms(2000), ms(2000), ms(2000)]
        );
        assert_eq!(REDIAL, ms(2000));
    }
}
