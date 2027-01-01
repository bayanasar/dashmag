# PROGRESS — dashmag

<!-- progress -->
updated: 2027-01-01
owner: bayanasar
stage: one model, correct on every target tried, written once over dash-mag and run on Burn's devices and on MLX; training has one stack, dash-mag's modules held to PyTorch's arithmetic, and the loops are the applications'; the five-seed comparison with PyTorch, rerun on the new stack by the application, holds its line on all ten cells
<!-- /progress -->

## What this is
A general machine-learning library in Rust on Burn: the compute layer applications build on
(operations Burn lacks, in forward, backward and decoding-step forms with kernels for Burn's
backends; layers such as LoRA; autodiff utilities such as activation checkpointing; the modules
training uses, such as losses, optimisers and learning-rate schedules), each part built for a
family of models rather than shaped to one; and inference, a whole trained model in one forward
call, tensors in and tensors out, on Burn and across runtimes, with exits to accelerator
compilers. With Burn beneath it, it is meant to do for Rust what PyTorch does for Python, and
to grow more general, not narrower. Each part is held to values recorded from the
implementation it replaces, and each operation is benchmarked on its own, at the shapes its
workload gives it. The application writes the rest on top of it: modules and training code
shaped to its own model, training loops and training algorithms, the generation loop, a task's
harness.

Dashmag is two families of crates: dash, the operations, the same on every platform, in the
`dash-` crates above, on one machine; and mag, the pathway from one algorithm to whatever devices
are there, in three `mag-` crates. `mag-by` holds the words they share, and
`mag-mortar`, the placement library of a pool, has its loop: a library that one of the pool's
machines runs as coordinator, never a server of mag's own. A host gives the pool its machines;
the pool places its jobs.

Built so far: two model families, MobileNetV3-Small and ResNet-18, 34 and 50, each with any number
of heads (`dash-models`, which also runs MediaPipe's face detector and face landmark model, for
inference alone),
written once over `dash-mag` and trained with its loss, optimiser and schedule by the
application that uses it, and run by `dash-burn` over `dash-mag` or by other runtimes behind one
`dash-core` trait (tract, IREE, TensorRT, Edge TPU), with a cross-backend
conformance test that holds them to each other and a pure-Rust CPU floor; and operations for
training and decoding that Burn 0.22 does not have: `dash-ops` (attention with grouped key-value
heads and the masks models train with, whose backward pass keeps no T x T scores; the gated delta
rule, chunked and recurrent; causal depthwise conv1d of any small width, from a given state; the
log-probability of chosen tokens and cross-entropy fused with the output layer over a large
vocabulary; the low-rank product of LoRA's layers; sampling a decoding step's next token on the
device; activation checkpointing — over packed variable-length sequences wherever an operation takes
sequences, each with a reference every device runs and CubeCL kernels on every CubeCL runtime whose
device offers what they ask), which depends on Burn alone; and `dash-mag`, the one crate an
application names, over `dash-ops` or `dash-mlx`, with LoRA's layer (a frozen bf16 base, f32
adapters, several over one base, PEFT's format) and AdamW written once above both.

Where it is going: models defined once in Rust over `dash-mag`, trained by the applications that
use them, on dashmag's operations and training modules, and run by dashmag, with ONNX and int8
tflite written from Rust only as exits to NPU vendors' compilers.
Beyond one machine, one pool of several, placed by a library that
whatever hosts the pool runs: `mag-mortar`'s loop exists on offers given as data, with a pool's
state kept as a ledger to replay and a command that plans a graph on a pool described in a file;
`mag-mar`, the engine each machine runs, runs a job's parts on the members they are placed on and
brings their results back, in three containers on one machine (recipe 1c) and on three machines,
CUDA, ROCm and MLX, a small MLP of units over `dash-mag` (recipe 1d); a running job's move is tried
on its own steps where the prediction cannot say that it pays, and undone where it does not.

## Sealed
On `main`, and re-runnable by anyone who checks it out.

- `mag-by` holds the words of a job, a pool and its host to their rules — `cargo test --locked -p
  mag-by`, 93 green (2026-11-25), and CI's `mag-by` job: every refusal of `Graph::check` triggered
  by a test; the levels of trust ordered `outside < site < owner`, carried from inputs and from
  weights to everything they reach, the highest of what a part reads, through cycles, a release
  lowering an output to the level it names and never raising it, at every pair of input levels and
  with a release to each level, and no levels at all for a graph that fails its check; the graph
  file, the pool file and the start file each read and written back byte for byte, and each refusing
  a repeated key, an unknown field, a `null`, a wrong format and a newer version, the pool file also
  a member listed twice or a device offered twice, or a member named otherwise than as a lower-case
  DNS name with a last label not all digits (each name `mag-by` takes read by rustls as a DNS name
  and carried by a certificate as itself, `mag-mar`'s test), or a member's time to give its devices
  back below 0 (0 taken; a time that is not finite is not JSON, and refused as that), the start file
  also a member, coordinator or peer the pool does not have, a peer that is the member itself or
  listed twice, a coordinator it cannot reach (no peer, or a peer with no address), this member
  coordinating without a `listen` address, and an idle time below 0, and a start file without
  `listen`, a member that only dials, read and written back without it; the control channel's name,
  the empty one, refused as a job's name, and a member's `Control` words, its join with itself and
  its offers and its leave, written as JSON and read back; the ledger's lines read back to the same
  ledger, its header's writer and the ledger it follows and each submission's stamp with them, a
  last line cut short or without its newline dropped and its number given, a header alone cut short
  and a line before the last cut short refused, and the same faults refused with their line; a graph
  file, a pool file and a ledger of version 1, kept in `tests/v1`, read to the same meaning as
  version 2, and version 2's words in them refused; the stamp, taking back by name and by need and
  what the pool asks written as JSON and read back, a kind of device naming its member's least
  trust, tolerance classes and dtypes besides a backend and a least memory, a `null` and an unknown
  field in it refused, and `DeviceKind::admits` taking a device exactly when it meets every field
  the kind names, each one past it refused; the door's words written as JSON and read back: a
  request submitting a graph with its stamp, ending a job or asking the status, and an answer with a
  submission's record and where its parts are (placed or waiting), an end's record, the pool's
  description with a place for its asks, left out while it has none, or a typed refusal (a request
  not read, a change the pool refuses, the end of a job it does not hold), an unknown field and a
  `null` for the asks refused; taking a device back at the door (2026-11-25): a request by need,
  with a kind and a deadline, and one by name, written as JSON and read back, one without its
  deadline or with a field no kind has refused; the answer with the device taken back, the record of
  its leave and whether its member said it gave it back, refused without the last; the refusals of a
  need nothing meets, with the devices of the kind too slow and in words that list them, and of a
  take-back by name; and on the control channel the coordinator's word to give a device back within
  a deadline and the member's that it has, refused without their fields or with another's; the
  coordinator's word that a join is in, `joined` (2026-11-25), refused with any field;
  `schemas/mag-graph.schema.json`, `mag-pool.schema.json`, `mag-ledger.schema.json` and
  `mag-start.schema.json` equal to the schemas the types generate, and checked by a validator
  against what the readers take and refuse; `graphs/example.dot` equal to `to_dot` of
  `graphs/example.json` and to what the `dot` example prints, each level in its colour; the default
  build compiled for `thumbv7em-none-eabihf` with an empty dependency tree (CI).
- `mag-mortar`'s placement library holds to its constraints on offers given as data — `cargo test
  --locked -p mag-mortar`, 94 green (2026-11-25), and CI: an atomic job on the fastest device that
  holds it; a replicable part's copies wherever they may go and fit, the devices left out recorded
  with why; a job pinned to an absent backend waiting until one joins; of two jobs that each want
  every device the higher priority first, and waiting raising a job past a newer one, its wait
  counted again from zero once it is placed; the guard at every pair of levels, a part placed on a
  member exactly when its level is no higher than the member's trust, a part after inputs of two
  levels placed where a release to each level allows, nothing kept above `outside`, from inputs or
  weights, on a member the pool was never told of, a later lower report standing over an earlier
  higher one; a job stamped with fewer devices than the pool has never placed outside them, its
  copies and a greedy placement included, and waiting for a stamped device to join; a stamped
  ceiling holding a job's priority, a ceiling above it raising nothing, and a stamp of a ceiling 0
  or of no devices refused; the end of a job the pool does not hold refused, the second end of one
  job too, and nothing logged for either; a tolerance, a dtype, a pin to a member, a rate need for
  an arriving or a running job, a chain kept together and a second job of one name each refused with
  its reason; an unmeasured cost estimated as the slowest measured, flagged; a device leaving taking
  nothing with it; past 500 candidates, greedy placement of twelve parts on four devices in under a
  second.
  `plan` makes the record `submit` would, on a pool at time 0 and on one whose time has moved with a
  job waiting, and leaves the pool as it was; a time earlier than the pool's is taken, logged as
  given and moves nothing back; of two offers for one device given to a new pool, the later stands;
  `describe` shows arrangements, waiting times, the lower trust, priorities held to their ceilings
  and every version of each format the pool reads.
  Every prefix of a 24-change run replays from its ledger to the same description and records, in
  memory and through its lines; a ledger names the version of `mag-mortar` that began it, and keeps
  the stamp of each submission; a ledger of version 1 replays to the records it logged, and so does
  an end of a job the pool did not hold, logged before the pool refused one; an altered score or
  choice is found at its entry; every float reads back to its bits, run alone so that no other
  crate's features reach `serde_json`.
  `mag plan` on the example pool and graph prints `plans/example.txt` byte for byte (a test, and CI
  through `cargo run`), and so do the same files as version 1 wrote them, and gives its stated exit
  status for a graph that fails its check, a pool file of another format, a missing file and a job
  that would wait; `mag-mortar` without `files` depends on `mag-by` alone (CI).
  Forty-eight planted mutants each failed at least one of these tests; the levels, the stamp, the
  start file and the reading of version 1 added 43 more (2026-11-24), and the refused end 2 more
  (2026-11-25), each failing at least one, run one crate at a time.
  What the pool asks of its host (2026-11-25): `wants`, while jobs wait, a device of the memory a
  job wants more of, of the backend a part is pinned to and the pool lacks, of a member trusted as
  far as data no member may hold is kept, and meeting a tolerance class and computing a dtype no
  device does (opaque bytes asking nothing), one replicable copy rather than the job, one group
  rather than the job when the pool holds the rest, and the whole job when it does not; a device of
  that kind joining placing the job; a kind's trial device taking only what the kind names, its
  trust, tolerance classes, dtypes and backend, so that no smaller kind is credited with a job it
  could not take; of equal gains the smaller kind, by memory, then trust, then no backend before one
  named and the backends in order, whichever job arrived first, and a higher priority or a longer
  wait at the time of asking winning over size; nothing wanted while nothing waits, for a job pinned
  to a member the pool lacks, for one stamped to a device that left, for one the loop would place on
  the pool's own devices by the time of asking, and no kind made from a placed job; `gives_back`,
  each member but the coordinator that has held no part for the idle time, exactly at it, longest
  idle first and then by name, idle counted from when a part left it, from when its first device
  joined, and from the pool's time for a change told late, a second device not starting it again, a
  member with no device left not given back and one joining again started anew, the coordinator
  never given back; the asks the same after `Pool::replay`, in memory, through the ledger's lines
  and at every prefix.
  Of 35 mutants planted by hand on the kinds tried, their order, the trial device, the gain, the
  idle members and when each last held a part, all 35 failed at least one of these tests (two lived
  at first, and the last two tests were written for them), run one crate at a time.
  Past 500 candidates, where the loop places part by part (2026-12-04, `cargo test --locked -p
  mag-mortar`, 111 green): the recipe's MLP of seven parts of 16 MiB, its MLX device gone, asking
  for an MLX device of 64 MiB, which places it whether its id sorts first, between or last among the
  pool's devices, where one of 32 MiB places it only last and one of 16 MiB nowhere; a device of 64
  MiB placing a job first in order and not last, the kind grown to the memory of every waiting part,
  112 MiB and not its double, a job waiting for a device that left counted in it too; of two jobs
  waiting, a device of 32 MiB for one of them asked for rather than one of 160 MiB that places both,
  gaining more last in order and less first, the least gain over the places counting.
  Of 10 mutants planted by hand on the places tried, the growth, its bound, the gain counted, the
  order of the kinds grown and the check that the device is given a part, all 10 failed at least one
  of these tests, run one crate at a time.
  Which device the pool gives up when its host takes one back by need (2026-11-25, `Pool::give_up`):
  the device whose jobs lose least, a job on it placed again where the loop places it on the leave
  (a quarter of its rate on a slower card) or waiting when nothing has room, at its priority; losing
  the fastest device weighed on the pool's scale as it is, not on the slower best rate the pool
  would have without it; a waiting job placed in the room a leave frees counting, at its priority
  grown by its wait at the time of asking; only the devices the kind admits weighed, by trust,
  backend, memory and tolerance class, whatever they cost; of equal losses the least memory, then
  the device's id; a member exactly at the deadline in time and a moment less too slow, a member the
  pool was never told of meeting no deadline, a deadline below 0 or not a number meeting none,
  nothing of the kind and an empty pool unmet, each with the devices too slow; the coordinator's own
  devices after every other member's, whatever they cost, and given up when only they are of the
  kind; the pool left as it was; the choice the same after `Pool::replay`, in memory, through the
  ledger's lines and at every prefix.
  Of 21 mutants planted by hand on the devices weighed, the deadline, the loss, its scale, the time
  of asking and the order, all 21 failed at least one of these tests, run one crate at a time.
  A pool that follows a ledger another version wrote (2026-11-25, `Pool::follow`): begun at its own
  time from the members, each at the lowest trust it was reported with, the devices that joined and
  have not left, and the jobs submitted and not ended, submitted again in the order they arrived,
  each placed and waiting from 0, an ended job not; its header naming the ledger it follows and this
  version; its ledger replaying by itself to the same lines; a job this version refuses (a stamp of
  ceiling 0) left out and returned with why; a ledger of no entries followed by its header alone.
  Of 6 mutants planted by hand on what is followed (a leave, an end, a lowered member, the ledger
  named, a job refused, the time begun at), all 6 failed at least one of these tests, run one crate
  at a time.
- The list-of-machines recipe plans (`examples/machine-list`): a pool file written by hand for three
  machines, a CUDA card and a CPU on one, a ROCm card and a CPU on another, MLX on the third, with
  no costs, and `mag plan` on the example graph prints the kept `plan.txt` and exits 0 — `cargo test
  --locked -p mag-mortar --features files --test plan_command`, 9 green, and CI, which runs the
  command as the recipe gives it (2026-11-25); and in Docker on CPU, built from
  `rust:1.97.1-slim-bookworm` and run on `debian:bookworm-slim` under Docker 26.1.5 on x86-64, the
  same bytes (2026-11-25, by hand; Docker on the forge's runner is not tried).
  The exact parts go to the CPUs, the classifier to its pinned CUDA card, and the model's two
  blocks, with every cost the same estimate, to the first of the two tied cards in name order, the
  plan's band ±100%.
  Planning only: nothing starts on a machine, and nothing crosses a network.
  By hand on one x86-64 machine (2026-11-25), the release binary as the recipe's three members on
  loopback, each start file holding its pool file: the coordinator's door gave the status of three
  members and five devices, placed the example graph where `plan.txt` does and wrote it to the
  ledger, gave its status with the job, ended it, refused ending it again with exit 4, and with the
  coordinator stopped the command failed at once with exit 5; nothing ran on any member.
  Again by hand (2026-11-25, the release binary, the same three members on loopback): `status` ended
  its line with `wants no device; would give back no member`; the example graph with each of the
  model's blocks at 20 GiB waited, and `status` then wanted a device of 40 GiB, of a member at
  `owner`, meeting `bf16` and computing it; with the coordinator's `idle_seconds` 10, `status` 10 s
  after the members joined would give back `server, laptop`, with the example job placed no member,
  and 10 s after its end `laptop, server`.
  Again by hand (2026-11-25, the release binary, the same three members on loopback): `take-back
  '{}' 10` gave up `laptop/0`: of the two members that give a device back within 10 s, the laptop
  and the coordinator, whose devices come last; and the laptop said it gave it back and stayed a
  member with none; `take-back '{}' 1` was refused with exit 4, listing the four devices whose
  members take longer; a CUDA device of 64 GiB was refused as no device of the kind; with the
  example graph then placed, `take-back '{"backend":"flex"}' 60` gave up `server/1` rather than the
  coordinator's CPU, and the loop placed the job's `decode` copy and `count` on `workstation/1`;
  SIGTERM then ended every member, each told its leave was recorded, the laptop's writing nothing to
  the ledger.
- `mag-mar`'s link holds two members to their pool's own certificate authority over TCP with TLS 1.3
  on loopback — `cargo test --locked -p mag-mar`, 92 green (2026-11-25), and CI: two members
  authenticate each other by certificates the pool's authority signed, each knowing the other by the
  member its certificate names and that certificate's serial, and exchange `mag-by`'s words; either
  may dial; refused, each with its typed reason, a member of another pool at the end that dials and
  at the end that answers, a certificate signed by a member instead of the authority, a member other
  than the one expected at either end, a certificate naming two members expected (one naming exactly
  one of them taken as that one), a dialler with no certificate and one offering only TLS 1.2; a
  name a certificate cannot carry exactly refused before dialling; the whole opening bounded by one
  deadline, so that a peer sending nothing, or a byte every 100 ms, is given up at it, at either
  end, and reported as the opening timed out, with the time it had and the end that was dialling or
  answering, while an opening refused or dropped is reported as before, and an open channel no
  longer bounded by it; the connections an end answers opened each on a thread of its own, so that
  behind five peers that connect and say nothing a member's channel opens within a second, by
  `accept_any` and by `accept`, and a member joins the coordinator within five, where taking one
  connection at a time held each for the deadline, 10 s; at most 64 openings held at once unless set
  (`TlsLink::with_answering`), a connection past them closed at once and a member's taken once one
  of them has gone; an opening no caller takes by its deadline given up, and a refusal returned
  before a failure of the opening, as before; an end dropped after it answered freeing its address,
  and settings changed after an accept applying to the next connection; a certificate issued again
  has a new serial, which the link reports; credentials read from a start file and refused when the
  authority did not sign them or they name another member; two jobs' channels between the same two
  members interleaved without either hearing the other, one closed while the other runs, and a
  channel dropped unclosed found cut short; a channel split into a sending half and a receiving half
  on threads of their own, both ends sending 64 MiB at the same moment on one channel and both
  bodies arriving byte for byte within a time limit, each half measuring its own way, closing one
  half closing that way only, and a sending half dropped unclosed found cut short while its
  receiving half lives; every open channel's sockets at both ends watched by TCP keepalive as set
  (10 s, every 5 s, three probes, unless set; or none), and a live peer that reads nothing for twice
  keepalive's limit keeping its channel (a bound on unacknowledged data, `TCP_USER_TIMEOUT`, cut it,
  so none is set); with a limit on silence set, a peer that holds its end and does nothing given up
  at it, the channel ended both ways so that a send waiting on the same peer ends too, and silence
  counted from the last bytes received, not from the receive; a peer gone without closing, its
  socket reset, ending a receive and a send waiting on it; dialling inside the opening's deadline,
  an address that drops packets given up at it, each address tried in turn while time is left, and
  two that drop packets sharing one deadline; a key file named by a start file refused on Unix when
  its group or others may read, write or run it, the certificate's mode not checked; a certificate
  past its end refused as credentials and on a new channel, and a channel open when it ended
  carrying on; a 64 MiB tensor byte for byte, with its rate measured at each end and per member;
  messages framed with a header of at most 1 MiB, refused one byte over, a stream ending between
  messages closed and inside one cut short, a body read whole into a buffer of its length before the
  next message, and a channel's opening refused for another wire version or another job.
  `mag-by` with the start file holding the pool's authority certificate and the member's certificate
  path in place of each peer's public key, and the link's words (`Open`, `Tensor`, `WIRE_VERSION`):
  85 green then, and its default build still `no_std` with no dependencies.
  Of 30 mutants planted by hand on the refusals, the framing's boundaries and the opening's
  deadline, 29 failed at least one of these tests; the one that lived lets the TLS handshake take a
  dialler with no certificate, which the link then refuses as having none.
  Of 15 more, planted on the halves' lock, keepalive, silence, a reset, the dial's deadline, the key
  file's mode and a certificate's end, all 15 failed at least one of these tests.
  A 4 GiB tensor over loopback on one channel arrived byte for byte at 1.25 to 1.42 GB/s on an
  x86-64 desktop CPU under WSL2, not idle, the process holding at most 104 KiB more than before
  sending (`loopback` example, three runs, 2026-11-25).
  `certs` made an authority and four members' certificates, and issued one again from the same
  authority.
  `certs help`, the crate's README and the recipe say what a pool that outlives a member's 365-day
  certificate finds, and how to issue again with `certs add`.
  The member program's skeleton, `mag-mar`'s binary, run as a process of its own with `MAG_START`
  against a stand-in coordinator in the tests: it binds its start file's `listen` address and
  answers there, or with none dials only; it opens a control channel to the coordinator for no job,
  as the member its certificate names, and joins with itself as its start file describes it and its
  own devices' offers; on SIGTERM it says it leaves, and exits 0 once the coordinator closes the
  channel; when the coordinator stops answering, it exits 0 at its deadline, within its
  `give_back_seconds` (2 s in the test) and not before it has waited most of them; when SIGTERM
  comes while it is still opening its channel to a coordinator that never answers, it exits 0 at
  once; the coordinator's member binds, dials no one and exits 0 on SIGTERM; without `MAG_START`, or
  with a key file others can read, or with a time to give back below 0 (its start file refused) or
  too long to wait (2^64 s or more, which the start file's reader takes), it exits 2.
  Of 18 more mutants, planted by hand on the start file's `listen` and its coordinator checks, the
  control channel's name and words, binding, joining, leaving, the SIGTERM handler and its deadline,
  all 18 failed at least one of these tests or `mag-by`'s.
  The coordinator, the same binary on the member its start file names as coordinator, run with
  members as processes of their own (2026-11-25, `cargo test --locked -p mag-mar`, 58 green): it
  begins the ledger at its start file's `ledger` with its own member and devices, and refuses,
  leaving it as it is, a file already there (exit 2); it takes a control channel from any member the
  pool's authority signed a certificate for (`Link::accept_any`, which refuses a certificate naming
  two members and one of another pool); it records two members' joins, one entry per device, each
  member at the lower of its own trust and the one its listing gives, and a member its start file
  does not list at `outside` whatever it says; a member that leaves on SIGTERM has the leave of each
  of its devices in the ledger as it exits, within its `give_back_seconds`, and the ledger replays
  through `mag_mortar::Pool::replay` to the same lines; it refuses, ending the channel unclosed, a
  join naming another member than its certificate, offering another member's device, on a job's
  channel, as the coordinator itself, a second time on one channel, and for a member joined on
  another channel; a member with no offers is recorded nowhere and its leave answered at once; a
  member killed is recorded as left; on its own notice it records its own device's leave and exits
  0; on Linux, with its files held by `prlimit` to the ledger's size, a leave whose line cannot be
  written is never acknowledged and the coordinator exits 3.
  A member that joins later is taken at `outside` until how far it is to be trusted is settled.
  Of 21 more mutants, planted by hand on `accept_any`, each check of a join, the trust and time to
  give back a member is recorded at, writing the ledger before a leave is acknowledged and a ledger
  failure stopping the coordinator, one entry per device, a member gone or with no offers, the
  coordinator's own leave, a ledger already there, a job's channel and a refused join's ending, all
  21 failed at least one of these tests, run one crate at a time.
  The door, the coordinator's local socket, asked by `mag-mar door` as a process of its own against
  the coordinator with members joined as processes (2026-11-25, `cargo test --locked -p mag-mar`, 65
  green): the status before, the pool as one virtual device; a job submitted with its stamp, placed,
  its `Change::Submit` with the stamp in the ledger as the command has its answer and the answer's
  record the ledger's; the status showing it where the answer said; its end in the ledger as it is
  answered; the ledger replayed by `mag_mortar::Pool::replay` to the same lines and to the status
  the door gave after the submission and after the end; the socket of mode 0600, removed on the
  coordinator's notice; a job that waits answered with exit 3; a second job of one name, a stamp of
  ceiling 0 and the end of a job the pool does not hold refused with exit 4 and nothing written; a
  line that is no request, and one longer than 64 MiB, answered as unreadable, the door then reading
  what still comes until the asker closes, a mebibyte more, so that the answer does not end in a
  reset; six submissions at once while two members join, every line whole and the ledger replayed to
  the same lines; the command failing at once with exit 5 with nothing at the door's path and at a
  socket no one answers; a second coordinator at the door refused with exit 2 before it begins a
  ledger, by the door's lock with the socket moved away and by the socket answering with the lock
  removed; a door a killed coordinator left replaced; something other than a socket at the door's
  path refused and left; an argument other than `door` refused; on Linux, with the coordinator's
  files held by `prlimit` to the ledger's size, a submission whose line cannot be written never
  answered, and the coordinator exiting 3.
  Of 25 more mutants, planted by hand on the door's words, answering before the ledger is written,
  the door opened before the ledger, each refusal, the status, the answer's record, the socket's
  mode, the lock, the live socket, a path that is not a socket, removing the door, the command's
  exit statuses, its failing at once, its stamp and its arguments, the limit on a request, and the
  answer's end, 24 failed at least one of these tests, run one crate at a time; the one that lived
  makes the directory the socket is first bound in 0755 rather than 0700, which no test can see,
  since the directory is gone before the coordinator serves the door.
  The pool's asks in the door's status (2026-11-25, `cargo test --locked -p mag-mar`, 66 green), the
  coordinator run with two members and an idle time of 0: before any job, no device wanted and both
  members offered back, never the coordinator; a job pinned to CUDA, which no member offers, asking
  for a CUDA device of its memory, of a member at `owner` as its input is kept, meeting its
  tolerance class and computing its edges' dtype, a device the pool does not have; a job placed
  taking its member out of those offered back; the command's line for a person ending with both; the
  ledger replayed to the same asks.
  Of 4 more mutants, planted by hand on the status's asks, the start file's idle time, the
  coordinator's own member and the command's line, all 4 failed at least one of these tests, run one
  crate at a time; with `mag-by`'s 7 on `DeviceKind` (each field of `admits`, an empty list written,
  a `null` trust taken), all 7 failed at least one of its tests.
  Taking a device back by need at the door (2026-11-25, `cargo test --locked -p mag-mar`, 71 green),
  the coordinator and members as processes: any device, with a job placed, the laptop's, holding
  nothing and offering least memory, its leave in the ledger as the record the door answers with and
  exit 0, the laptop told and saying it gave it back before the 10 s deadline, staying a member with
  no device until SIGTERM, and no second leave written then; a device of 16 GiB, the server's first,
  which holds the job, at no loss, the job placed again on its second, and the ledger replayed to
  the devices the door shows; a need of a backend no device offers, and one no member meets in 1 s,
  refused with exit 4, with the devices too slow, and nothing written; a take-back by name, of a
  device or of a member, refused; a kind or a deadline the command cannot read refused with exit 2;
  with no other member, the coordinator's own device given up and not recorded again on its notice;
  a member held by the test that says nothing, the leave in the ledger as it is told, the door
  answered at the 2 s deadline as not given back, and its late word only noted; a member that leaves
  instead, answered at once as given back, with its other device's leave and not the first's again;
  of two devices holding nothing, a member's larger one given up before the coordinator's smaller
  one; against a stand-in coordinator, a member told to give back another member's device giving
  back only its own; the command's wait beyond a take-back's deadline.
  Of 19 more mutants, planted by hand on writing the leave before the member is told, each refusal,
  the coordinator's own device, the devices a member joined with, telling the member, the deadline,
  the member's word and its leaving, finding the member that holds the device, the coordinator's
  devices last, the member's offers and its word, the device it does not offer, the command's wait,
  its deadline, its exit status and its line, all 19 failed at least one of these tests (one lived
  at first, and the last test was written for it), run one crate at a time; with `mag-by`'s 5 on the
  new words (the refusal's words, the answer's `given_back`, the word's deadline), all 5 failed at
  least one of its tests.
  Answering each connection apart (2026-11-25, `cargo test --locked -p mag-mar`, 76 green): of 8
  more mutants, planted by hand on the handshake run on the accepting thread again, no limit, a
  place never freed, the end dropped without stopping its thread, settings not taken up after an
  accept, an opening's failure before the refusal, and a timeout not sorted on the opening's thread
  or at the caller, all 8 failed at least one of these tests, run one crate at a time.
  A coordinator that stops and is started again (2026-11-25, `cargo test --locked -p mag-mar`, 91
  green), the coordinator and members as processes: killed with SIGKILL with two members joined and
  a job placed, the members run on and dial again, the door fails at once with exit 5, and the
  coordinator started again on the same ledger and address replays its entries, each record as
  logged, the members join again within their grace with nothing written, and the door's status is
  the pool as before, the job where it was; the ledger then goes on and replays to the same lines; a
  last line cut short dropped and said, the file cut back to its whole lines and the next line after
  them; a ledger whose header names another version kept as `.1`, a new ledger of this version
  following it with the members and devices as they were and the job it held submitted again and
  placed where it was, the ended one not, and started again on that, replayed; a ledger of this
  version that does not replay, a file that is no ledger, an empty one, a header cut short and lines
  that are not text refused with exit 2 and left as they are; a second coordinator on a ledger
  another one writes, at another door, refused; started again with a device of its own offered
  otherwise and one new, both recorded, and a member that does not come back recorded as left at the
  end of its grace, counted from when the ledger was taken up; a member whose channel is cut joining
  again within its grace keeping its device with nothing written, past the end of the grace it had
  too, back with another device in place of its first the first leaving and the other joining, and
  gone past its grace its leave recorded at its end, 5 s, not before; a member killed recorded as
  left only then; a join told `Joined` only once written, on Linux with the coordinator's files held
  by `prlimit` to the ledger's header, the coordinator exiting 3 and the member never told; a join
  refused for good closed without `Joined`, one refused for now cut short; against a stand-in
  coordinator, a member whose channel is cut before or after `Joined` dialling again within 2 s with
  the same offers, one whose join is closed without `Joined` dialling no more and exiting 0 at once
  on SIGTERM, and one that cannot reach the coordinator waiting 0.25, 0.5 and 1 s between dials, the
  waits doubling up to 2 s.
  Run by hand on the release binary with the recipe's three members on loopback: the coordinator
  killed and started again took up its ledger, both members joined again with nothing written, and
  the status was the same.
  Of 28 more mutants, planted by hand on the grace, its least, its end, a member back within it, the
  members awaited on taking up, the coordinator's own devices, what a join writes, `Joined` and when
  it is said, refusals closed or cut, cutting a torn line, the entries counted as written, which
  version replays, a replay refused, the ledger followed and its copy, the lock, a member dialling
  again, stopping on a refusal, waiting for `Joined` and its waits, 27 failed at least one of these
  tests (one lived at first, a first wait of 0, and the last test was written for it), run one crate
  at a time; the one that lives stops a member whose channel the coordinator closes after `Joined`,
  which no coordinator does except to acknowledge a leave.
  With `mag-by`'s one on the word's name, it failed its test.
  A door's path longer than its socket can be bound at with `.new/s` added, 101 bytes on Linux (97
  on macOS, from the platform's socket address), refused before anything is made, and one of exactly
  that length served (2026-11-25, `cargo test --locked -p mag-mar`, 92 green); of 3 mutants planted
  by hand on the check, its bound and the limit, all 3 failed that test, run one crate at a time.
  On macOS a connection the other end reset is a reset there too: macOS answers EINVAL to a socket
  option set after a reset (on an Apple M6, `SO_RCVTIMEO` and `TCP_NODELAY` each did, the read after
  them `ECONNRESET`; after an orderly close, neither), and holds the reset as the socket's pending
  error, which the opening's timeouts met once in five runs; an EINVAL with an error pending is
  taken as that error, one with none stays as it came, and `cargo test --locked -p mag-mar --test
  link` passed 34 of 34 three times there and the opening test 40 of 40 (2026-12-04); the lib's test
  of it failed both with every EINVAL taken as a reset and with none.
- `mag-mar`'s coordinator tells each member what is placed on it, and a member takes a job's channel
  only from a member placed with it, on the certificate it joined on — `cargo test --locked -p
  mag-mar`, 96 green, and `cargo test --locked -p mag-by --all-features`, 94 (2026-11-26): a job of
  two parts pinned to two members, each told `Control::Placed` with the job's arrangement and the
  other member, where it answers (the join now says so) and its certificate's serial, and told an
  empty one when the job ends; a member program taking the job's channel from the other on that
  certificate and closing it, no part running yet, and refusing, cut short, a job not placed there,
  the same member on another certificate, a member holding no part, and a control channel; a member
  that left refused on the certificate it left on, for good, and taken on a new one;
  `WIRE_VERSION` 2.
  A member whose own close fails after its leave is sent is held to the coordinator's close by a
  unit test, which fails on the earlier rule.
  Of 7 mutants planted by hand, on each of the three checks a channel passes, the ended lease, the
  announced address, the empty view and the failed close, all 7 failed a test, run one crate at a
  time.
  Not kept across a restart: the certificates members left on, which wait for ledger version 3.
- `mag-mar` runs a job's parts on the members they are placed on, one item per step, and counts each
  result once; a member taken back stops at its step boundary and the job goes on elsewhere (mag-mar
  milestone, merged 2026-12-03 at 2dfde86) — in CI's runner image (azura-ci:latest), the mag
  workflow green at that commit: `cargo test --locked -p mag-by` 104, `-p mag-mortar` 107, `-p
  mag-mar` 149, then mag-mar's suite 30 times with no failure; and recipe 1c,
  `examples/machine-list/three-containers.sh`, three containers on CPU (`rust:1.97.1-slim-bookworm`
  built, `debian:bookworm-slim` run, Docker 26.1.5 on x86-64, 2026-12-03, by hand): two jobs of 3000
  items of `split` then `sum`, the server sent SIGTERM with 419 of `tally-a`'s 3000 results in,
  exited 0 in 0.38 s, the workstation ran the other 2578 sums, every result the sum worked out in
  Python bit for bit, each of the 6000 once in the ledger and none from the server after its leave.
  What the tests hold besides: a coordinator killed mid-job and started again counts the results in
  its ledger and runs only the items without one; a blob a member's parts read is fetched again
  until kept; a submission that gives a blob a level below one the pool kept it at, as an input, a
  weight or a result, is refused (`BelowKnown`), before and after a restart; a ledger the current
  loop wrote replays (`tests/kept_ledger.rs`).
  Throughput is not measured: the units take microseconds.
- After parts run (the follow-up issue to the mag-mar milestone), `mag-mar` ends a job whose part
  fails as failed, with its reason at the door and after a restart, taking the failure only from the
  member the part runs on, of a runner started on the job's arrangement now, at one of the pending
  items it was given; a member joining below blobs it fetched removes them, the directory synced
  once, and the ledger records that it held them; a blob whose level no ledger gives, or one in the
  store under a lost followed ledger, or one another door connection is still reading in, is taken
  at `owner` at the door; a job's items are said once on a channel (the word after the first about 1
  KiB at 3000 and 100 000 items, where it was 0.7 and 24.3 MB every time); items go in and results
  come out at the door as safetensors files of one tensor, raw bytes inside, a part reading each
  item in its shape and its outputs held to a shape that fills them — mag-by 104, mag-mortar 108,
  mag-mar 173 green in release on the CUDA machine at `f18081e` (2026-12-03), and the mag workflow
  in the runner image there, every step green, mag-mar's suite 30 times with no failure; recipe 1c
  in three containers on CPU at that tree: `tally-b`'s 3000 items handed in in 0.58 s while
  `tally-a` ran, placed on the device left, every result read back from its safetensors file bit for
  bit, each of the 6000 in the ledger once.
  Mutants planted by hand: 13 on the items, 15 on the review's fixes, all caught.
- What one member sends another is held by the sender until the receiver says it took it (the issue
  on a tensor lost after the settle wait): a channel refused at its opening, closed on a tensor
  refused after the settle wait, or lost, is opened again with the fetch's backoff and what it held
  sent again in order, while what is placed sends that edge to that member; a tensor whose edge goes
  elsewhere, whose item has its result, or whose part moved off the sender, is dropped and said —
  mag-by 105, mag-mortar 108, mag-mar 177 green in debug on the CUDA machine at `8c0440c`
  (2026-12-03); the mag workflow in the runner image there, every step green, mag-mar's suite 30
  times with no failure; the `member` test binary 4 copies at once pinned to 2 CPUs, 5 rounds, 20 of
  20; recipe 1c in three containers on CPU at that tree, each of the 6000 results in the ledger
  once.
  The cause, shown with the server's `Placed` delayed by hand in a scratch copy: a member not yet
  told it runs the part refused the channel at its opening, after the sender's `open` had returned,
  and the sender wrote the tensor without error; main loses the item at 300 ms, this tree passes at
  300 ms, 1 s and 3 s.
  Mutants planted by hand, all caught: held tensors dropped at a refusal, the receiver's count never
  said, no wait after a channel that held nothing, a count past what was sent taken, a tensor with
  no pending item sent.
- A receiver says why it refuses a channel or a tensor before it closes the channel
  (`mag_by::Refused`), whether a word from the coordinator could lift it, and the submission it
  judged by: the sender sends again what a refusal until told held, and a refusal no word lifts,
  judged by the sender's own submission, fails the part at its item, so that the job ends as failed
  and the door says why.
  An outbox holds at most 16 tensors or 64 MiB of them, a larger tensor alone, and a member given
  notice leaves only once what its outboxes hold is counted, or 1 s has passed — mag-by 106,
  mag-mortar 108, mag-mar 187 green in debug on the CUDA machine (2026-12-04 UTC); the mag workflow
  in the runner image there, every step green, mag-mar's suite 30 times with no failure; the
  `member` test binary 4 copies at once pinned to 2 CPUs, 5 rounds, 20 of 20; recipe 1c in three
  containers on CPU, each of the 6000 results in the ledger once, the server stopped mid-job exiting
  0 in 0.39 s.
  The notice test holds the last count back 300 ms while the member has its notice, and the
  coordinator records no leave until the count comes.
  Mutants planted by hand, all caught: every refusal taken as until told, every refusal taken as
  final, the byte bound dropped, the flush removed, a final refusal taken with nothing sent and not
  counted.
- A receiver counts a tensor for a later item than the one its job's runner there is on only once
  the runner reaches it (the issue on a receiver's unbounded mailbox), so that what it holds ahead
  of its runner is bounded by its senders' outboxes, 16 tensors or 64 MiB from each, a larger tensor
  alone, across a change of the job's arrangement too, and nothing the item at hand needs is held
  back: two tensors one item takes, larger together than 64 MiB, both arrive in whichever order they
  are sent.
  A sender that sends on a channel more uncounted than an outbox holds has the channel refused for
  good before the tensor's body is read: a peer speaking the wire itself grows the receiver no
  further.
  The counts, said by a thread of each channel's own, are always of the first tensors sent on it; a
  result is counted at once.
  Each tensor says the arrangement of its job its sender's runner runs under (`Tensor::arrangement`;
  the arrangement-number issue), the number the coordinator tells with the work: the place in the
  ledger of the entry that last changed where the job's parts are (`Pool::arranged`), so the same on
  every member and from a coordinator that took up the ledger.
  A receiver judges a tensor for a part by it: its own, taken into that arrangement's mailbox; an
  earlier one, counted at once and dropped; a later one, refused until told, once it has waited 2 s
  to be told it.
  A mailbox is one arrangement's, closed, what it kept counted, when the member is told another, and
  within one a runner only goes forward: a tensor sent again for an item the runner passed or took,
  or while one is held for it, is counted at once (or with the one held) and dropped.
  A refusal no word lifts says how many tensors the receiver took on the channel before the one it
  refuses (`Refused::taken`), and the sender fails the part that made that one, at its item.
  Wire version 2, open, gains the three fields; the ledger is unchanged — mag-mar lib 97, link 34,
  member 73, mag-by 106, mag-mortar 112 green in debug on the CUDA machine (2026-12-04 UTC): a real
  receiver held at item 0 by a stand-in that withholds its input counts 1 of the 17 tensors another
  stand-in sends it as an outbox would, 2 once let go to item 1, then 40, and every result once; a
  real sender to a receiver held so stops at 18 steps of its part (one counted, 16 held, one made),
  at 23 once the receiver reaches item 5, and at 3 with tensors of 40 MiB; two tensors of 40 MiB one
  item takes, sent in the reverse of the order taken, done well within the 60 s the test allows; a
  real receiver told a change 5 s after a stand-in upstream began to send under it refuses what it
  sent until it is told, saying the two numbers, its old runner taking none of it, then takes it
  sent again, after counting at once and dropping one sent under the arrangement before, and the job
  ends done, each result once; a coordinator killed mid-run and started on its ledger tells the same
  number, and the member's runner goes on, never started again; a refusal for good of the third
  tensor sent, none counted, fails the part at item 2 and the door says so.
  Mutants planted by hand, each caught: a later number taken at once, an earlier one kept, the
  number not compared (the judgment's unit test and the told-late test), a mailbox shared across
  arrangements (the lib's tests hang, ten in `tests/member.rs` fail), the first uncounted tensor
  blamed for a refusal of a later one (the outbox's unit test and the door's), every job given a
  move's place (`mag-mortar`'s), the coordinator telling the ledger's length (the restart and
  told-late tests), every tensor counted as it is put (the held receiver and both held senders),
  `reach` waking no counter, a resend put over the one held, which lived until the mailbox's test
  sent other bytes, a resend of an input taken kept, a mailbox made for an arrangement not this
  member's, and what the runner passed kept (the mailbox's and the counter's unit tests).
  The outbox's guard on the submission a refusal was judged by has a test where it applies: a
  refusal no word lifts, judged by another submission than the runner's, ends the channel, said as
  another submission's work, and fails nothing; with every such refusal taken as final, whatever its
  submission, that test fails.
- `mag-mar` carries units over `dash-mag`, `linear`, `relu` and `add` v1, one backend a build
  (`flex`, `cuda`, `rocm` or `mlx`, passed to dash-mag; `mlx` on macOS only, the others off it),
  weights as blobs by hash; a member built for a backend runs on the one device its start file lists
  for it, of that backend, chosen by its index before anything touches it, and refuses to start on a
  second device, another backend's or one the backend refuses (on every backend an index it has not,
  on CUDA and ROCm one past the cards the process sees, as `dash_mag::use_device` counts them with
  no context made on any; on CUDA a card that would run f32 products in TF32 while
  `CUBECL_CUDA_TF32` is unset; `0` keeps them IEEE), or a device that runs f32 products in TF32 all
  the same, on CUDA with `1` and on MLX unless `MLX_ENABLE_TF32=0`
  (`dash_mag::f32_products_in_tf32`), if it is listed with `exact` or `f32`, which TF32 does not
  meet, saying as it starts that it runs them in TF32 when listed with neither, with its offer no
  more memory than the backend reports (`dash_mag::device_memory`: CUDA and ROCm through CubeCL, MLX
  its recommended working set, Flex none); a job runs across three machines with each layer pinned
  to one's kind (recipe 1d); and a job of units over tensors handed in at the door with its items
  and weights runs to its results, each bit for bit what the test works out in integers and counted
  once in the ledger (`tests/backend.rs`, on Flex in CI; its weights given to `linear` in another
  order, and `linear`'s output sent with its input's shape, each fail it) — `cargo test --locked -p
  mag-mar --features flex` lib 95, backend 6, link 34 green on x86-64 (2026-12-04), and without a
  feature lib 88, link 34, member 65 (the member tests' pool gives the server two devices, which a
  build with a backend refuses); with `cuda` on an RTX 5070 Ti lib 95, backend 5 (the TF32 refusal
  among them), link 34, and on 2026-12-04 UTC lib 96, backend 9 (the two TF32 tests and the card it
  has not among them; before, a member listed with `workstation/63` exited 101 on a panic in
  CubeCL's device thread, and the tests without the TF32 check or the card count fail); with `mlx`
  on an Apple M6 lib 95, backend 5, and on 2026-12-04 backend 8 (the two TF32 tests and the job
  among them; MLX 0.32.4, whose `MLX_ENABLE_TF32` unset gave a 512 × 512 f32 product 8.4e-2 off
  f64's, against 5.3e-5 at `0`); with `rocm` lib 95 on a Radeon AI PRO R9700 under WSL2, before the
  start checks; of mutants planted by hand, 17 of 17 on the units killed (2026-12-03), and 10 of 10
  on the cap and the start, 8 on Flex and the 2 Flex cannot see (no tensor made at start, the offer
  left uncapped) on CUDA, the 8 again on Flex on 2026-12-04 UTC, when two more on the start passed
  every test there: a tensor made with no device listed, which Flex cannot refuse, and the start's
  tensor made before the choice (below); recipe 1c's three containers run a 3000-item MLP on Flex
  beside the two sums, bit for bit, each member naming its device as it starts (2026-12-04 UTC, with
  the start checks); and on 2026-12-03, by hand, the three machines over one WireGuard mesh (two
  under WSL2, ports reached with nothing to open) ran `examples/machine-list/three-machines.py`'s
  MLP, 2000 items of 128 f32, three `linear` layers pinned `cuda`, `rocm`, `mlx`: the Mac sent
  SIGTERM with 261 results in, the job waited, every part `waiting`, and was placed as before when
  the Mac joined again on a new certificate; 2000 results, each once in the ledger, the one item in
  flight run again from `split`; each result within the bound below of the same graph run on Flex
  and of Python's in f64, the largest difference 2.2e-7, 4.8e-5 of the bound; 190 of the Flex run's
  bits.
- A unit of one's own runs in a pool: a program over `mag-mar`'s library, `mag_mar::program` given a
  registry with its units besides the built-in ones, is the whole member program, door included, and
  `mag-mar`'s binary is that with the built-in units alone (step 1 of M-1's rest, the issue on M-1's
  remaining items); `unit::no_weights`, `one_f32` and `f32_input` are public for such units, and
  `examples/own_units.rs` is such a program with `square` v1 — `tests/own_units.rs`, which runs
  without libtest's harness so that its binary is also that program: in a pool whose coordinator
  runs `mag-mar` itself, a job of `split`, `square` and `sum` waits, its place for `square` on the
  coordinator's device removed for a unit its member does not carry, until the program joins saying
  it carries `square`; then each of 4 results is its item's sum of squares bit for bit, `square` ran
  on that member alone, once an item, and each result counted once; and the program as coordinator,
  alone, runs the job on its own device.
  `cargo test --locked -p mag-mar` lib 97, link 34, member 73, own_units 2, and with `flex` lib 104,
  backend 6, link 34, own_units 2, green in debug on the CUDA machine's CPU (2026-12-04 UTC).
  Mutants planted by hand, each caught: the join saying the built-in units instead of those given
  (the first test), a member's runners making parts from the built-in units (the first), and the
  coordinator's (the second).
- A coordinator killed while a member's parts run, and started again on its ledger at its address,
  takes them up where they are, and a member's steps reach the ledger once (step 5a of M-1's rest;
  mag.md 8.8, rule 4, for steps): the coordinator says how many of the steps a member said on its
  control channel are written and synced (`Control::Recorded`, wire version 2, closed with M-1), the
  member keeps each step until then, and those it could not say, and says them again at its next
  join in the order run, and the coordinator records the same word from the same member once —
  `tests/restart.rs`, its binary a program of one's own carrying `slow` (40 ms a step, each step
  written down), every part on the member: killed once 5 of 40 results are in, the door exits 5
  while it is down, the member's steps go on meanwhile, and after the restart each of 40 results is
  right bit for bit and counted once across both coordinators, each item's step ran once (no runner
  started again), each step is in the ledger once, and a job no member can run still waits with its
  time waited no less; five runs green after rule 4, three before it without the ledger's steps.
  Against stand-in members, two steps said are told `Recorded { steps: 2 }` once written, a step
  said again is recorded once and one run again in another time again.
  `cargo test --locked -p mag-mar` lib 99, link 34, member 74, own_units 2, restart 1; with `flex`
  lib 106, backend 6, link 34, own_units 2, restart 1; `mag-by` and `mag-mortar` with all features
  green; in debug on the CUDA machine's CPU (2026-12-04 UTC).
  Mutants planted by hand, each caught: a member stopping its parts when its channel ends, or
  replacing each runner on every `Placed` (an item's step ran twice), a channel's end forgetting the
  steps said on it (the unit test), no `Recorded` said and a step said again recorded again (the
  stand-in test), and kept steps not said at the join (steps missing from the ledger).
  Not built: a member saying at its join what it runs, and a coordinator holding jobs where the
  members say (Q3 on the issue on M-1's remaining items).
  The tests of programs of one's own offer a device of the build's backend, and their binaries read
  libtest's arguments in use and end with 2 on any other (`tests/programs_args.rs`, 3): own_units 2,
  restart 1 and programs_args 3 green with `cuda` on the CUDA machine (2026-12-05 UTC), where
  offering Flex had them refused as they start; `--test-threads 1` runs every test and `--skip
  coordinator` the other one.
  Not run with `rocm` or `mlx`.
- A program started again while its parts run ends its job, each result counted once (step 5b of
  M-1's rest; the designer's ruling on Q3 of the issue on M-1's remaining items): a join says, for
  each job its member holds a live runner of, the submission, the arrangement number and the parts
  it runs (`Control::Join`'s `runs`, `mag_by::Runs`, wire version 2, closed with M-1), none for a
  program just started; the coordinator weighs it against where the ledger placed the jobs' parts on
  the member as it joined, the ledger winning, and writes every difference before `Joined`
  (`Change::Differs`, `Event::Differs`, ledger version 3, closed with M-1); a member under an
  earlier number, or running a job not placed on it, is told the ledger's and changes no number; a
  job placed on it that it runs no runner of, still under that number, begins its runners again: the
  loop does not run on it and no part moves, `Pool::arranged` becomes that entry's place, kept from
  the changes alone, every member's runner of it is replaced and each item without a result runs
  again from its first part, and its steps since its runners last began are cleared (its trace and a
  trial go on); the coordinator writes the same for its own member as it starts, its runners all
  new.
  The loop's number stays 4.
  `tests/restart.rs`, its binary a program of one's own carrying `slow`: a member's program, `slow`
  and `sum` on it and `split` on the coordinator's device, killed once 5 of 40 results are in and
  started again within its grace, and the coordinator's own, `slow` and `sum` on its device and
  `split` on the member, killed the same way and started again on its ledger; each job ends, each of
  40 results right bit for bit and counted once, the runner gone written and the job's runners begun
  again; in the runner image, pinned to two CPUs with two busy loops, the three restart tests passed
  29 of 30 runs, the one failure the step 5a test reading the ledger's steps before the last one was
  written (its result came first, on another channel), and 30 of 30 once it waits for it.
  Against stand-in members (`tests/member.rs`): the hang of a member's program killed and started
  again within its grace, two of three results in, ends with item 2 alone run again under the new
  number; a join with its runner live writes nothing, under an earlier number or with a job not
  placed on it is written and changes no number, with no runner begins the job's runners again,
  every item pending, and offering another device, the join placing the job anew, writes nothing; a
  coordinator started again begins the runners of a job with a part on its own device, and a member
  joining after with the number before is written and told the new one.
  In the pool (`mag-mortar` `tests/differs.rs`, and the kept ledger, written again by its test,
  holding a `differs` entry): begun again in place, a replay gives the same number and a later move
  charges no step run again; an earlier number, other parts, a job not placed, or a ledger side the
  job has left change nothing.
  `cargo test --locked -p mag-mar` lib 105, copies 4, link 34, member 82, moves 3, own_units 2,
  programs_args 3, restart 3; with `flex` lib 112, backend 6, copies 4, link 34, moves 3, own_units
  2, programs_args 3, restart 3; `mag-by` and `mag-mortar` with all features green; in debug on the
  CUDA machine's CPU (2026-12-05 UTC).
  Mutants planted by hand, each caught: no job begun again (the pool test, the stand-in tests, both
  new end-to-end tests); every join taken as running nothing (the stand-in tests, the step 5a test,
  copies); no comparison at the coordinator's start (the stand-in test, the coordinator's end-to-end
  test); a member saying no runs (the stand-in tests, the step 5a test, copies); runs omitting
  copies (copies); an earlier number taken as no runner (the pool test, the stand-in test); no check
  that the job is still under the ledger's number (the pool test); only a runner gone written (the
  stand-in test); steps not cleared (the pool test); the number not changed (the pool test, the
  stand-in tests, both new end-to-end tests); the job runner's parts reported empty (the step 5a
  test); the comparison made against the ledger after the join's own changes (the stand-in test's
  join placing the job anew, added for it).
  Not built: `Pool::resume`, and a job begun again keeping what its runners had counted.
- A running job moves onto a member that joins only when the move pays (J6, step 4 of M-1's rest,
  first half; the designer's answer to Q4 on the issue on M-1's remaining items): on a join, and
  only then, a candidate that moves a running job whose submission handed in its items scores it at
  `items_left / (stop + items_left / rate)`, the stop being the fetch of the weights the new member
  lacks (125 MB/s proposed, band 100%), the seconds of the steps run on its items without a result
  since it last moved, and the steps in flight (for each member running parts of the job, half a
  step of its costliest part there, band the same half), so the move is charged once; the edges
  between its parts that the move changes are each timed on the side where they cross from one
  member to another, their bytes at that rate and 1 ms (proposed, standing in for a link's latency),
  estimates, and the rate under the candidate is `rate_now × (1 / rate_now + stops) / (1 /
  modelled + begins)`, so no rate outside the comparison changes (the designer's answers to the J6
  PR's findings 1 and 2 on the same issue, and the ratio of the review that withdrew "credited the
  same"); the record gives the gain and the stop with their bands (`mag_by::Moved`, `Move::Migrate`,
  ledger version 3, closed with M-1; `mag-mortar` loop 3) — `mag-mortar`'s `tests/moves.rs`, 16
  tests: a move that pays made, one near its end not, the reruns and the fetch each charged and each
  deciding a case, a member that ran a step of a part holding the blob charged no fetch unless it
  dropped it, a blob two parts hold fetched once to a member, a part that stays charged no fetch,
  the step in flight charged at each member's costliest part and an edge that stops crossing timed
  where it crosses, two parts reunited across a 1 ms edge 1.9 times as fast and not 10, an edge
  stopping to cross longer than the model's seconds a finite rate and the move made, a job with no
  items handed in not moved, no move on a submission, an end, a report or a leave, nor onto a device
  other than the one that joined, steps before the last move not charged again, one part of two
  moved alone, charged the edge it makes cross, and a copy added as a spread, an estimated cost's
  wide band overlapping the stop's and committed as predicted, and replay from the lines;
  `mag-mar`'s `tests/moves.rs`, a program of one's own carrying `weighed` (a 25 MB weight, 100 ms a
  step) whose job's three parts may each move alone, on the coordinator's device: a member stated
  fifty times as fast joining once 1 of 40 results is in takes the job, and joining with at most
  three left and a 3 s step in flight does not, nor takes the first part alone, its candidates in
  the ledger not chosen, each result right bit for bit and counted once either way.
  Of 20 mutants planted by hand (no cost, the cost per item, no reruns, no fetch, the weights held
  ignored, a job of no known end moving, moves on an arrival or a leave, onto every device, steps
  kept across a move, a result not clearing its steps, items done not counted, a late step counted,
  a spread called a migration, only the whole job moving, two bands dropped, the version 2 refusal
  dropped, and the first two against the end-to-end test) all 20 were caught; of 15 more for the
  review (the step in flight not charged, charged an item, without its band, summed over a member's
  parts, a whole step; an edge that begins to cross not charged, charged once in the stop, one that
  stops not credited, the 1 ms left out, the edges' band left out; a blob fetched once for each
  part, a part that stays charged its fetch; and, against the end-to-end test, the step in flight
  not charged, the edge not charged, and both) all 15 were caught; of 8 more for the ratio (the
  credit on the candidate's side again, begins and stops swapped, the edges' band from either alone,
  an edge that begins or stops not counted, the edges' band left out, the band not scaled) all 8
  were caught.
  The probe and the predicted-against-measured record: the next line.
- A move whose gain and stop overlap in their bands is tried, and goes back if it loses (J6's probe,
  step 4b of M-1's rest; the designer's answers on the probe on the issue on M-1's remaining items,
  points 1 to 8, two of them, the probe being the move itself and the memory peak, accepted by
  Bayanasar on 2026-12-06): the move itself on trial, one arrangement a job; its trial may take 5%
  of the job's remaining time at the rate measured where it runs (the rate model on its runners'
  steps, a part's cost on a device their mean once it has 8, its stated cost before), and a
  candidate whose two stops, there and back, are more is removed (`Removal::Trial`) and the job
  stays; the trial ends with the step that gives each part moved 8 steps on its new device; past its
  seconds, with the job's own step or result once each part moved has told one step there; or with
  any change past twice its seconds (2026-12-11, `mag-mortar` loop 7: the designer's answer on the
  issue on a trial ended by another change, where in two of three loaded runs the laptop's report of
  its fetch rate ended it before its first step); and that change's record holds each unit on each
  device predicted against measured, the job's predicted and measured rates, going back weighed as
  any J6 move (its own stop charged, the first not counted again) and the choice (`Record::trials`,
  `mag_by::Trial`, `Measured`; ledger version 3; `mag-mortar` loop 4); a job on trial is moved by no
  other join, and any other move ends its trial; the door's status gives each unit on each device
  measured with its prediction (`Pool::measured`), a line said for each — `mag-mortar`'s
  `tests/probe.rs`, 13 tests, and `mag-mar`'s `tests/moves.rs`, a member estimating `weighed`
  joining with 70 of 80 items left takes the job on trial and, its steps taking 3 s, gives it back,
  each result right bit for bit and counted once, the status's line for `weighed` on the
  coordinator's device, waited for on the ledger with nothing asked at the door; and
  `tests/member.rs`, a stand-in member whose eighth step ends the trial is told at once that the job
  went back, under that step's entry, with nothing asked at the door.
  Of 25 mutants planted by hand (a trial on every move or on none, staying measured from its first
  step or never, a trial ending at 7 or 9 steps, its seconds doubled, a share of 10%, a change other
  than a step ending none, the ending record emptied, going back not charged its stop or charged it
  twice or weighed on the prediction, a silent part taken at its stated cost, one stop against the
  trial, a trial too dear made, a job on trial moved again, a trial kept across another move, a step
  put on the wrong device, the trace kept across a move, the two version 2 refusals, and against the
  end-to-end test never going back, no trial and no status line) all 25 were caught.
  Of 9 more for the ending of loop 7 (no eighth step ending it, any change past the seconds ending
  it, the job's own change with no step on a part moved ending it, its own step before the seconds
  ending it, no own change ending it, the deadline at once and at three times the seconds, no
  deadline, a move keeping the trial) all 9 were caught.
  Not built: a measured cost standing in the loop in place of a stated one outside a trial (step 4c,
  split out of point 7), and a part's memory peak (Not sealed).
- A replicable job's copies may leave out a device another job holds or wants, and spread back onto
  it once it is freed (2026-12-10, `mag-mortar` loop 6; the designer's planning on the issue on
  copies that never return, both questions agreed): beside copies on every device that may take a
  part, a job whose submission handed in its items has candidates whose copies leave out each device
  another job's part is on, or that a job placed after it in the same candidate wants, alone, and
  all of them at once for two or more; counted at most toward the bound (`1 + c + [c >= 2]` ways a
  job, `c` every device when another job is touched with it), and where those ways pass the bound
  and one way a job does not, each job has one way, as before them, so no pool listed before turns
  greedy; past that, greedy, copies on every device.
  A job with no end the pool knows leaves no device out, since nothing could bring one back to it
  (since loop 11 a spread can, onto a device no one may use, below; leaving one out was not
  revisited).
  At each run of the loop, a running job with items left and a replicable part, not on trial, is
  weighed for a spread onto each device freed since it was last weighed (a job holding it ended, was
  done or failed; a leave or a lowered trust took a part off; a trial went back; or the loop's own
  move took a group off, weighed at the next run), as J6 weighs a move onto a device that joins: a
  copy of each nonempty set of its replicable parts on each such device (at most `2^r − 1`), and of
  all of them on every such device for two or more, each copy only where its part is eligible,
  priced and tried as any J6 move.
  A job whose sets, counted before they are built, pass the bound has one way a device, a copy of
  every part that may take one, and the one onto all of them.
  A freed device stays to be weighed while a run is past the bound, and while a job on trial that
  may take a copy there is on trial; the devices each device held and those still to weigh are kept
  from the changes alone, so a replay keeps them — `mag-mortar`'s `tests/spreads.rs`, 18 tests: the
  case of M-1's run, where once `atomic` is done, ended or failed `infer` spreads onto the laptop at
  0.99958 against 0.30107, worked by hand; a job with no end leaving nothing out; a leave, a lowered
  trust, a trial gone back and the loop's own move each freeing a device spread onto; two freed at
  once, each alone or both; the ways a spread has, counted at the bound, 256 listed and 512 not; a
  freed device past the bound weighed under it; a job of nine parts whose sets pass the bound with
  one way a device beside one of one part, 16 candidates, the larger spreading onto both (the
  smaller before loop 8) and nothing left to weigh, a device it may not take left out; a job of
  twenty parts whose sets are counted and one way built; a device freed during a job's trial, spread
  onto once the trial is over; one of seventy with a copy of each on the freed device already, which
  tries none; the fall back to one way a job (25 candidates on 4 devices, as before); the way that
  leaves every contended device out at once deciding the count at 513 against 449; and a device a
  later job wants left out; each case replayed from the ledger to the same next record.
  `tests/journeys.rs`'s three tests of the copies, their jobs handed items, the first built on the
  state that tied in the run; `tests/ledger.rs` as it was before the copies; the kept ledger written
  again (loop 6), its records as before but a job of copies leaving `lab` out and spreading onto it
  as `scan` ends, and `rerun_seconds` 0.0 where the file had kept a -0.0 from before the sum was
  folded from 0.0.
  Of 20 mutants planted by hand (a device a later job wants not counted, all at once dropped from
  the leave-outs and from the count, the count taking held devices alone, a job with no end leaving
  out, no fall back to one way, a freed device dropped past the bound, one the loop's move freed not
  carried, all at once dropped from the spreads, nothing freed found, the devices held not kept, a
  spread's sets taken one part at a time, no one-way fall back for a job whose sets pass the bound,
  no spread barred on trial, a device freed during a trial not kept, a spread's copy on a device its
  part may not take, the spreads built before they are counted, caught by its time, and the sets
  tried where none adds a copy, caught by an overflow) 19 were caught; the 20th, a job with no end
  weighed for a spread, is the same in every record, since its spread moves at no rate and is
  dropped.
- A device runs a step of each part placed on it in turn, and copies that share the job's items run
  at the sum of their copies' rates (2026-12-11, `mag-mortar` loop 8; the designer's answer on the
  replicable job's wait, cause 1): a part on a device adds its full cost to the device's time per
  step and runs one step in it, as two atomic parts already did; copies that share the items
  (`mag_by::Graph::shares`, moved from `mag-mar`, which calls it there too) are each such a part,
  and the part runs at the sum of their rates; copies that do not share run on the first copy alone,
  as the members run them, the others holding memory; a job runs at its slowest part's rate.
  Before, a copy added its share of the items by speed to each of its devices and a job ran at its
  busiest device's; the two agree where copies have their devices to themselves.
  In M-1's run once the server left, copies of `infer` on the laptop beside `atomic` and on the
  workstation now score 149.85 / 299.7 + 278.95 / 428.8 = 1.151, where they tied with waiting at
  1.000; the workstation alone, 1.301, is still chosen.
  `mag-mortar`'s tests: `journeys.rs`, the copies on both at 1.151; `j`'s copies, which read
  another part's output and so run on their first copy, 1.500 left out of the MLX card against
  1.250 before; and a job with no end sharing a running job's device by score, at 2.222 against 2.0
  waiting where the running job's priority is 2, and at 3 waiting until its aging makes up the
  difference at 7.5 s; `spreads.rs`, the job with no end now placed beside `atomic` at 1.151, and
  `wide` given parts that each read the input and give a result, so that its copies share, no
  asserted count changed, and its nine parts spreading onto both freed devices at 1.3332 against
  1.3318 for `infer` doing so; `version_1.rs` replaying to entry 2, `lab`'s join, whose candidates
  and choice are those logged and whose scores differ (waiting 2.0 against 1.0, `label`'s `decode`
  feeding `count` and so running on `house` alone), then entry 3 as before; the kept ledger written
  again, records 2, 3, 4, 5, 7 and 21 differing: `sweep` placed beside `label` at 2.222 (record 2),
  1 and 4 candidates in place of 2 and 8 (3 and 4), `tally` on `house` at 1.155 (5, 40 candidates
  in place of 80), `sweep` on `house` and `lab` at 1.357 (7, 20 in place of 80), and the choice
  still scored 1.0196 with a candidate not chosen, the copies on both, at 1.0098 for 1.0 (21).
  Of 8 mutants planted by hand (copies that do not share run on every copy, every part's copies on
  the first alone, a copy's cost halved, a part at its fastest copy's rate, a job at its fastest
  part's, and in `shares` an edge in from a part allowed, an edge out to a part allowed, a part on
  one device sharing) all 8 were caught.
- A replicable part whose copies could not share the job's items is placed on one device, as an
  atomic part is, a group of its own (2026-12-12, `mag-mortar` loop 9; the designer's answers on the
  issue on copies that do not share): `mag_by::Graph::shares_items` reads the graph alone, every
  edge in from an input and every edge out a result, and `Graph::shares` is that and a place of
  copies, one edge test; the loop's one helper, `copied`, is that and the mark. Such a part had
  copies standing by that ran nothing, saved only a fetch the loop does not price, and placed the
  job again on their own device's leave; now it has none, and a leave of a device it is not on
  leaves the job running. Spreads and leave-outs apply only to parts that share, the only copies.
  It counts into `devices^g`, so a graph with several such parts reaches the bound sooner, as
  `mag_by::Mark::Replicable`'s doc says, and a tie with waiting stays waiting until the job's aging
  breaks it at the loop's next run (choice (i): the loop commits only on a higher score).
  `mag-mortar`'s tests: five fixtures whose replicable part fed another part now have it read the
  input (`journeys.rs` two, `levels_and_stamps.rs` one, `spreads.rs` two, `wide` and
  `two_behind_a_blocker`),
  no assertion changed; without that, `wide`'s part became a third group, its count passing the
  bound (625 candidates, greedy) and another's going from 25 to 289, the count rule seen working.
  `journeys.rs`: the old test of `j`'s copies leaving out the MLX card, `r` now reading `a`'s
  output, tests the tie, 1.0 against 1.0 waiting at the submission and `j` placed at 1.0042 by a
  report 0.5 s later; a new test keeps what it tested, `r` reading the input and its copies leaving
  out the MLX card that `other` and `j`'s own pinned part hold, 1.500 against 1.000 for copies on
  both; a part reading the input and feeding another goes on one device; and a leave of a device
  such a part is not on leaves its job where it was. `moves.rs`: an edge to a part moved onto a
  member priced at that member's rate (`crossings` keeps its slowest of several, a comment saying
  its place holds one member since loop 9). `version_1.rs` differs from entry 0 (`label`'s
  `decode`, feeding `count`, on `house` where copies on `house` alone were logged), compared in
  substance through entry 2: every candidate logged listed with the same devices for each place,
  the same moves, removed or not, the same scores through entry 1 and the waiting score doubled at
  entry 2, and the same chosen; entry 3 as before. The kept ledger differs in `written_by` alone.
  The example graph marks `decode` atomic, as the loop places it (it feeds `b0`); the mark moves no
  count, an atomic part being a group too, and the DOT and SVG are drawn again. Its plan lists 257
  candidates in place of 65, `decode` on `workstation/0`, still 2.000; the list-of-machines recipe's
  turns greedy (5^4 + 1 = 626, listed again since loop 10), `decode` on `server/1`, and the plan
  command now says when it placed greedily. `mag-by`'s test of the version-1 graph reads it as the
  example
  but for `decode`'s mark and note, the version-1 files staying as written. `mag-mar`'s test of
  each step naming its device: `again`, reading `split` and feeding `sum`, on one of the server's
  two devices.
  The graph and ledger schemas are written again for `Mark::Replicable`'s description alone: no
  field changes, so the closed graph version 2 and ledger version 3 are unchanged.
  Of 5 mutants planted by hand (`copied` ignoring `shares_items`, `shares_items` allowing an edge
  in from a part, and an edge out to a part, a part not copied left out of the groups, and the
  copies' leave-outs not counting a device the job's own group is on) all 5 were caught.
- The coordinator runs the loop on a timer while a job waits (2026-12-12, the owner's decision and
  the designer's answers on the issue on the timer): `mag_by::Change::Tick`, recorded as
  `Event::Tick`, in ledger version 4, an addition to version 3 (version 4 closed with M-6); the
  loop's number does not move, no ledger before holding a tick. `mag-mortar` takes a tick as a
  report with no member: the time advanced, the trials past their deadline ended, what is unsound
  taken off, and a run that weighs no move of a running job onto another device (a spread onto a
  device freed and not yet weighed it weighs, as any run does). `mag-mar`'s `TICK_SECONDS`, 10 s
  (proposed), counts from the last change that ran the loop, a tick among them; a step, a result,
  a member's drop or what it runs, and the end of a lease run none, so a job stepping without pause
  does not hold a tick off, the count checked on every pass of the coordinator's loop. It counts
  on the monotonic clock, so the wall clock set back moves no tick, and a coordinator started again
  counts from its ledger's last run of the loop, at most `TICK_SECONDS` back, as it counts from
  when an entry was written, not from when its loop next looked, after a long sync. A tick is
  due only while a job waits and the pool holds a member, and is written and synced, as a report
  is, before any member is told what it placed. A ledger of version 3 is written again whole as
  version 4 as a coordinator takes it up, its old lines kept beside it, as one of version 2 was.
  Breaking: a coordinator of this version writes a ledger of version 3 again as version 4 at its
  first take-up, whether or not a tick is ever written, and nothing that reads only versions 1 to
  3 reads it after; its lines of version 3 are kept beside it, at the ledger's path with `.1` (or
  the first of `.2`, `.3`, ... that nothing is at).
  Tests: `mag-by`'s `ledger.rs` writes and reads a tick back, and refuses one under version 3; a
  ledger of version 3 with no tick reads as before; the kept ledger is written again as version 4,
  its records before unchanged, with one tick added before `scan` ends, so its replay and the
  validator read one;
  `mag-mortar`'s `journeys.rs`, a tick breaking the tie with waiting at 1.0042 and moving no
  running job, and replaying the same, and `sweep` waiting at ticks 5 s and 7.4 s after its
  submission and placed at the next, 10 s, its aging having made up 0.111 at 7.5 s; `probe.rs`, a
  tick past twice a trial's seconds ending it; `mag-mar`, the timer's count (from the submission,
  not a step, again
  from a report and a tick, none with nothing waiting or no member, and on a start, from the
  ledger's last run), a coordinator writing a tick its seconds after the submission by the ledger's
  times while a job waits and none once it ended, and a ledger of version 3 taken up
  as version 4. Of 11 mutants planted by hand (a tick not advancing the time, running no loop, due
  with no member, due with nothing waiting, a step restarting the count, a tick not restarting it,
  the coordinator never ticking, nor woken for one, a run counted from when it was looked at, a
  start counted from the start, and a tick read under version 3) all 11 were caught.
- The loop counts and lists a group only on the devices it may go on (2026-12-12, `mag-mortar` loop
  10; the designer's answers on the issue on counting a group's eligible devices): every part of it
  eligible there and the device's memory holding the group alone. A job's placements are the
  product of those lists, so the bound of 500 is reached only by what could be placed: the example
  lists 13 candidates where it listed 257, 244 of them removed, and the list-of-machines recipe 13
  where it was greedy (5^4 + 1 = 626). What a part was kept off goes in the record's `kept_off`, a
  job's reasons by job, each part with its first reason (`eligibility`'s), or the group's memory
  alone, a new `Removal::Alone`; `Removal::Memory` now reads "has not the memory for all the parts
  that would be on it". It is written for a job only where it differs from the job's last record
  that carries it, a job present with no reason meaning none are left; its one reader,
  `mag_by::kept_off` (`Ledger::kept_off`), takes the last record since the job's submission that
  carries it. It depends only on the job, the offers and the members' trust and units. A job's best
  rate alone is found as its candidates are, exhaustively where those placements are within the
  bound, so its scores fall where it was greedy before: in `asks.rs` a candidate with three parts
  on one device scores 0.6778 where it scored 1.0167, the best alone 1.5 times the greedy one. J6
  weighs onto a device that joins only the groups and copies that may go there, the rest in
  `kept_off`. `kept_off` and `alone` join ledger version 4, closed with M-6, and are refused under a
  header of version 3; a ledger loop 9 wrote is followed under loop 10 as a ledger of another
  loop, as before.
  Sizes (`mag plan --json`, compact): the example's record falls from 93,704 bytes (257
  candidates) to 4,810 (13; its `kept_off` 9 entries, 774 bytes); the recipe's rises from 393
  (greedy, 1 candidate) to 4,965 (13; 14 entries, 986 bytes).
  Breaking: the loop's number is 10; records lose the candidates removed for eligibility and gain
  `kept_off` and `alone`; scores change for a job whose best alone turns exhaustive; a plan's
  first line counts only what was listed; the example's and the recipe's kept plans change, the
  example's gaining a reason it never showed (the guard on `b1` for `rented/0`).
  Tests: `mag-by` writes and reads `kept_off` back, an empty entry included, the schema taking it,
  and refuses it, and `alone`, under version 3. `mag-mortar`: a chain kept off a device one of its
  parts may not go on, that part named alone; twelve tests that read a reason off a removed
  candidate, and `mag-mar`'s of a unit of one's own, read it from what was kept off; a job kept off
  its one device by a unit its member does not carry, a tick leaving it unchanged, and a report that
  the member carries the unit writing the job with none, while it still waits for memory; a job
  submitted again under an ended job's name, its reasons written again with it; a job listed
  exhaustively, 48 placements where every device would give 1024, scored 1.000 against its
  exhaustive best alone; `asks.rs` asking for 64 MiB where it asked 112 and keeping its fixture, the
  greedy ask's MLP grown to nine parts, 3^6 = 729 placements, its 64 MiB worked by hand, and a job
  waiting for a device that left counting in the most a kind grows to, 56 MiB then 64;
  `spreads.rs`'s bound tests rebuilt on jobs whose need no device meets, still reaching 729, 243 and
  486, and 5 × 256; `moves.rs`, a group whose unit the joined member lacks not weighed there, 4
  candidates where loop 9 listed 8, 4 removed, a join keeping a running job's reasons for the other
  devices, and a copy too large for the device that joins kept off it; `version_1.rs` in substance,
  a candidate logged as removed either listed or kept off; and a ledger loop 9 wrote in version 3,
  read with no `kept_off`, replaying to its records but for the 84 candidates no longer listed. Of
  16 mutants planted by hand (a device kept off with no entry, an entry for a device listed, one
  part's eligibility taken for its group's, `Alone` given where `Memory` is due and the reverse, J6
  not filtering, `kept_off` written on every record, a job whose reasons all went written as
  unchanged, the best alone counting every device, no reset at a job's end, the reader not stopping
  at the job's submission, `kept_off` and `alone` read under version 3, a join writing a running
  job's reasons for the joined device alone, and a copy's memory unchecked on it, and, from the
  review, a group kept off only where every part of it is ineligible) all 16 were caught.
- The coordinator writes its ledger on a thread of its own, and what rests on a line waits for
  that line's sync, nothing else (2026-12-13, the designer's answers on the issue on the
  coordinator answering nothing while a line syncs). Before, every line but a step's or a
  result's was written and synced before the next change was taken, and the coordinator answered
  nothing meanwhile: a sync of up to 2.6 s on the CI image held every member's results, its
  pulls and the door. Now the coordinator hands each run of lines, in order, to the ledger's
  writer, which writes and syncs together whatever waits, the store's blobs first, and says how
  many entries are synced. Each word it says waits, in the order it was made, for the ledger's
  entries as they were when it was made: a member told it joined, the blobs above its trust,
  what is placed on it (each word made against the one before it, as it was held, not as it was
  heard), that its steps are recorded, told to give a device back, its leave acknowledged; its
  own runners' placement; a result counted to its sender; and the door's answer to a submission,
  an end or a take-back. A copy's pull is answered once the last decision is synced, an entry
  taken or recorded (a placement, an end, a join, a leave, a tick, a report) or a step or result
  that moved a job, and not the steps and results noted since: the items it gives are free items
  of an arrangement already told, and none says "nothing more", so a crash that loses those
  results frees their items again, which are given again, each result still counted once. The
  pool's status, and a refusal, are answered at once. A word never goes before one made before it
  to the same place. What the coordinator says of a line, "written", it says once that line is
  synced: a member joined, a job done or failed, a report, a difference in what a member runs.
  A member told to give a device back has its seconds from when the word goes, not from when the
  take-back was taken. A line the writer cannot write stops the coordinator, nothing held then
  said; on its notice the coordinator returns once its own leave is synced. The ledger's format,
  the wire, `mag-by` and `mag-mortar` are unchanged, and so is "written before acknowledged".
  The Slurm recipe says that the ledger's storage bounds how fast the coordinator answers, and to
  keep its state directory on its node's local disk.
  Tests: in `mag-mar`, with a sync held by a test-only hook (`HOLD_SYNC`, a file that holds the
  writer while it is there), a pull answered while a result and a step are held, the result
  counted and the step told recorded only once released; a pull taken after a join waiting for
  the join's sync; the door's status answered while a submission and its end are held, neither
  answered nor told to the member until released, the ledger on the disk unchanged meanwhile, and
  the second word made against the first; a member's time to give a device back counted from when
  it is told, not while its leave is held, and from its channel's end if it goes before it is
  told; a submission taken before the notice and synced with the coordinator's leave answered, its
  answer written to the door's connection before the coordinator returns (100 of 100 runs on two
  cores with two busy loops pinned to them; without the wait for the answer to be written, 17 of
  50 failed there); a pull not held for a join again that records nothing; and a word whose
  entries are synced waiting behind one made before it. The two copies tests held to a time,
  `copies_at_different_speeds_...` and `an_idle_copy_takes_over_...`, are back on the disk
  (`Files::in_memory` is gone): 30 of 30 each, on ext4, with 18 busy loops on 20 threads. That
  disk does not show the stall: the code before passes there too, 30 of 30 each, and 10 of 10 each
  with four writers syncing 256 MB apiece beside it, as fast as this code within 0.1 s. The syncs
  of up to 2.6 s were on the CI machine, whose runs of these two tests are the ones that tell.
  Of 10 mutants planted by hand all 10 were caught: a word sent before its entries are synced, a
  word sent once its own are before one held before it, a result counted before its sync, what a
  member was told set as the word goes rather than as it is made, a pull waiting for the ledger's
  length, a pull waiting for nothing, a give-back's deadline counted from the take-back, no
  deadline once a member's channel ends, no answer to the door on the notice (20 of 20 runs
  failed), and no wait for the door's answers to be written (17 of 50).
- A move charges each copy's step in flight on its device (2026-12-15; the reviewer's issue on the
  step in flight charged once a member, found while the squeeze was planned). A move replaces every
  runner of the job: a member's one runner for its parts, which steps one part at a time, and each
  copy of a part whose copies share the items, with a runner of its own (`mag-mar`'s
  `Runners::update`). Each loses its step in flight, so a move is charged half a step of the
  costliest part a member's runner runs, as before, and now half a step of each such copy on its
  device, where it was half a step once a member; a part in copies that do not share runs on its
  first copy alone and is charged there. Copies on one device step in turn, so at most one is
  running and the rest have at most begun: half a step each is an upper estimate of what runs
  again, careful for a price that restrains (the reviewer's note on the PR). The two other losses
  stay uncharged and recorded (Not sealed, the charge of a squeeze).
  Breaking: `Moved::in_flight_seconds` grows for a job with two or more copies on one member, or
  copies beside its other parts. In `spreads.rs`, the test of one way a device: `wide`'s nine
  copies on one device lose 0.045 s, not 0.005, and the winner changes from `wide` onto both freed
  devices (1.3332) to each job taking one (1.3320). No other test, and neither kept ledger, moves.
  Tests: `moves.rs`, two copies on one member at 2 s a step charged 2.0 s, not 1.0: a spread that
  paid outright at the old charge (a gain of 3 s against 1.0, bands 0.85 and 1.0) overlaps at the
  new, is too dear to try with nothing measured, and is not made. Both tests fail under the old
  charge.
- A running job with no end the pool knows gives up copies for a waiting job with nowhere else to
  go, and spreads back onto a device no one may use (2026-12-15, `mag-mortar` loop 11; the
  designer's planning on the issue on squeezes, "Build loop 11"). A waiting job is starved where
  every candidate of it alone is removed or leaves it waiting. For each running job with no end,
  not on trial, the loop lists squeezes: each nonempty set of the devices a starved job may use
  (its groups' devices, or one a copy of its parts may take) that hold a copy of the holder's and
  no part's last copy, its copies there taken off, each part keeping one; counted as `2^w − 1`
  sets for `w` such devices before those that would leave a part no copy are dropped, and past
  500 each device alone (the reviewer's ruling on the PR, as a spread past the bound has one way
  a device), and 2 on J14's pool. Only a part whose copies share the items gives copies up or
  spreads for a job with no end (the designer's answer on the issue): a part in copies that do
  not share runs on its first copy alone, and since loop 9 none is placed so; a ledger an earlier
  loop wrote is followed, its jobs placed again. A squeeze is listed only where a
  starved job is placed on every device it takes; it is recorded as `Move::Squeeze` with the
  copies it takes (`taken`, part and device), ledger version 4, refused under version 3. It is
  scored as any move of a job with no end: its rate under the candidate times `1 − stop / 60`,
  with no bar, no floor and no trial. A job with an end is never squeezed: it ends, and J14's
  bound holds for what waits on it. A job with no end now also spreads, onto a freed device no job
  holds and no waiting job may use (a group of it allowed there, memory alone included, or a copy
  of one of its parts), scored the same and with no trial: a part in copies has no edge to or from
  another part (loop 9), so its copy begins no crossing, and on a device no job held it only adds
  to the job's rate, less than predicted where its cost is higher than stated. The charge is
  `weigh`'s as it is (Not sealed, its two departures).
  Breaking: the loop's number is 11, and the kept ledger is written again for it (`written_by`
  alone changes); `Move` is no longer `Copy`, and `Move::Squeeze` carries its copies. In
  `mag-mortar`'s `tests/ledger.rs`, the scripted pool's `frames` no longer waits when a's card
  leaves at 330 s: `old`, with no end, gives up its copy on b's card and `frames` takes it, where
  before it waited until a's second card joined; its arrangement is entry 8 for 12 entries where
  it was entry 8 for 2 and entry 10 for 10. The blockers in `ledger.rs`, `spreads.rs` and three of
  `journeys.rs`'s J14 tests are handed items, so that they are not squeezed for the jobs those
  tests keep waiting; the squeeze of a J14 holder with no end is tested in `j14_twin_*`.
  Tests: `mag-by` writes a squeeze with its copies, the schema taking it, an unknown field refused,
  and refuses it under version 3. `mag-mortar`'s `tests/squeezes.rs`, 19: a squeeze chosen once
  the waiting job's aged priority pays its charge, its scores worked by hand (0.999875 and
  0.99975 against 1.0), and nothing changed over 1000 ticks after; none where the waiting job fits
  beside the holder, none of a job with an end at any wait, none leaving a part no copy, and only
  the devices the waiting job is placed on; J14's twins, the higher priority squeezing first and an
  aged priority before a newer higher one; the count leaving out a device holding a part's last
  copy and one no waiting job may use, each with a job that needs one card and one that needs two
  at once (nine cards each, the second pair listed only so); past the bound each device alone
  (nine cards, 511 sets counted, 9 listed, the waiting job placed at once on a CUDA card, which
  slows the holder's slowest part not at all); two holders squeezed in one candidate; a part with
  edges an old ledger placed as copies placed again on one card when the ledger is followed, and
  not squeezed; a squeezed job spreading back when the job it gave way to ends, with both prices;
  a device freed going to a waiting job, and no squeeze after; a copy ten times slower than stated
  not moved back; and no spread of a job with no end onto a device another job still holds.
  Of 20 mutants planted by hand, 16 were caught, five by tests written for them (the device
  another job holds, the devices no waiting job may use and a device's last copy, each with a job
  needing two cards once the fallback came, and the bound four times higher, found live in
  review). Two are equivalent: a holder on trial squeezed (a job with no end never runs on trial,
  its trials set only for a job with an end); and a part left no copy (the run drops a candidate
  that would stop a moved job). Two cannot act: a part whose copies do not share squeezed, or
  spread for a job with no end, since no pool holds one (loop 9 places none so, and an earlier
  loop's ledger is followed, its jobs placed again). The count of sets is replaced in loop 12,
  below.
- A squeeze's sets of devices are the starved job's own placements (2026-12-15, `mag-mortar` loop
  12; the designer's answers on the issue on squeezes, (p1) and "(a), and build loop 12"). A squeeze
  buys memory, so a set is where a starved job's parts do not fit beside what is held now, for each
  of its placements: its groups as one of its candidates alone puts them, each placement once, and
  each of its parts in copies on one device a copy of it may take, every choice of one device a
  part, past 500 choices each device alone. Its candidates alone place a copy only where memory is
  free, so they never name a holder's device for its copies, and the rule as first ruled listed no
  squeeze for such a job (8 tests moved on a patch; with copies' devices, none). The refinements,
  devices that need freeing and a device for each part in copies wherever a candidate put it, were
  found by the reviewing model on the step: without them a job whose part fits beside the holder's
  copy, with two parts in copies pinned apart, or with a group placed and a part in copies on free
  memory where another part needs the device, got no squeeze. Of each set, a holder gives up the
  devices holding its copies of a sharing part and no such part's last; each such set of devices
  once is a way. Loop 11's count of `2^w − 1` sets and its fallback go: a holder has at most one way
  a set, and where the starved job's placements pass the bound the run is greedy and nothing is
  squeezed, as before. So a job that needs two of a holder's devices at once is served as one that
  needs one, where it does not fit, and a job whose parts in copies pass the bound in choices is
  served only where one device freed is all it still lacks; one set serves one job, so two starved
  jobs that want different devices of one holder are served one a run; and a part in copies is given
  one device, whatever its priority: one copy places it, a squeeze takes for nothing more, and more
  devices come to it only as a spread onto a device freed.
  Breaking: the loop's number is 12, and the kept ledger is written again for it (`written_by`
  alone changes). Under loop 11 a starved job in copies could be given several of a holder's
  devices at once, where the score preferred it; under loop 12 it gets one. Worked on a pool of
  four cards of 16 GiB, a holder of priority 1 with a copy of 8 GiB on each, and a job of priority
  4 needing a whole card for each copy: loop 11 listed 14 squeezes and chose three cards (3.24992;
  one card 1.74975, two 2.49983), loop 12 lists 4 and gives it one (1.74975, that is 0.75 × (1 −
  0.02 / 60) + 4 × 0.25). In the tests nothing chosen changes: of `mag-mortar`'s 3925 records, 2
  list fewer candidates, none more, and none chooses otherwise. The two are in the tests of a job
  that needs two cards: 23 to 21 (the sets of `m1` with each ROCm card, where the holder may give
  up only `m1`, listed once, not as each of the six) and 5 to 3 (the two cards alone, no
  placement of the job pinned to both). The tests of the count are renamed for what they now
  hold; the nine-card test's 9 sets are each card a copy may take.
  Tests: `tests/squeezes.rs`, 30: the 19 before, five renamed and their comments rewritten; and a
  job that needs two of nine cards placed on two, the 8 pairs with its pinned card listed (loop 11
  had each card alone, and it waited); two starved jobs behind one holder, pinned to different
  cards, served one a run, at 200 s and 201 s; a job in copies given one card of four at priorities
  4 and 100, its score worked by hand, and nothing more over the runs after (under loop 11 those
  three fail); a starved job served in the run where another, behind a device holding a last copy,
  cannot be; a set with such a device still freeing its others; the two cases the reviewing model
  found, a device where the job fits beside the holder not taken and two parts in copies pinned
  apart given a device each; and four parts in copies on nine cards, past the bound, each card alone
  and the job waiting; and two holders squeezed in one candidate, the one whose set holds its part's
  last copy giving up the rest; and of a part's two choices, the one whose device its holder can
  free taken; and a job with a group placed, whose part in copies a candidate put on free memory
  that another part needs, given a choice of device for it. A candidate with a part in copies that
  may go nowhere gives no set, and a choice that would put more on a device than it holds empty is
  dropped as it is made, so the choices are never all built before being found empty or overflowing
  (the reviewing model's findings on the step; no test, as they only bound the work).
  Of 14 mutants planted by hand, 12 were caught, five by tests written for them (a run taking the
  first starved job's sets only; a set keeping a last copy's device, which drops the whole set,
  once by the test of one holder and, after devices that need no freeing left the sets, by the
  test of two; every device of a placement taken; and never each device alone past the bound).
  Two are equivalent: a part left no copy, as in loop 11 (the run drops a candidate that would
  stop a moved job); and a candidate alone that leaves a group waiting used for sets, which only
  adds sets that place no starved job, dropped before the record (`squeezes_used`).
- A running job with no end is stopped whole for a starved job that nothing else places (2026-12-15,
  `mag-mortar` loop 13; the designer's planning and answers on the issue on preemption, "Build loop
  13"; the order beside, squeeze, stop, and that two jobs with no end may take turns, are the
  owner's, and since 2026-12-16 the stop on arrival with no floor for a job no stop placed is too:
  Decisions). Who is stopped: a running job with no end the pool knows, not on trial, the holders a
  squeeze may take from. For whom: a starved job (loop 11) that no candidate without a stop places,
  listed and not removed: the candidates with a stop are weighed after the rest, so a squeeze, or a
  placement beside what runs, comes first. Only where the starved job's aged priority is at least
  `STOP_BAR` (2) times the holder's, and only in a candidate that places it whole with a part on a
  device the holder held. What it does: every part of the holder waits, its wait counted from 0, and
  it is not placed in that run; recorded as `Move::Stop`, ledger version 4, refused under a
  version-3 header with a line of its own. The score is as for any candidate, with no charge: the
  stopped job's whole share leaves it, so the bar decides whether, and the score which. A job of
  priority 3 stops two of priority 1 in one candidate; one of priority 2, which clears the bar
  against each, waits until its aging outweighs both. A stopped job's `Moved` has rate 0 and a gain
  of 0 by rule: the gain would be no number, and a record holding it was not equal to itself on
  replay (found on the patch that counted the tests).
  The floor: a job placed on a device a stop freed is not stopped itself until the longer of
  `AGING_SECONDS` and `STOP_FLOOR_TIMES` (20) times the summed `stop_seconds` of the jobs that stop
  stopped has passed; a stop is then at most a twentieth of a turn. Its end is taken from the chosen
  candidate, which is the entry's record, and kept on the job, since the pools that weigh a give-up
  or a plan hold no ledger; a replay compares each record and reaches the same. A job that waits
  again loses it, and a job a squeeze placed, or placed any other way, has none. The cost is what
  the stop loses, read from the code on both sides: a member's store keeps a blob until told it is
  above the member's trust, and `Pool::holds` keeps a member's weights from every part it has run a
  step of, so nothing is fetched to place a stopped job again where it ran; the pool keeps no steps
  without a result for a job with no end, whose items it does not know; so `stop_seconds` is its
  steps in flight, half a step at the stated cost on each member, and the floor is `AGING_SECONDS`
  unless that passes 3 s. Each copy's unit made again is not priced: under 0.02 ms for the recipe's
  units, 102 ms on the CPU and 125 ms on CUDA for a `linear` of 64 MiB, as measured for loop 11.
  What it yields, on J14's pool with a part of 25 GiB that only b's card holds, its copy its last, a
  tick each second: two jobs of equal priority take turns of 60 s (61, 121, 181, ...); of priorities
  2 and 1, the higher runs 180 s to the lower's 60, the higher stopping the lower on arrival; a job
  of priority 1 behind one of 3 or 4 is placed at 300 s or 420 s, `60 × max(0, 2q / p − 1)`. On
  J14's pool as it is, a stop is never listed: an atomic part of 17 GiB fits on two cards, and
  copies are squeezed.
  Breaking: the loop's number is 13, and the kept ledger is written again for it (`written_by` alone
  changes); a version-4 ledger may now hold `Move::Stop`, which loop 12 does not read. No assertion
  moved: on a patch, of 587 tests only the generated schema's failed. A stop is now chosen in two
  tests before it: `give_up.rs`' replay test, where a job of priority 3 stops one of 1 at 40 s, and
  `squeezes.rs`' single copy, stopped at 3600 s, which now asserts it. The candidates with a stop
  come last in a record.
  The reviewing model's findings on the step: whether a starved job was served was decided before
  the moves were weighed, so a candidate later removed as a trial too dear still kept a stop from it
  (a test, which fails without the fix); and a stop was kept for a job one of whose parts was on the
  holder's device, not for the job placed whole (no test: a candidate places a waiting job's groups
  whole or leaves it waiting, so no case reaches it); and, on the docs, the floor kept as below (a
  test).
  Tests: `tests/stops.rs`, 14: the turns of equal priorities and of 2 and 1, either way round and
  for an atomic part and copies; J14's bound for 1 to 4 and for the higher waiting; a job with an
  end never stopped, at a million seconds; a squeeze chosen where it places the job, and no stop
  listed; a job needing two cards, each another's last copy, stopping both in one candidate; one
  card enough, each holder's stop listed alone and one chosen; a job a squeeze placed stoppable at
  once; a floor of 20 times a stop of 10 s, held at 220 s where the bar is cleared and at 239.5 s,
  and the record and the floor the same after a replay; a stopped job's wait from 0; a move too dear
  to try keeping no stop from a starved job; a stop not kept where the job it places does not clear
  the bar; and a job a stop placed losing its floor when it waits again, and when a leave unplaces
  it and the same run places it on another card. `mag-by` writes a stop and refuses it under version
  3. The squeeze test of a single copy asserts the stop.
  Of 21 mutants planted by hand, 2 found code that did nothing: a stopped job's wait set to 0 and
  its floor cleared where it is stopped, which a running job's wait of 0 and the clearing of any job
  that waits again did already; both lines went. Of the 19 on the code then, 15 were caught, two by
  tests written for them (a stop kept for a starved job that does not clear the bar, placed where
  another that does is not; and a floor kept by a job that waits again and is placed by no stop).
  Four are equivalent: the bar and the wanted devices when a stop is listed, which only list ways
  that the check of each candidate drops; a holder on trial (a job with no end runs on no trial);
  and a job placed in part (no candidate places one). The reviewing model then found a job a stop
  placed, unplaced by a leave and placed again on another device in the same run, keeping its floor:
  a job's floor is now set afresh wherever it is placed from waiting, none where no stop freed its
  device, and the clearing of a job that waits again went as needless; its mutants, the floor kept
  where a job is placed by no stop, none given and one given to every job placed, are caught.
- Copies of a part that reads a job's inputs and makes its results share its items (step 2 of M-1's
  rest; mag.md 8.8, rule 3, as ruled on Q1 of the issue on M-1's remaining items): each copy's
  runner pulls a batch from the coordinator on its member's control channel (`Control::Pull`) and is
  given it as runs (`Control::Given`), wire version 2, closed with M-1; the coordinator's queue is
  made from the items without a result when the job is placed, when its arrangement changes and when
  it takes up its ledger, and a pull takes the first b free items, b = max(1, min(floor(2 s / t),
  ceil(free / (2 × copies)))), t the mean of the last 8 steps of the part by the copy's member, 1
  before its first; with none free, a copy holding nothing is given what another holds, given out
  first first, and the first result counts.
  A part placed as copies with an edge from or to another part runs on its first copy, as before —
  `tests/copies.rs`, its binary a program of one's own carrying `slow`, a copy on each of two
  members: at 120 and 40 ms a step, 60 items, each result right bit for bit and counted once, the
  faster copy 45 of them, done in 1.87 s against a bound of the summed speed's time and 2 s (3.80
  s); at 1500 and 20 ms, the two items the slow copy holds taken over, 0.86 s against 2.29 s; a
  copy's member killed mid-batch, its items run by the other after its grace; a coordinator killed
  while the only copy runs, the copy finishing its batch of at most 8 while it is down, then pulling
  again once joined, its runner never started again.
  Against stand-ins: void pulls dropped, each free item given once in order, a pull with nothing to
  give held and answered once its copy holds nothing.
  `cargo test --locked -p mag-mar` lib 105, link 34, member 76, own_units 2, restart 1, copies 4,
  programs_args 3; with `flex` lib 112, backend 6, and the same; `mag-by` and `mag-mortar` with all
  features green; in debug on the CUDA machine's CPU (2026-12-05 UTC).
  Mutants planted by hand, each caught: one batch only (the job never ends), the whole queue at once
  (the share and the queue's unit tests), no end-game (the end-game's time bound, the held-pull
  stand-in test, two unit tests), no pull again after a join (the restart test never ends), and a
  free item given to two copies (the stand-in test and four unit tests).
- A result reaches the ledger before its sender drops it, and a copy's pull says what it holds (the
  CI hang of step 2's tree, and the designer's change to step 2's words): the coordinator counted a
  result on its channel (`Taken`) as soon as it was queued, before the ledger line that counts it
  was synced, so a coordinator killed in between lost it, its sender having dropped it and its
  runner, kept across the restart, having passed the item, and the job waited one result short; a
  result is now counted once the sync that writes it is done (`Count::Written`).
  `Control::Pull` gains `holds`, the items given the copy that it has not finished and those it
  finished since its last pull, and the queue takes it as so: an item out to the copy and not named
  comes free, a free one named is out to it.
  It replaces the queue's own rules for a lost or unsent `Given` — `tests/restart.rs` with `flex`,
  30 runs in the runner image on two CPUs with two busy loops: 5 of 30 failed before (39 of 40
  results), none after; main's tree the same way, 10 of 30 failed; unloaded, 30 of 30 green before.
  A stand-in finds each of three results in the ledger when told it is counted; a stand-in copy
  alone that ends its channel before running its batch and pulls holding nothing is given the same
  items, and the job ends; queue unit tests for a pull holding nothing, an item another copy holds,
  and a queue made again. mag-mar lib 105, member 78, copies 4, and the rest as before; with `flex`
  lib 112; mag-by and mag-mortar green (2026-12-05 UTC, debug, the CUDA machine's CPU).
  Mutants: a result counted at once (the stand-in, 5 of 5 runs), `holds` ignored (the stand-in copy
  and a unit test).
  Not covered by a test: a copy not naming what it finished since its last pull, which only runs an
  item again.

- tract runs MobileNetV3-Small to class 258 @ logit 11.7283 on x86-64, Coral (Cortex-A53), Jetson
  Nano (A57), Jetson TX2, Orin Nano (A78AE) — `dash` from one static aarch64-musl binary on each
  board.
- IREE agrees with tract per logit (1e-3) on x86-64 CPU, Tesla T4, RTX 2060, Orin Nano CPU and GPU
  (sm_87) — conformance test, `DASH_IREE_REQUIRE_CUDA=1` on the board run.
- Five-output models agree across tract, IREE CPU/CUDA and TensorRT on the Orin Nano — five-head
  conformance test, at the earlier fixture widths (4, 6, 6, 4, 4).
- Five-output models at the deployed widths (3, 3, 3, 2, 2) agree across tract and IREE CPU on
  x86-64 — `cargo test -p dash-cli --features iree -- --ignored`, 2 of 2 conformance tests green on
  `main` (2026-10-20), fixtures from `tools/export_multihead.py`.
- Burn's MobileNetV3-Small (`dash-models`, the Burn module until 2026-11-30; the model over dash-mag
  that replaced it holds the same figures, the fifth stage below) is torchvision's: torchvision's
  published ImageNet checkpoint, read directly by burn-store, gives 258 @ 11.728306 on the recorded
  input on Flex (x86-64), and every one of the 1000 logits is within 2.62e-5 of tract on that input
  and within 2.24e-5 through `dash-image` — `cargo test -p dash-models --features pytorch --
  --ignored`, with the checkpoint fetched as the test's docs say.
  Through the `dash-core` trait too: the same weights written to safetensors and loaded by
  `dash-burn` as an artifact, chosen by the registry, give the same 258 @ 11.728306 and 2.62e-5
  against tract — `cargo test -p dash-burn -- --ignored`; without fixtures, `cargo test -p
  dash-burn` holds the artifact path to the module bit for bit.
- On CUDA too, with TF32 off: on an RTX 5070 Ti (sm_120) under WSL2, the same artifact gives 258 @
  11.728301 and every logit within 3.34e-5 of tract — `CUBECL_CUDA_TF32=0 DASH_BURN_DEVICE=cuda
  cargo test -p dash-burn --features cuda -- --ignored` (2026-10-25); through `dash-image`, `dash
  --backend burn --device cuda --image dog.jpg` gives 13.128327, within 2.53e-5.
  The patched cubecl-cuda's switch is what makes it hold: with TF32 on, as Burn 0.22 ships, the same
  runs are 4.2e-3 and 4.6e-3 from tract.
- `dash --meta model.json` names every output, prints an output whose undefined condition holds as
  undefined instead of answering, and changes no logit bit — `cargo test -p dash-cli --test meta`,
  on the five-head fixture.
  `dash --backend burn` builds the model the description names, loads its safetensors, and returns
  the module's logits bit for bit — `cargo test -p dash-cli --features burn --test burn`; the same
  binary builds as a static aarch64-musl `dash`.
- `dash-train` reproduced a PyTorch recipe's arithmetic, until it was removed on 2026-11-30
  (dash-mag's modules hold the same recordings, the first stage below) — `cargo test -p dash-train`,
  21 green on x86-64 (2026-10-24): the masked, class-weighted cross-entropy and AdamW with beta1
  changed per step within 1e-6 of values recorded from torch 2.13; OneCycleLR's rate for two
  parameter groups and beta1 within 1e-12 relative of torch's at all 1875 steps of a recorded run;
  the optimiser and both schedules together, as a run steps them, fed the same synthetic gradients
  as `torch.optim.AdamW` under OneCycleLR for all 1875 steps, end within 2.4e-7 of it, one f32 step,
  where decay after the update or beta1 a step late would show at 2.3e-5 and 1.4e-5; validation runs
  on the inference module, bit for bit the logits of the saved weights loaded fresh; every epoch's
  weights are kept beside the best.
  Since 2026-11-25 UTC the schedule, the class weights, macro-F1 and calibration's grid and choice
  are `dash-mag`'s and held there (below), and `cargo test -p dash-train` is 15 green on Flex: the
  Burn-tensor loss and AdamW the Burn-module loop still needs, its AdamW still held over all 1875
  steps, to the recording now in `dash-mag`'s fixtures.
- `dash-train` clipped gradients by their global norm as torch's `clip_grad_norm_` does, until it
  was removed on 2026-11-30 (dash-mag's clipping holds the same recording, the first stage below) —
  `cargo test -p dash-train clip`, also with `--features cuda` and, twice, `cuda,fusion,autotune`
  (2026-10-28): on up to 2.19M f32 and bf16 elements both sides generate from the same seeds, the
  2-norm's total is within 1.59e-7 of the exact one in f32 and 2.77e-5 in bf16, relative; torch's
  own f32 total, summed in eight lanes on the CPU, is up to 7.98e-6 from the exact one and 8.04e-6
  from this one, and every clipped gradient within 8.19e-6 of torch's in f32 and torch's bit for bit
  in bf16, where torch rounds the norms and the total to bf16 and this keeps f32 (2.62e-3 apart);
  the inf-norm exact; gradients under the bound unchanged bit for bit, a parameter held twice
  counted once, a frozen one skipped, and a total that is not finite scaling as torch's by default,
  or zeroing every gradient when asked.
  Removed on 2026-11-25 UTC, with no user in the training loop: its recording and tests now hold
  `dash_mag::optim::clip_grad_norm` (below).
- A seed fixes a `dash-train` run's weights on Flex, whatever the thread count (the loop and this
  test went to the application on 2026-11-30) — `cargo test -p dash-train --test epochs`: two epochs
  from scratch on a synthetic cache at 1 and at 4 threads, every tensor bit-identical, in batches of
  16 so that the neck's matrix product splits across the pool as well as the convolutions.
  It holds for one run per process: Flex draws initial weights and dropout masks from one generator
  per process, and two runs at once interleave their draws.
  The safetensors files can still differ byte for byte, because Burn writes their metadata keys in
  hash order.
- `dash-train predict` writes down a model's answers (the application's `predict` since 2026-11-30):
  each head's top-1 class for every frame of a cache's split, in the cache's order, the heads in the
  model's order — `cargo test -p dash-train --test predict`, against the module's own predictions,
  and the writer's unit test.
- `--image` resizes exactly as Pillow does — byte-for-byte on Pillow's decoded pixels (2 synthetic
  cases, a public test image, 30 real 1280x854 frames); decode differs from libjpeg-turbo by at most
  2 levels after resize.
  The code is the `dash-image` crate; `cargo test -p dash-image -- --include-ignored` runs the
  synthetic and public-image cases.
- The training operations in `dash-ops` agree with values recorded from PyTorch 2.13, transformers
  5.15 and fla 0.5.2 on seeded inputs: the references on the CPU, `cargo test -p dash-ops`; the CUDA
  kernels against the recordings and the references, `CUBECL_CUDA_TF32=0 cargo test -p dash-ops
  --features cuda`, also with `fusion` and `autotune`; and through wgpu on lavapipe and on OpenGL
  over D3D12, and on CubeCL's CPU runtime, where each device runs the kernels it has what they ask
  for and the references otherwise (`--features wgpu` or `cpu`, with `DASH_OPS_DEVICE` naming the
  device) (2026-10-25; extended 2026-10-27).
  Each figure is the largest error, as a share of the largest reference value, that any comparison
  the tests print reaches in any of those builds, given to three figures and rounded up; with
  autotune, which picks kernels by timing and so varies between runs, over at least two runs of each
  build, and twenty more for checkpointing; for an operation unchanged since an earlier set of runs,
  over those too:
  - the chunked gated delta rule: output, final state and all six gradients within 1.13e-6 of
    transformers in f32; from bf16 inputs within 2.41e-3 of the exact result on the recorded case
    through the reference and 6.12e-3 on the tensor cores, where transformers' own bf16 path is
    8.06e-3 off (packed, 5.58e-3 against fla's own 6.36e-3); the kernels within 1.20e-6 of the f32
    reference in f32, 1.13e-2 from bf16 inputs at larger shapes (a gradient of `g`, a difference of
    sums within each chunk; 7.02e-3 elsewhere) and 7.46e-4 from f16, heads up to 256 wide; packed
    variable-length sequences within 1.23e-6 of transformers in float64 called once per sequence,
    and of fla's packed f32 path within 2.04e-6, and bit-identical to calls on one sequence each;
  - its recurrent step: output 4.68e-7, state 2.55e-7, gradients 1.25e-6, also continuing from the
    state a chunked pass over a prompt leaves; packed steps within 3.34e-7;
  - attention, for every mask (none with `Tq != Tk`, causal with `Tq < Tk`, key padding with queries
    that see no key, packed sequences, sliding windows) and both ways of summing the query gradient:
    the f32 reference within 4.06e-7 of PyTorch's SDPA in float64 on Flex, 5.29e-7 on CUDA (7.11e-7
    with autotune), 8.12e-7 on lavapipe, 5.08e-7 on OpenGL and 5.29e-7 on CubeCL's CPU runtime; the
    bf16 kernels within 4.15e-3 and the f16 ones within 7.09e-4; against the f32 reference over
    several tiles 7.31e-3 for the queries' gradient in bf16, at queries that see few keys, and
    4.53e-3 for the rest; the second of two segments, its queries against both segments' keys, gives
    the whole sequence's rows, and the two backward passes the whole one's gradients (4.63e-3 in
    bf16, 7.23e-7 in f32); by default every output and gradient the same bits from run to run, and
    with atomics the query gradient within 5.24e-4 of its largest value of the default's, the rest
    still the same bits;
  - the low-rank product `base + scale (x U) V`: within 6.74e-7 of the exact result in f32, 3.30e-3
    from bf16 inputs and 2.78e-4 from f16, and on CUDA bit-identical to PyTorch's at ranks 16 and 64
    with a base;
  - chosen-token log-probabilities: 5.01e-7, the gradient 7.02e-7 (3.29e-3 once rounded to bf16),
    the entropy 1.08e-6;
  - cross-entropy fused with the output layer: loss and log-probabilities within 1.43e-7 of PyTorch
    in float64, the entropy 7.37e-7 and the hidden states' and the weight's gradients 3.59e-6 in
    f32; 4.86e-3 for the gradients from bf16 inputs. At a width of 1024 from bf16 the matrix
    instructions add towards zero, on CUDA (RTX 5070 Ti) and on ROCm (Radeon 890M) alike: 84% and
    83% of 71,423 logits are nearer 0 than their sum in f64, where the f32 kernels of both have 50%.
    The log-probabilities are then within 4.5e-7 and 6.0e-7 of Flex's, 0.6% of what the roundings of
    independent products allow, which logits rounded to bf16 exceed;
  - causal depthwise conv1d of widths 1 to 8, with and without a bias and SiLU: the output within
    1.41e-7 of PyTorch in float64 (the decoding step's 2.18e-7) and the gradients within 6.02e-7 in
    f32, and over a thousand steps of 1544 channels the devices within 2.36e-6 of Flex for the
    weight's and bias's sums and 2.35e-7 for the rest; 3.63e-3 in bf16, where PyTorch's own bf16 is
    5.05e-3 off; from initial states and over packed sequences, 4.42e-7 in f32 (the output 1.74e-7)
    and 2.70e-3 in bf16, the final states exact, packed sequences bit-identical to one call each but
    for the weight's and bias's sums (3.26e-7), and a sequence continued from its first part's final
    state equal to the whole, the outputs to the bit, the gradients within 1.27e-6;
  - activation checkpointing: plain autodiff's gradients bit for bit, in f32 and bf16, on the CPU
    and on CUDA with Burn's default kernels or autotune, but where a layer norm, which Flex fuses
    outside autodiff and decomposes when recorded, moves them by up to 2.78e-7; with fusion within
    2.46e-7 in f32, and 4.12e-7 with autotune as well (over 37 runs); a stack of attention blocks on
    `dash_ops::attention`'s kernels at 1000 tokens bit for bit too, by default, and with the query
    gradient summed by atomics within 1.65e-3 in bf16; stacks of LoRA'd blocks with a frozen base,
    their low-rank terms on `dash_ops::lowrank`'s kernels (`tests/checkpoint_lowrank.rs`, moved from
    dash-lora with a local projection computing what its layer computed), f32 and bf16 bit for bit,
    on Flex, on CUDA, also with `fusion` and `autotune`, and on the R9700 (2026-11-20 UTC; in bf16
    on 2026-10-26 they were not, as far from the same stack in f32 as plain autodiff's, the ratio
    0.83 to 1.29 over 64 stacks, where on 2026-11-20 every one is 1.00 on Flex, CUDA and the R9700);
  - sampling the next token, greedy or at a temperature with top-k, top-p and masked ids, held to
    its definition rather than to a recording, its figures absolute, in nats (2026-10-28): greedy
    gives Burn's argmax and its log-probability within 7.90e-7 of float64; the tokens drawn follow
    the distribution they are drawn from by a chi-square test at α = 1e-4 over 98304 draws in each
    of 16 cases, the largest statistic 0.485 of its bound, and the three log-probabilities returned
    with them, under the model, under the model at the temperature and under the distribution drawn
    from, are within 4.70e-7 of float64 (5.74e-7 among tied bf16 logits, 1.01e-6 where top-p's cut
    takes its slower passes, and the tempered one 1.35e-6 at 248320 tokens on CUDA), and where two
    of them are one number by the definition, at temperature 1 or with nothing cut, the same bits;
    the Gumbel variates within 1.02e-6 of float64 on CUDA, Flex and the CPU runtime and 5.05e-6 on
    lavapipe and OpenGL, whose logarithm is less exact; on CUDA the kernel draws the reference's
    tokens in every case, its log-probabilities within 1.91e-6 of the reference's, and the same bits
    from run to run.
- The same `dash-ops` tests pass on ROCm — on a Radeon AI PRO R9700 (gfx1201, RDNA4, 32 GB) under
  WSL2 with ROCm 7.2.1, cubecl-hip 0.11.1 building against it as it is, `HSA_ENABLE_DXG_DETECTION=1
  DASH_OPS_DEVICE=rocm cargo test -p dash-ops --features rocm`, 180 green (2026-11-15 UTC, release
  build, with the chunked delta rule's forward on the matrix products; the 180th is the quantized
  linear's `matrix_products_whole_inputs`, which came after the 179 counted earlier that day with
  the forward passes of attention and the chunked delta rule on kernels; 175 on 2026-11-13, before
  the quantized linear's 3 and the delta rule's test of its two state passings), on a 4-core x86-64
  host without AVX-512: conv1d and its state, the gated delta rule chunked, packed and recurrent,
  attention for every mask and decoding against a cache, the chosen-token log-probability, the fused
  loss, the low-rank product, activation checkpointing and sampling.
  ROCm's f32 attention sets three of the CubeCL bounds (dv 4.01e-7 on the causal records, dq 5.22e-7
  and dk 4.23e-7 on the mask records), and Flex on that CPU, whose SIMD kernels sum in other orders
  than with AVX-512, two (attention's dq 4.97e-7, the layer norm stack's 3.79e-7); conv1d's errors
  there are within CUDA's bounds, bf16's the same to three digits.
  With 64 KiB of shared memory the sampler's top-p kernel holds 4096 candidates, where CUDA's holds
  8192, and its four routes give the reference's tokens.
  Which path runs differs from CUDA, and the tests hold whichever runs: on gfx1201 the kernels take
  conv1d, the chosen-token log-probability, sampling, the recurrent delta step and attention's
  decoding against a cache (at batch 1 and 32, caches to 32k, heads of 256), attention's forward a
  kernel of its own for the card's 16x16x16 matrix products, and the chunked delta rule's forward
  kernels of its own for those products from bf16 and f16 (its f32 kernels from f32), and
  attention's backward kernels of its own for them too, and the chunked delta rule's backward
  kernels of its own for them from bf16 and f16 (its f32 kernels, in 64 KiB now, from f32; next
  section).
  `cargo test --no-fail-fast -p dash-mag --features rocm` on the same card: 80 tests and the doctest
  green (2026-11-15 UTC, release build, `put_along_axis_owned`'s test among them; 77 on 2026-11-13),
  every test process exiting cleanly since 2026-11-16 UTC (`operations_dtypes.rs` waits for its
  work; below).
- A decoding step replayed from a device graph (`dash_mag::step::Stepper` with
  `StepOptions::replay`) gives the bits of the step run directly, and without replay is the call
  itself — `cargo test --release -p dash-mag --features cuda --test replay`, 13 green on an RTX 5070
  Ti under WSL2, and 13 with `cuda,fusion` (2026-12-03): a small hybrid step (a convolution and the
  gated delta rule's state, attention against caches written at each row's position, a greedy token)
  equal bit for bit at every step at 3 and 5 rows, with the tokens set by the caller at two steps
  and one recording for each number of rows; the step called once a step without replay and only to
  warm up and record with it; the tensors a new state brings, and only those the caller set, copied
  in (`Stepper::copied`); a state tensor still held elsewhere refused rather than written over, and
  the recording dropped with the refusal; a successor of another shape refused; a state returned
  unchanged, returned swapped, or as a transposed view of itself (without fusion), and a transposed
  view handed back by the caller, each giving what the direct step gives; a first state the caller
  keeps, or the source of a first state that is a view of it, left as it was; a state another
  stepper returned, from a recording of the same shape, copied in; a step that panics while it is
  recorded leaving the device working.
  The same 13 green on a Radeon AI PRO R9700 (gfx1201) under WSL2 with ROCm 7.2.1 (`--features
  rocm`, `HSA_ENABLE_DXG_DETECTION=1`, `--test-threads=1`, 2026-12-03): HIP's graph capture records
  and replays there.
  The same 13 green on Flex, where nothing records.
  Ten mutants planted by hand on the copies in, the refusal, the write back, the warm-ups, the
  state's origin and the end of a recording each failed at least one of these tests, all ten run on
  the RTX 5070 Ti with `--features cuda` (without fusion), none on ROCm or with fusion.
  While a step records nothing else may use the device (CUDA's global capture mode, which CubeCL
  opens): the tests run one at a time.
- A linear layer over GPTQ's symmetric 4-bit weights (`dash_ops::quant`,
  `dash_mag::ops::quantized_linear`), read packed as the checkpoint stores them, holds to its f32
  definition — `cargo test -p dash-ops -p dash-mag --test quant` on Flex, with `CUBECL_CUDA_TF32=0`
  and `--features cuda` or `cuda,fusion,autotune` on an RTX 5070 Ti, and with `--features rocm` on a
  Radeon AI PRO R9700 (2026-11-13): the weight dequantized bit for bit to `(q - 8) · scale`; each
  output against the definition in f64 within what its path's roundings allow (`tests/quant.rs`'
  `allowed`: half a unit of `x`'s dtype for the output's rounding, and for `W`'s and the product's
  where the path rounds them, beside an f32 term for the sums), at most 0.96 of it on the exact
  paths from bf16, 0.78 from f16 and 0.15 on the prefill path (Flex and the RTX 5070 Ti), and 0.26
  on the R9700's matrix kernel (2026-11-15 UTC, with 8 and 9 rows among the cases, which on the
  R9700 fall on either side of the matrix kernel's line); relative to the output's largest value,
  the largest measured were 4.64e-7 in f32 (at 100 rows), 2.53e-3 from bf16 (at 8 rows; 2.13e-3
  before the 8- and 9-row cases) and 2.64e-4 from f16 (at 5 rows) where the decoding kernels (up to
  16 rows on the RTX 5070 Ti; on the R9700 up to 16 in f32 and up to 8 in bf16 and f16) or the
  reference (Flex, every row count) run, at rows 1, 5, 8, 9, 16, 17 and 100 on Flex and the RTX 5070
  Ti (2026-11-15 UTC), the same on Flex and both cards to the bit at rows 1, 5 and 16 (2026-11-13);
  and past 16 rows, where the prefill path rounds `W`, and the product before the bias, to bf16 or
  f16, 3.78e-3 and 4.28e-4 on the RTX 5070 Ti (both at 100 rows, 2026-11-15 UTC; the same on
  2026-11-13, when the R9700 gave the same bits there); on the R9700 the kernel on matrix products
  now takes every call past 8 rows, rounding `W` as the prefill path does and the output once: with
  the inputs split between cubes (17 and 100 rows of 40 outputs) 2.86e-3 and 3.26e-4, at 16 rows
  2.67e-3 and 3.01e-4, and whole (1024 rows of 1024 outputs, `matrix_products_whole_inputs`) 3.62e-3
  and 4.27e-4, f16's 3% under its bound (2026-11-15 UTC); through dash-mag the same bits as
  dash-ops; a stored zero other than 8 (GPTQ v1's `0x77777777`), a reordered `g_idx`, shapes that
  disagree and scales not f16 refused.
  Its backward pass, the weight frozen, holds to its definition (`dash_contract::quant`, Backward) —
  `tests/quant.rs`' `backward_gives_x_and_the_bias_their_gradients` on Flex, with
  `CUBECL_CUDA_TF32=0` and `--features cuda` or `cuda,fusion,autotune` on an RTX 5070 Ti, and with
  `--features rocm` on the R9700, the same figures on each (2026-11-20 UTC), at 1, 9 and 100 rows
  from f32, bf16 and f16: every element of `x`'s gradient against `dy Wᵀ` in f64 within what summing
  in f32 and its one rounding allow (at most 0.08 of it in f32 and 0.99 from bf16 and f16, the
  rounding to `x`'s dtype), the bias's against the sum of `dy` over the rows likewise (0.79, a bf16
  bias at 100 rows), a bias in f32 beside `x` in bf16 or f16, beside a frozen bias `x`'s gradient
  the same bits and none for the bias, and nothing recorded where neither asks for a gradient;
  through dash-mag's `vjp` on Burn the same bits as dash-ops' own under Burn's autodiff, `x`'s
  gradient, the bias's and a captured constant `x`'s output (`tests/quant.rs` there, Flex, CUDA and
  the R9700).
  On MLX, `cargo test -p dash-mlx --test quantized` and `cargo test -p dash-mag --test quant` on an
  Apple M6 with a prebuilt MLX 0.32.4 and `MLX_ENABLE_TF32=0` (2026-11-14, and dash-mag's again
  2026-11-15 UTC): GPTQ's words repacked into MLX's layout dequantize by MLX bit for bit to `(q - 8)
  · scale` with f32 scales, to that rounded once with f16, and with bf16 to `q - 8` times the scale
  rounded to bf16, rounded once (within one bf16 unit of `(q - 8) · scale` rounded once); through
  dash-mag, the scales in `x`'s dtype, each output against the definition in f64, at 1, 8, 9, 32, 33
  and 40 rows (for this shape on the M6, MLX's vector path, which never forms `W`, up to 32 rows,
  and its matrix path from 33), within its own bound, derived from what the path may round, which a
  path computing exactly what it may cannot exceed: from bf16 the scales' rounding, on the matrix
  path `W`'s, the f32 sums over `in` in any order, the product's rounding to `x`'s dtype and the
  sum's with a bias, each from the output's own terms; at most 1.52e-3 of it in f32, 0.272 from bf16
  and 0.225 from f16 (2026-11-15 UTC); relative to the output's largest value, the largest errors,
  as before, 1.92e-7, 3.44e-3 and 4.36e-4, each reached at 40 rows; the bias's part held exactly,
  the same bits as the product rounded to `x`'s dtype with the bias added in f32 and the sum rounded
  once; a stored zero other than 8, an `x` that disagrees with the weight and a group other than 128
  refused.
  Its backward there holds to the definition too, through dash-mag's `vjp` (`the_backward_on_mlx`,
  `--release` and not, 2026-11-20 UTC, five runs, the same lines; the forward's lines as before), at
  1, 3, 4, 9 and 100 rows of 16 and 1024 outputs from f32, bf16 and f16: every element of `x`'s
  gradient against `dy Wᵀ` in f64 within its own bound, derived from what its path rounds — below 4
  rows in bf16 and f16 dash-mlx's backward in f32 with `W` exact, taken there because MLX's vector
  path, from 1024 outputs on, rounds the parts of its split sum to `x`'s dtype and adds them in it;
  from 4 rows MLX's own matrix path, which rounds the scales from bf16 and `W` to `x`'s dtype as the
  forward's does; the f32 sums in any order and the one rounding — at most 0.135 of it in f32, below
  4 rows 0.952 from bf16 and 0.928 from f16, on the matrix path 0.380 and 0.573; relative to the
  largest value, 9.61e-7, 4.27e-3 and 4.74e-4; the bias's gradient, the sum of `dy` in f32 rounded
  once, within its own (at most 0.996, the rounding); a bias in f32 beside `x` in bf16 or f16,
  beside a frozen bias `x`'s gradient the same bits, rows on a batch axis the same bits as one
  matrix of them, and the output inside `vjp` and on a captured constant `x` the forward's bits.
  The zero point was settled from a published checkpoint, `Qwen/Qwen3.5-27B-GPTQ-Int4` on Hugging
  Face at revision 8f0c09f227ae570e79617c6d9172b59df9c16081,
  `model.safetensors-00008-of-00011.safetensors`, read by byte range: every `qzeros` word of layer
  0's `gate_proj` and `down_proj` (87,040 each) is `0x88888888`, `g_idx` is `i / 128` throughout,
  and the first 4 Mi values of each `qweight` centre on 8 (8 the most frequent; 7 and 9 within 0.11%
  of each other).
- `dash_mag::peft` reads and writes PEFT 0.20's adapter files as host data, naming no tensor and
  neither side, and gives a backend's layers their adapters through `AdapterLayer` — `cargo test -p
  dash-mag --test peft_format`, 16 green on Flex (2026-11-24 UTC): the four `peft_*` fixture
  adapters (in dash-mag's `tests/fixtures/lora`) written back byte for byte, in memory and through
  the file system, and applied to layers that keep host data and read out of them byte for byte; two
  adapters PEFT saved from one model, read into one set of layers under their names, one trainable
  and one frozen, and written back in PEFT's layout, each file byte for byte; a frozen adapter
  beside the default; shapes that do not fit refused before any layer changes; per-module ranks and
  scales as PEFT computes them under `rank_pattern`, `alpha_pattern` and rsLoRA, to the bit; a new
  configuration as PEFT writes one, and its text as Python's `json.dumps` prints it; pattern keys
  matched on whole path components as PEFT matches them; DoRA, a LoRA bias, other PEFT types, a
  trained bias, aLoRA, other initialisations and a regular expression in a pattern refused; a host
  tensor refused unless its bytes hold its shape; an adapter of rank 0 into layers and back, and
  through its files byte for byte.
  The tests that needed no tensor library came from dash-lora, and the rank-0 case from dash-mlx;
  they ran in `dash-peft` until it was folded into dash-mag (2026-11-24), where they run unchanged.
- `dash-mlx` sits directly on Apple's mlx-c 0.8.0, through a thin layer of its own, with mlx-rs and
  mlx-sys gone, and what it computes did not move — on an Apple M6 (32 GB), MLX 0.32.4,
  `MLX_ENABLE_TF32=0 cargo test --locked -p dash-mlx`, 97 green, the 88 of before and 9 of the
  layer's own, prebuilt and built from source (2026-10-31), and with the prebuilt MLX every one of
  the 2596 lines the 88 print with `--nocapture --test-threads=1` the same as through mlx-rs.
- `dash-mlx` reaches MLX's checkpoint, custom VJP and Metal kernels from Rust, on an Apple M3 Max
  with a prebuilt MLX 0.32.4, then through mlx-rs and mlx-sys, and on an Apple M6 through mlx-c as
  above — `MLX_SYS_PREBUILT=<prefix> cargo test -p dash-mlx --test hooks`, 8 green (2026-10-29 and
  2026-10-31): a checkpointed function gives the function's outputs and gradients bit for bit and
  calls it again in the backward pass; a custom VJP runs the backward pass it is given, and an error
  or a panic in that pass reaches the caller; a Metal kernel gives what MLX's operations give within
  one unit in the last place of the output's dtype (the largest absolute difference 9.54e-7 in f32,
  6.25e-2 in bf16 and 7.81e-3 in f16, on values below 16), fills its outputs with the value it is
  given, and a source that does not compile is an error.
- `dash-mlx`'s causal depthwise conv1d takes dash-contract's options and runs dash-conformance's
  `conv1d` and `conv1d_state` tests through an MLX adapter on an Apple M3 Max, MLX 0.32.4, under
  dash-ops' bounds for the runtimes other than CUDA — `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0
  cargo test -p dash-mlx --test conv1d`, 10 green (2026-10-29): widths 1 to 8, with and without a
  bias and SiLU, from initial states and over packed sequences, the largest error over every
  comparison 6.02e-7 in f32 (the output 1.60e-7, the initial state's gradient 1.19e-7, the decoding
  step 1.82e-7), 3.63e-3 in bf16 and 3.38e-4 in f16, the final and new states exact; a sequence
  split in two the whole, its outputs and final states exact; packed sequences one call each, exact
  but for the weight and bias gradients' sums (within 1.72e-7); empty sequences passing their states
  through; a prefill then single steps the sequence's outputs, exactly; Metal kernels for widths 2
  to 8, which the adapter checks ran exactly where they take the call, within 2.68e-7 of the
  reference built from MLX's operations at 1000 steps of 1544 channels, the final states exact, and
  each kernel run twice the same bits in f32 and bf16.
- `dash-mlx`'s gated delta rule, chunked and recurrent, takes dash-contract's options and runs
  dash-conformance's `gated_delta_chunk`, `gated_delta_packed` and `gated_delta_recurrent` tests
  through the MLX adapter, under dash-ops' bounds, on an Apple M3 Max, MLX 0.32.4 —
  `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0 cargo test -p dash-mlx --test gated_delta_chunk
  --test gated_delta_recurrent --test gated_delta_packed`, 15 green (2026-10-29): the chunked rule's
  output, final state and every gradient within 1.06e-6 of transformers in f32 and 1.46e-6 of torch
  in float64 over packed sequences (2.34e-6 of fla), 2.59e-3 from bf16 inputs; its Metal kernels
  within 3.93e-7 of the same rule as MLX's operations at 6144 tokens; the step within 2.60e-7
  (output) and 1.27e-7 (state) of transformers in f32, its gradients 1.25e-6, from bf16 inputs
  within 6.94e-3 of transformers' own bf16 path (which normalises in bf16), and decoding from the
  state a chunked prompt leaves, which dash-mlx's chunked rule leaves within 1.33e-6 of
  transformers'; the kernels ran exactly where they take the call, as the adapter checks; packed
  sequences bit-identical to calls on one sequence each; each kernel run twice the same bits in f32
  and bf16.
  The f32 bounds need `MLX_ENABLE_TF32=0`: MLX's f32 products run in TF32 otherwise, 5e-4 to 7.6e-4
  off on the M6.
- `dash-mlx`'s chosen-token log-probability and entropy takes dash-contract's `logprob` options (for
  `vocab_chunk` 0 its own choice, chunks of 3072, where dash-ops takes 4096 or 8192) and runs
  dash-conformance's `logprob` tests through the MLX adapter, under dash-ops' bounds, on an Apple
  M6, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0 cargo test -p dash-mlx --test
  logprob`, 8 green (2026-10-30): through its Metal chunk kernels and through MLX's operations, the
  log-probability within 8.82e-8 of PyTorch in float64, the entropy 1.08e-6 and the gradient to the
  hidden states 4.61e-7 in f32 (3.29e-3 from bf16 inputs, the gradient rounded to bf16), with and
  without masked ids, in chunks small and large, a masked target `-inf`, an empty batch empty; one
  pass over the vocabulary per block of rows each way, as the adapter checks; the kernels within
  2.16e-7 of MLX's operations at D 1024 over 20,000 tokens; two runs the same bits in f32 and bf16.
- `dash-mlx`'s attention takes dash-contract's `attention` options and mask and runs
  dash-conformance's `attention` tests through the MLX adapter on dash-ops' ten records, on an Apple
  M6, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0 cargo test -p dash-mlx --test
  attention`, 8 green (2026-10-30): every mask kind and grouped heads, through its tile kernels and
  through MLX's operations, the output, log-sum-exp and gradients within 3.81e-7 in f32 (dash-ops'
  few-roundings bounds) and 4.15e-3 in bf16 (its kernel bounds), the log-sum-exp 1.89e-7; several
  tiles to a block of keys, the last partial, within 9.95e-7 of plain attention in float64; a query
  that sees no key zeros and `-inf`; decoding, by a kernel that reads the cache in dash-ops' layout,
  attention with one query within 3.58e-7 (bf16 within one rounding), with lengths and a window; two
  runs the same bits.
- `dash-mlx`'s low-rank product takes dash-contract's `lowrank` options, follows dash-ops'
  `lowrank`, and is held to dash-ops' fixtures by its own test until dash-conformance has it, on an
  Apple M3 Max, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0 cargo test -p dash-mlx
  --test lowrank`, 2 green (2026-10-29): within 3.78e-7 in f32, 3.30e-3 in bf16 and 2.78e-4 in f16
  of float64, the base's gradient exact. dash-mag's LoRA layer runs on it on MLX. dash-mlx's own
  LoRA layer, held to PEFT's recordings by its `tests/lora.rs` (2026-10-29) and reading and writing
  PEFT's files through `dash-peft` (`tests/peft.rs`, 2026-10-30), was removed on 2026-11-20, once
  dash-mag's passed `tests/lora_peft.rs` on MLX.
  With it went LoRA dropout on MLX (its layer applied PEFT's `lora_dropout` in training; dash-mag
  refuses an adapter that asks for dropout); its rank-0 adapter test is now dash-mag's
  (`tests/peft_format.rs` and `tests/lora.rs`).
- `dash-mlx`'s recompute (dash-ops' `checkpoint` on MLX) gives plain autodiff's gradients bit for
  bit on an Apple M3 Max, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> cargo test -p dash-mlx --test
  checkpoint`, 1 green (2026-10-29): a stack of four LoRA'd blocks, the input's gradient and all 24
  adapter gradients, in f32 and bf16, the layers holding their own arrays after; on an Apple M6 with
  MLX 0.32.4, the blocks' projections a local one that computes what LoRA's layer computes, the same
  (2026-11-20 UTC).
- `dash-mlx`'s fused linear cross-entropy takes dash-contract's `loss` options, follows dash-ops'
  `loss` and is held to its fixtures and bounds by its own tests until dash-conformance has them, on
  an Apple M3 Max, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> MLX_ENABLE_TF32=0 cargo test -p dash-mlx
  --test loss`, 14 green (2026-10-29): every case in its four variants (torch's defaults; label
  smoothing, a z-loss and masked ids; a sum with a masked target, `+inf`; each row's loss with
  another ignore index), through its Metal kernels and through MLX's operations, with both inputs
  taking a gradient, each term alone, a frozen weight and a frozen `hidden`: the loss within 1.38e-7
  of PyTorch in float64, the log-probability 1.37e-7, the entropy 7.37e-7, the gradients 2.22e-6 to
  the hidden states and 1.88e-6 to the weight in f32 (2.88e-3 and 3.43e-3 from bf16 inputs, rounded
  to bf16); f16 inputs f32's values to the bit; the kernels within 3.19e-7 of MLX's operations at D
  1024 over 20,000 tokens; two runs the same bits.
- `dash-mlx`'s sampler takes dash-contract's `SampleOptions`, follows dash-ops' `sample` (its
  definition, its cuts and ties, its Philox4x32-10 words and Gumbel variates) and returns the
  token's log-probability under the model, the tempered distribution and the one drawn from, held to
  dash-ops' sampling tests by its own port of them until dash-conformance has them, on an Apple M3
  Max, MLX 0.32.4 — `MLX_SYS_PREBUILT=<prefix> cargo test -p dash-mlx --test sample`, 13 green
  (2026-10-29): every draw against the definition in f64, the log-probabilities within 4.11e-7 (rows
  of a few tokens) and 9.95e-7 (up to 248,320 tokens); dash-ops' fifteen distribution cases, a
  sixteenth with masked ids under top-k at temperature 0.8, and the tied groups within their
  chi-square tests; greedy MLX's argmax in f32, bf16 and f16; the device's words Philox's token for
  token, the variates within 2.19e-6 of f64, and at 248,320 tokens every row the definition's token
  from the host's words; the three log-probabilities equal to the bit at temperature 1 with nothing
  cut; top-p's cut the definition's at 248,320 tokens on every row whose crossing is not within 2e-6
  of a tie group's end.
  On the M6 with MLX 0.32.3 (2026-10-28), over 163,840 cuts (`examples/sample_cuts.rs`) different on
  28 (1.71e-4), all near a group's end.
- `dash-mag`, on Burn, gives a model one source: every entry point is its dash-ops operation,
  outputs and gradients the same bits as calling dash-ops with Burn's autodiff, in f32 and bf16, and
  its LoRA layer held to PEFT's recordings (below), with PEFT's adapter files through the layers and
  back byte for byte — `cargo test --release -p dash-mag` on Flex, and with `CUBECL_CUDA_TF32=0` and
  `--features cuda` or `cuda,fusion,autotune` on an RTX 5070 Ti, 90 tests and the doctest green on
  Flex, on CUDA, on CUDA with `fusion` and `autotune`, and with `--features rocm` on the R9700
  (2026-11-20 UTC, release build), the kernels checked to have run on CUDA.
  One training step of a small hybrid model with LoRA (`tests/step.rs`), written only against the
  crate: the gradient within 2.23e-3 of central differences along a random direction; a prefix run
  once with its states handed on, within 2.88e-6 of the whole sequence's gradient, the loss within
  6.69e-8; across devices against the recording made on CUDA, relative to each array's largest
  value, f32 gradients within 6.56e-6 on Flex on two x86-64 CPUs (1.82e-6 on an AMD Ryzen 9 9900X,
  6.56e-6 on an Intel Xeon at 2.80 GHz, each the same at 1, 4 and 16 threads) and 4.65e-6 on CUDA
  with `fusion` and `autotune` (the largest of 19 runs, the smallest 1.16e-6), bf16's within
  1.17e-2.
- `dash-mag`, on MLX, runs that same source: every entry point is its dash-mlx operation, outputs
  and gradients the same bits as calling dash-mlx under MLX's vector-Jacobian product, in f32 and
  bf16, the kernels checked to have run, its LoRA layer dash-mag's own over dash-mlx's low-rank
  product (held to PEFT's recordings above), with PEFT's adapter files through the layers and back
  byte for byte, its `rms_norm` and `Rope` MLX's `fast` functions — `MLX_ENABLE_TF32=0 cargo test -p
  dash-mag` on an Apple M6 (32 GB), MLX 0.32.4 prebuilt, 82 tests and the doctest green (2026-11-14,
  rustc 1.99.1, with the MLX side of the quantized linear on top of 0b294ab), 90 at 97d87f7 and 91
  with the quantized linear's backward (2026-11-20 UTC, release).
  The same `tests/step.rs` as on Burn: the gradient within 1.95e-3 of central differences along a
  random direction; a prefix run once with its states handed on, within 1.45e-6 of the whole
  sequence's gradient, the loss the same; against the recording made on CUDA, relative to each
  array's largest value, f32 gradients within 5.58e-6 under the bound of 1e-5, stepped factors
  within 1.36e-6, the loss and the norm the same, the loss after a step within 1.13e-7; bf16
  gradients within 1.21e-2 under the bound of 2e-2, stepped factors within 9.71e-3, the loss within
  5.25e-5, the norm within 2.69e-4, the loss after a step within 1.11e-4.
  Those figures are the same on every run here, in debug and in release, prebuilt and built from
  source.
- `dash-mag`'s rotary embeddings hold to transformers 5.15's for every `rope_type` they take, and
  GPT-J's paired layout to GPT-J's — `cargo test --release -p dash-mag --test rope` on Flex, with
  `CUBECL_CUDA_TF32=0` and `--features cuda` or `cuda,fusion,autotune` on an RTX 5070 Ti, and with
  `--features rocm` on the R9700 (2026-11-21 UTC), against `LlamaRotaryEmbedding` with
  `apply_rotary_pos_emb`, and GPT-J's `create_sinusoidal_positions` with its own
  `apply_rotary_pos_emb`, recorded on torch 2.13 (CPU) from seeded `[1, 12, 2, 64]` inputs at
  positions up to 16392 (`tests/fixtures/rope`): the frequencies of `default`, `linear`, `yarn`
  (with and without `mscale`) and `llama3` the same bits as transformers' `inv_freq`, and
  `dynamic`'s within 3.64e-12 of the largest, for the length the rotation holds; YaRN's attention
  factor transformers' own; every rotation in f32 within 7.67e-8 of the largest output (1.32e-7 with
  `fusion` and `autotune`), YaRN's in bf16 the same bits (one bf16 unit with `fusion` and
  `autotune`, likely where the product and the sum fuse); one position at a time the range's bits.
  On MLX the default rotation is MLX's own and is left out; the other cases ran on an Apple M6 at
  10ef83e (MLX 0.32.4, 2026-11-21 UTC), every figure as above, with the powers in `frequencies`
  taken in f64 and rounded once: with `f32::powf`, the platform's `powf`, which is not correctly
  rounded everywhere, macOS's libm put `llama3`'s frequencies at base 500000 one to four f32 units
  off and its rotation 3.68e-4 (glibc 2.39 and 2.41 are one unit off for 1e6 raised to `32.0 /
  112.0` in f32, base 1e6 at dim 112, which the f64 power corrects on Linux too).
- `dash-mag`'s LoRA layer and AdamW hold to PEFT 0.20 and `torch.optim.AdamW` on the recordings
  dash-lora's layer was held to, now in `tests/fixtures/lora` — `cargo test --release -p dash-mag
  --test lora_peft` on Flex, with `CUBECL_CUDA_TF32=0` and `--features cuda` or
  `cuda,fusion,autotune` on an RTX 5070 Ti (with `autotune` four runs), with `--features rocm` on a
  Radeon AI PRO R9700, and with `MLX_ENABLE_TF32=0` on an Apple M6 with MLX 0.32.4 prebuilt
  (2026-11-20 UTC, on the M6 three runs printing the same lines), relative to each reference's
  largest value; on the R9700 every figure within the CUDA one below, its bf16 logits bit-identical
  and the third step 1.95e-3 from bf16; on the M6 every figure within the ones below but f32's third
  step, 1.53e-6, and bf16's gradients from torch's factors at step 1, 2.19e-3 (3.50e-5 absolute;
  Flex's 5.19e-4 below), the one layer bit-identical to PEFT's, the bf16 logits too but with no
  adapter chosen (1.45e-8), the bf16 gradients 1.00 times as far from the model in f64 as PEFT's
  own, and the two-adapter model's bf16 loss 9.54e-7 from PEFT's against a bound of 1e-6.
  One layer, x `[48, 96]`, W `[80, 96]`, r 16: the output and the gradients of `x`, A and B
  bit-identical to PEFT's with a bf16 and an f32 base, on Flex, on CUDA and on the R9700 (2.22e-7
  for the f32 output with `autotune`).
  Two blocks with LoRA on q_proj and v_proj, cross-entropy over 32 tokens, three AdamW steps from
  the same start: the logits within 2.60e-7 in f32, bf16 bit-identical on Flex and within 4.53e-4 on
  CUDA (a logit one bf16 unit apart); the loss within 9.54e-7; the factors' gradients within 8.68e-7
  in f32, from a bf16 base 3.22e-7 on Flex and 1.87e-3 on CUDA, there 0.95 to 1.04 times as far from
  the same model in f64 as PEFT's own; after the first step 8.35e-8 in f32 (5.27e-5 from bf16 on
  CUDA); after the third 1.47e-6 in f32 and 4.16e-3 from bf16 (3.68e-3 on Flex), where from torch's
  own factors after the first step a bf16 activation rounds to its neighbour (on Flex the loss
  2.77e-5 apart, the gradients 5.19e-4) and the steps after compound it; this AdamW alone on torch's
  gradients within 1.64e-7 after three steps, where Burn's was 2.3e-7 on Flex and 3.4e-7 on CUDA
  with `fusion`.
  Two adapters over one base (a trainable `default`, a frozen rsLoRA `reference`): the logits under
  each choice and with none within 3.48e-7 of PEFT's `set_adapter` and `disable_adapter()` in f32,
  from a bf16 base bit-identical on Flex and within 4.53e-4 on CUDA, and the same bits as a model
  holding that adapter alone; under `default`, `CE + 0.5 KL(default || reference)` within 9.54e-7,
  `default`'s gradients as above, and one AdamW step within 1.94e-6 of PEFT's, the same bits as the
  step of a model holding `default` alone, AdamW holding moments for `default`'s factors alone and
  `reference`'s factors unmoved.
- `dash-mag` holds the training modules that need no new operation, written once and moved from
  `dash-train`: `OneCycleLR` (`schedule`), the masked, class-weighted multi-head cross-entropy
  rewritten over its tensor (`loss`), macro-F1 (`metrics`) and the choice of a calibration shift
  (`calibrate`); and its AdamW and clipping hold to the torch 2.13 recordings that held
  `dash-train`'s, moved to `tests/fixtures`, at `dash-train`'s bounds — `cargo test --release -p
  dash-mag --test optim_torch --test schedule --test loss --test metrics --test optim`, 27 green on
  Flex on an AMD Ryzen 9 9900X, and the whole crate, with the PEFT module beside them, 128 tests and
  the doctest (2026-11-25 UTC); the same modules before the PEFT module was folded in beside them
  ran on CUDA on an RTX 5070 Ti with `CUBECL_CUDA_TF32=0`, 113 tests and the doctest, and the five
  targets above 27 green with `cuda,fusion,autotune`, and on MLX 0.32.4 on an Apple M5, 113 tests
  and the doctest (2026-11-25, 01:11 to 01:17 UTC): one AdamW, beta1 set before each step from the
  schedule and each of two groups' parameters updated at its own schedule's rate, fed the same
  synthetic gradients as `torch.optim.AdamW` under OneCycleLR for all 1875 steps, ends within
  2.38e-7 of it (bound 1e-6; `dash-train`'s 2.4e-7); OneCycle's rate and beta1 within 2.22e-16
  relative of torch's at every step (bound 1e-12); clipping by the global norm on the nine recorded
  cases, up to 2.19M elements, the 2-norm's total within 1.59e-7 of the exact one in f32 and 2.77e-5
  in bf16 (bounds 1e-6 and 5e-5), torch's own up to 7.82e-6 from it in f32 and 2.59e-3 in bf16 (1e-5
  and 7.91e-3), every clipped gradient within 7.97e-6 of torch's in f32 (1.05e-5) and torch's bit
  for bit in bf16, the inf-norm exact, gradients under the bound unchanged bit for bit, a frozen
  parameter and one outside the loss simply not listed, and a total that is not finite scaling or
  zeroing as torch's; the loss within 1e-6 of torch's `CrossEntropyLoss(weight, ignore_index=-100)`
  per head and of the mean over the heads with a target, its gradient through `vjp` within 1e-7 of
  the weighted softmax less the target in f64, and what does not fit refused.
  AdamW counts each parameter's steps, as torch does: one that joins at the third step gives the
  same bits as in an optimiser that starts with it, and a resumed run that puts each count back
  continues to the bit.
  Forty-two planted mutants: forty fail at least one of these tests, and the two that pass change no
  value the tests can see, the warm-up's last step taken from the second phase (both phases give the
  same f64 rate and beta1 there) and clipping's coefficient not set to 0 under `NonFinite::Zero`
  (where the total is not finite it is already 0 or NaN, and every NaN is zeroed after).
- `conv2d` and batch normalisation, the next stage of the one training stack, hold on Flex, with
  `cuda`, with `rocm` and on MLX: `conv2d` in dash-contract (torch's `F.conv2d`, NCHW and OIHW,
  stride, padding, dilation, groups and an optional bias; f32, bf16 and f16 refused until they are
  held), on dash-ops as Burn's own convolution and backward pass, on dash-mlx as MLX's `conv2d`
  between transposes to its channels-last layout (built and run on the Mac), and through dash-mag;
  batch normalisation written once in `dash_mag::norm` from the tensor's reductions, training an
  argument, the new running statistics outputs without a cotangent and constants to any gradient (a
  cotangent on them alone gives `x`, the weight and the bias gradients of zero, and fails with their
  `stop_gradient` removed), the running variance unbiased as torch keeps it, gradients through `vjp`
  (no closed form); and `dash_mag::use_device`, the device chosen by its index before the first
  tensor — on an AMD Ryzen 9 9900X (2026-11-25 UTC): `cargo test --release -p dash-ops --test
  conv2d`, dash-conformance's `conv2d` body on fourteen cases recorded from torch 2.13 in float64
  (`tools/record_conv2d_batch_norm.py`), every element of the output and of the input, weight and
  bias gradients within its count of roundings (`2^-24` of the sum of its terms' magnitudes, `n + 1`
  allowed for `n` terms), at most 2.58, 2.38, 3.06 and 0.46 of them; `cargo test --release -p
  dash-mag --test batch_norm`, seven cases in training and in eval mode, every element within `m +
  8` roundings of its magnitude (8 for eval's output and input gradient), at most 1.46 for the
  output in training and 1.89 in eval, 0.89 and 2.21 for the input gradient, 0.89 and 0.53 for the
  weight's and bias's, 1.50 and 0.77 for the running mean and variance, the output in both modes
  Burn's `batch_norm_train` and `batch_norm` bit for bit and the gradients within 0.89 roundings of
  Burn's closed form; the whole crates of this tree 91 green and 2 ignored (dash-ops), 139 tests and
  the doctest (dash-mag, `the_new_running_statistics_carry_no_gradient` among them), 2
  (dash-contract), on Flex; 26 of 27 mutants planted by hand caught, the 27th (`use_device` taking a
  second index once one is chosen) reachable only with `cuda` or `rocm`, and caught there.
  On the devices, in f32 (2026-11-25 UTC), the tree before
  `the_new_running_statistics_carry_no_gradient` was added, its dash-mag 138 tests and the doctest
  (the new test has not yet run on any device): with `cuda` on an RTX 5070 Ti, `CUBECL_CUDA_TF32=0`,
  dash-ops' `conv2d` 6 green with and without `fusion,autotune`, and the whole dash-mag 140 (the
  138, the doctest and `tf32`'s one test, which runs only with `cuda`); with `rocm` on a Radeon AI
  PRO R9700 (ROCm 7.2.1 under WSL2), dash-ops' `conv2d` 6 and the whole dash-mag 139 (the 138 and
  the doctest), once `tests/conv2d.rs` read a result before it ended (the HIP teardown crash
  recorded below; 10 runs clean after); on MLX 0.32.4 on an Apple M5, `MLX_ENABLE_TF32=0`, the whole
  dash-mlx 95 and dash-mag 139 (the 138 and the doctest).
  The largest over the 14 `conv2d` cases, in roundings, output, input, weight and bias gradients:
  2.58, 2.38, 3.06, 0.46 on Flex; 3.62, 3.10, 3.06, 0.53 with `cuda` and with `rocm`; 2.90, 3.02,
  2.74, 1.33 on MLX, every one inside its n + 1.
  Batch normalisation's largest on every device 2.22 roundings (CUDA and ROCm, training's output),
  inside its allowance.
  The whole dash-ops crate with `cuda` was stopped after 41 green to give the card back.
- MobileNetV3-Small over dash-mag's tensor, the third stage of the one training stack, ran on Flex,
  with `cuda` and on MLX: `dash_models::mag::MobileNetV3Small` (the `mag` feature) beside the Burn
  module, which stays the reference, with any number of heads, reading the same safetensors (torch's
  names and layouts, `neck.0` and `heads.N`) as strictly, for inference (batch norm in eval mode, no
  dropout; built from its weights, so initial values and dropout's masks wait for training); and
  `relu`, `hard_sigmoid` and `hard_swish` written once in `dash_mag::activation` from comparisons,
  `select` and arithmetic, `hard_sigmoid` in Burn's arithmetic (`x · (1/6) + 1/2`, held to `[0,
  1]`), each gradient through `vjp` the derivative of its piece and 0 on the boundaries, as torch
  2.13's — on an AMD Ryzen 9 9900X (2026-11-25 UTC): `cargo test --release -p dash-models --features
  mag,pytorch --test mag -- --include-ignored`, 5 green, torchvision's checkpoint gives 258 @
  11.728306 on the recorded input with every one of the 1000 logits within 2.63e-5 of tract
  (13.128333 and 2.25e-5 through `dash-image`), the Burn module's logits bit for bit, as are three
  heads from seeded weights at a batch of two of 96 x 80; the bits hold because the pool and the
  linear layers follow Flex's order of sums: global average pooling is `mean_axis` over the third
  axis of `[N, C, H x W, 1]`, which Flex sums one value after another as its `adaptive_avg_pool2d`
  does (over the last axis it sums in SIMD lanes: 1.14e-5 from the Burn module's logits), and the
  linear weights are transposed once when read (against a transposed view, 1.24e-5); `cargo test
  --release -p dash-mag --test activation`, 6 green, within 1.03 and 1.51 roundings of the f64
  definitions, gradients within 1.30 and 1.79, Burn's own activations bit for bit on Flex; the whole
  dash-mag 145 tests and the doctest; 30 of 31 mutants planted by hand caught, the 31st (padding `k
  / 2` for `(k - 1) / 2`) the same for odd kernels.
  With `cuda` on an RTX 5070 Ti, `CUBECL_CUDA_TF32=0` (2026-11-26 UTC): `cargo test --release -p
  dash-models --features mag,pytorch,dash-mag/cuda --test mag -- --include-ignored`, 5 green, the
  Burn module's logits bit for bit there too, from seeded weights and on both inputs, 258 @
  11.728301 within 3.34e-5 of tract (13.128327 and 2.53e-5 through `dash-image`); with
  `dash-mag/fusion,dash-mag/autotune` 5 green but not the Burn module's bits: 1.00e-5 from them on
  the recorded input and 1.53e-5 through `dash-image` (258 @ 11.728305, within 1.91e-5 of tract;
  13.128330 and 1.63e-5), the seeded heads 5.96e-8 to 1.19e-7 in one run and 4.47e-8 to 5.22e-8 in
  another, likely because autotune chooses its kernels in each process and fusion groups the two
  models' different sequences of operations differently (not isolated); `cargo test --release -p
  dash-mag --features cuda`, 145 tests and the doctest (the 6 `activation` tests but the one held to
  Burn's own activations on Flex, and `tf32`'s), `activation` at the same roundings as on Flex and
  `the_new_running_statistics_carry_no_gradient` among them.
  One frame's time on Flex, the gateway's model beside the Burn module, 224 x 224 at a batch of one
  with one head of 1000, from the input's upload to the logits read back — `cargo run --release -p
  dash-models --features mag --example frame_bench -- gateway`, and `-- burn`, on the AMD Ryzen 9
  9900X (20 threads under WSL2), idle when taken (2026-11-26 UTC, a 1-minute load of 0.62 and no
  other process busy), the two in turn over three rounds, each the median of 100 frames after 10 of
  warm-up: the gateway's model 26.4, 26.8 and 26.6 ms (20.1 to 31.3 over every frame), the Burn
  module 40.7, 40.4 and 40.5 ms (33.4 to 48.9), at the machine's default of 20 threads.
  Over threads, `RAYON_NUM_THREADS` at 1, 2, 4 and 20 on the same machine with Rust 1.97.1, idle
  when taken (2026-11-26 UTC, a 1-minute load of 0.87 and no other process busy before; 1.95 just
  after, from the sweep's own runs at 20 threads, and still no other process busy), the two in turn
  at each count over three rounds, each the median of 100 frames after 10 of warm-up: at 1 thread
  the gateway's model 9.52, 9.29 and 9.29 ms (8.76 to 10.88 over every frame), the Burn module 6.65,
  6.46 and 6.58 ms (6.10 to 7.63); at 2 threads 8.60, 8.69 and 8.43 (7.78 to 10.12) against 5.78,
  6.22 and 5.61 (5.23 to 7.70); at 4 threads 9.58, 9.57 and 9.02 (8.12 to 11.53) against 7.96, 7.85
  and 7.28 (6.61 to 9.65); at 20 threads 26.6, 26.4 and 27.3 (20.9 to 33.9) against 40.9, 40.0 and
  40.6 (30.1 to 50.0), as at the default.
  So the Burn module is the faster at 1, 2 and 4 threads, the gateway's model taking 1.41 to 1.44,
  1.40 to 1.50 and 1.20 to 1.24 times its time round by round, and the gateway's model is the faster
  only at 20, at 0.65 to 0.67 times.
  A review of this stage on an Intel Xeon at 2.10 GHz with 2 threads (Rust 1.97, 2026-11-26 UTC), a
  shared machine that was not idle (a 1-minute load of 0.7 to 0.9), found the same order at 2
  threads and at 1 with a wider gap: the gateway's model 17.8 to 22.7 ms against 9.1 to 11.4 over
  five rounds at 2 threads, 25.8 and 26.7 against 14.9 and 18.4 over two at 1.
  What is not explained, at each end: both run fastest at 2 threads, and at 20 the Burn module takes
  6.15 to 6.19 times its time on one thread and the gateway's model 2.79 to 2.94 times; why more
  threads slow a frame of batch 1 down on Flex, and why the gateway's model loses less to them, has
  not been looked into (possibly the cost of splitting small layers across the pool).
  At 1 to 4 threads, where the gateway's model spends its 20 to 50% more has not been profiled; its
  side of `frame_bench` copies the input once more than the Burn module's, and that copy's time has
  not been taken apart from the frame's.
  On MLX, on an Apple M6 with MLX 0.32.4 and `MLX_ENABLE_TF32=0`, the Burn module on Flex beside it
  (2026-11-26 UTC): `MLX_SYS_PREBUILT=<prefix> cargo test --release -p dash-models --features
  mag,pytorch --test mag -- --include-ignored`, 5 green, not the Burn module's bits, as on CUDA with
  fusion: 258 @ 11.728305 on the recorded input, 2.15e-5 from the Burn module and within 2.38e-5 of
  tract, through `dash-image` 13.128331, 1.62e-5 from the Burn module and 2.77e-5 from tract (under
  `tests/torchvision.rs`' 1e-4, which holds off Flex), the seeded heads 2.98e-8 to 5.96e-8; `cargo
  test --release -p dash-mag`, 144 tests and the doctest (the 6 `activation` tests but the one held
  to Burn's own activations on Flex), `activation` at the same roundings as on Flex.
  What the stage leaves out: the design had dash-burn's `Runtime` run the gateway's model in this
  stage; it stays on the Burn module, the reference until the training step has moved, so dash-burn
  and the `dash` binary are unchanged, and the switch moves to the fifth stage, with the Burn
  module's removal.
  Two accept lines move with it and are still owed: the static aarch64-musl `dash` binary's size
  before and after, and one frame's time on a board.
- MobileNetV3-Small over dash-mag's tensor trains, and `dash-train`'s loop runs on it, the fourth
  stage of the one training stack, on Flex, with `cuda` and on MLX: initial weights and dropout's
  masks drawn on the host from a seed (`dash_mag::random`, xoshiro256++ seeded through SplitMix64,
  drawn in integer and f64 arithmetic and uploaded), in the distributions of the Burn module's
  initialisers; `forward_train`, batch norm on the batch's statistics with the new running
  statistics given back beside the logits, and dropout after the neck from a mask the caller draws
  (`dash_mag::dropout`, in Burn's arithmetic); the parameters listed and replaced by torch's names
  for `vjp` and dash-mag's AdamW; and the loop's step that model's under `vjp`, with dash-mag's loss
  and AdamW under the two one-cycle schedules, the Burn module's step kept as the reference it is
  held to (`dash-train`'s `tests/step.rs`) — on an AMD Ryzen 9 9900X (2026-11-30 UTC, at f6e573a):
  `cargo test --release -p dash-train --test step -- --nocapture`, 2 green, one step both ways from
  the same weights, batch, targets with some masked and dropout mask, over three cases of batch and
  size: the gradients of the heads and the neck, which the backward pass reaches before any batch
  norm, the Burn module's bits in every case, and the rest within 77.659 roundings of each tensor's
  largest gradient (`features.1.block.1.fc1.bias`, the second case) on this CPU, a figure that
  depends on the CPU (below), from the first batch norm on, whose backward here is the composition
  of its operations' and Burn's a closed form; the loss the Burn module's bits in two cases and
  2.194 roundings apart in the third, from the order of the log-softmax (`x - logsumexp(x)` against
  Burn's `(x - max) - log(sum(exp(x - max)))`), isolated by the second test, in which the gateway's
  operations in Burn's order give the Burn loss's bits; `cargo test --release -p dash-models
  --features mag,pytorch --test mag_train`, 6 green, a seed's initial weights and two masks after
  them fingerprinted 0xe35e0421cb41775d and 0xadaf98938c6ba8e3; `cargo test --release -p
  dash-train`, 19 green, a seed fixing every epoch's weights at 1 and at 4 threads among them, and a
  test that fails when the loop leaves the recipe's weight decay out of its optimiser, the one
  mutant left surviving before it: at a decay of 100 over four steps the backbone's squared norm
  comes out 0.902 of the run's without decay, and 1 with the decay left out.
  With `cuda` on the RTX 5070 Ti, `CUBECL_CUDA_TF32=0` (2026-11-30 UTC, at f6e573a), both models on
  the card: `step`, 2 green, the differences printed and held to no bound yet: the loss within 1.097
  roundings (the bits in the first case), the gradients within 286.113
  (`features.1.block.1.fc1.bias`, the second case), and the heads' and the neck's no longer the Burn
  module's bits, 1, 0 and 0 of 144 gradients bit for bit, cause not isolated; `mag_train`, 6 green,
  the fingerprints Flex's; `cargo test --release -p dash-mag --features cuda --test random`, 7
  green.
  On MLX, on an Apple M6 with MLX 0.32.4 and `MLX_ENABLE_TF32=0`, the Burn module on Flex beside it
  (2026-11-30 UTC, at f6e573a): `step`, 2 green, the loss the Burn module's bits in all three cases,
  the gradients within 236.365 roundings (`features.0.1.weight`, the first case), 0, 0 and 1 of 144
  bit for bit; `mag_train`, 6 green, the fingerprints Flex's; `cargo test --release -p dash-mag`,
  151 tests and the doctest; `cargo test --release -p dash-train`, 19 green.
  A training step's time, at a batch of 128 of 224 x 224 with five heads — `cargo run --release -p
  dash-train --example step_time -- burn`, and `-- gateway`, the step from the forward pass to a
  head's weight read back after the optimiser, each round the median of three steps after one of
  warm-up, the two in turn over three rounds — on the AMD Ryzen 9 9900X (20 threads under WSL2, Rust
  1.97.1), idle when taken (2026-11-30 UTC, at f6e573a, a 1-minute load of 0.52 before and no other
  process above 2% of a core during the runs, the load rising to 4.65 from the runs' own threads):
  on Flex the Burn module's step 2.715, 2.720 and 2.700 s (2.691 to 2.731 over every timed step),
  the gateway's model's 5.757, 5.726 and 5.826 s (5.569 to 5.861), 2.11 to 2.16 times the Burn
  module's round by round; the one inference pass after them 0.289 to 0.295 s against 0.817 to
  0.841, the process's peak resident memory 3.26 GB against 4.24 GB.
  With `cuda` on the RTX 5070 Ti, `CUBECL_CUDA_TF32=0`, idle when taken (the same day, a 1-minute
  load of 0.57, no other process on the card, its SM clock at 2895 MHz in each sample between runs):
  the Burn module's step 0.875, 0.871 and 0.873 s (0.866 to 0.905), the gateway's model's 0.686,
  0.691 and 0.685 s (0.682 to 0.706), 0.78 to 0.79 times the Burn module's; inference 0.049 to 0.056
  s against 0.060 to 0.062.
  Where the gateway's model spends its step on Flex, taken apart (2026-12-14 UTC, at 12e51b98, the
  same CPU, a 1-minute load under 1.5 at each start; `cargo run --release -p dash-models --example
  train_step_parts`): each of its 107 operations timed on its own at its shape in the step, at a
  batch of 128 and one head, the median of five, forward alone and with its gradient through `vjp`,
  one value read back after each. Their sum is 103.1% of the whole `vjp`'s 5.10 s, which the parts
  cover so. By kind, forward and backward: batch norm in training (34) 0.38 and 2.23 s, 49.6% of
  the sum; the pointwise convolutions (22) 0.05 and 0.57 s, 11.7%; the depthwise convolutions, 5x5
  (8) and 3x3 (3), 0.04 and 0.54 s, 11.0%; hard swish (18) 0.29 and 0.28 s, 10.9%; relu (5) 0.17
  and 0.20 s, 7.1%; the stem 4.6%, squeeze-and-excitation 4.5%, the rest under 1%. AdamW's update is
  8.7 ms.
  Batch norm and the activations run no faster on twenty threads than on one
  (`RAYON_NUM_THREADS=1`, the median of three): batch norm 2.49 s on one against 2.61, hard swish
  0.51 against 0.57, relu 0.34 against 0.37, where the convolutions take 1.3 to 2.4 times as long
  on one (depthwise 5x5 0.73 s against 0.31, the pointwise ones 0.94 against 0.62). So 3.55 s of
  the parts' 5.26 s does not gain from the threads. `relu` on `[128, 72, 56, 56]` reads and writes
  231 MB in 78 ms, about 3 GB a second; why these kernels do not gain, serial or held by something
  else, is not taken apart.
  The whole step on main, `train_step_bench` at a batch of 128 idle the same hour: 5.669 s, the
  median of steps 2 to 11 (5.589 to 5.817), as on 2026-11-30; the 6.4 to 6.6 s of 2026-12-08, taken
  under another job's load, is not a slower step on main, though what made it slower is not known.
  What the stage leaves out: the step is held to a bound on Flex only, and with `cuda` and on MLX
  its differences are printed and held to none; the step's time at a board's thread count is not
  taken (Open).
  The step's figures on Flex depend on the CPU, not on the thread count or on Rust 1.97.0 against
  1.97.1 (2026-12-02 UTC): on an Intel Xeon at 2.30 GHz with AVX-512 (a review, at 1 and 2 threads)
  the same six gradients are bits and the rest within 87.878 roundings, the same tensor and case; on
  an Intel Core i3-10105F with AVX2 (2 and 8 threads) the rest are within 57.522
  (`features.0.1.weight`, the first case) and the loss within 1.057, and in the first case three of
  the heads' and neck's six gradients are not bits but within 1.886 roundings.
  Which of the CPUs' differences moves the sums is not isolated.
  `tests/step.rs` now holds Flex to the widest of the three: no gradient after the first batch norm
  bits, the heads' and the neck's within 1.9 roundings, the rest within 87.9, the loss within 2.2.
- The Burn module and `dash-train` are gone, the fifth stage of the one training stack:
  MobileNetV3-Small over dash-mag's tensor is `dash-models`' model, with no feature and no
  dependency on Burn but through dash-mag, `dash-burn` runs it on dash-mag's device, one a build
  (Flex, `cuda` or `rocm`, MLX on macOS; a card by its index before the first tensor), and the
  training loop, its command line, cache and `predict` are the application's — on an AMD Ryzen 9
  9900X (2026-12-01 UTC, at be34163): `cargo test --release -p dash-models --features pytorch --
  --include-ignored`, 11 green: from seeded weights, three heads at a batch of two of 96 x 80, the
  logits' fingerprint 0x8a0b2fa2b14a09a2, which both models gave, bit for bit, on the last commit
  that had the Burn module (902b5a6); torchvision's checkpoint, read by burn-store's own PyTorch
  reader with no model built (the 210 tensors the Burn module wrote of it, byte for byte, at
  5a82073), gives 258 @ 11.728306 with every logit within 2.6226e-5 of tract, and 13.128333 within
  2.2411e-5 through `dash-image`; `cargo test --release -p dash-burn -- --include-ignored`, 4 green,
  the same 258 @ 11.728306 and 2.62e-5 through the registry; `cargo test --release -p dash-cli
  --features burn,image,import`, `dash --backend burn` the model's logits bit for bit; on data this
  repository does not hold, `tests/recorded.rs`'s five-head model within 5.15e-5 of its recorded
  logits and the same top-1 on all 1535 frame-outputs, as the Burn module gave the day before.
  The static aarch64-musl `dash` with `--features burn` (built in
  `messense/rust-musl-cross:aarch64-musl`, Rust 1.96.1) is 35,589,568 bytes against the Burn
  module's 31,694,824 (25,445,232 against 22,495,720 stripped, 13% more), and under qemu's user mode
  emulating a Cortex-A53 both give 258 @ 11.728302 on the recorded input and 13.128326 on `dog.jpg`,
  every logit the same bits, as on 2026-10-24.
  With `cuda` on the RTX 5070 Ti, `CUBECL_CUDA_TF32=0`, the card idle (2026-12-01 UTC, at 7b90823):
  `dash-burn`'s 4 green, 258 @ 11.728301 within 3.34e-5 of tract; `dash-models`' 11 green, 13.128327
  through `dash-image` within 2.53e-5, the seeded logits' fingerprint 0x55994bb3c82d8b27, printed
  and held to none; the five-head model within 3.72e-5 of its recorded logits, top-1 on all 1535 —
  each the figure the Burn module gave on 2026-10-25.
  On MLX 0.32.4 on an Apple M6, `MLX_ENABLE_TF32=0` (2026-12-01 UTC, at ca746ab), where a session's
  model lives on a thread of its own since MLX's arrays are not `Send`: `dash-burn`'s 4 green, 258 @
  11.728305 within 2.38e-5 of tract through the registry; `dash-models`' 11 green, 13.128331 through
  `dash-image` within 2.77e-5, the seeded logits' fingerprint 0x7707db20a1e33cf0, printed and held
  to none; dash-mag's 151 and the doctest; `dash-cli` with `burn,image,import`, `dash --backend
  burn` green.
  Not run at this stage: the five-head model on MLX (its recorded data is not on that machine), and
  one frame on a board (Open).
- The losses of heads that output continuous values, training modules written once in
  `dash_mag::loss::regression` over its tensor, with their options and bins as plain data in
  dash-contract's `regression`, hold to torch 2.13 — `cargo test --locked --release -p dash-mag
  --test regression`, 9 green on Flex on an AMD Ryzen 9 9900X and with `CUBECL_CUDA_TF32=0` and
  `--features cuda` on an RTX 5070 Ti, and the whole crate, 174 tests and 2 doctests, on each;
  `cargo test --locked -p dash-contract`, 5 green (2026-12-04 UTC): L1, MSE and Huber as
  `nn.L1Loss`, `nn.MSELoss` and `nn.HuberLoss(delta)` compute them on the frames with a target, and
  binned regression, the cross-entropy on the target's bin plus `lambda` times the elementwise loss
  of the softmax's expectation over the bins' values, as a reference written in torch computes it,
  each with the mean, the sum and none, on 14 cases recorded by `tools/record_regression_losses.py`
  (`tests/fixtures/regression_torch.json`, torch's values evaluated in float64 from float32 inputs,
  gradients by `torch.autograd.grad`): every element of every loss and gradient within its count of
  roundings of a magnitude the recording keeps beside it, `N + 8` for an elementwise loss reduced
  over `N` rows and 8 for its gradient, `N + 2K + 16` and `4K + 40` for a binned head of `K` bins
  (derived in the test), the worst measured 1.73 roundings for an elementwise loss and 1.74 for its
  gradient, 0.42 and 1.38 for a binned one; the gradient at an exact tie torch's 0; the
  expectation's gradient taken through the softmax, as L2CS-Net's and Hopenet's training code takes
  it, and told from a detached one in every case with a regression term; the bins' edges and values
  and each target's bin the recording's to the bit, a target on an inner edge, on the last and past
  either end among them; L2CS-Net on Gaze360 (90 bins of 4° from -180°, their lower edges, MSE,
  `lambda` 1) one of the cases; a head with no target in the batch giving no loss under every
  reduction, left out by `mean_over_heads` beside a class head with a gradient of 0 and no NaN; a
  masked frame's outputs, NaN or infinite, changing no bit of the loss or of any other gradient;
  bf16 inputs computed in f32; inputs, targets and options that do not fit refused.
  Of 22 mutants planted by hand on each elementwise loss, Huber's branches, the reductions, a masked
  frame's row, the expectation detached, `lambda`, the cross-entropy and its bin, the log-softmax,
  the targets, `mean_over_heads`' count, the bins' edges, values and end bins, all 22 failed at
  least one of these tests or the existing loss tests, run one crate at a time.
- Heads of continuous values beside class heads in the three files a model's training and answers go
  through, `model.json`, the training set and the predictions, in dash-core's `model_json` with its
  `manifest` and `predictions` modules — `cargo test --locked -p dash-core --features model-json`,
  21 unit tests and the 11 of `tests/heads.rs` green on Flex (2026-12-04 UTC): a head is a class
  head (its name, as before), a regression head (`dim`, `units`, names or none) or a binned one (its
  bins dash-contract's `Bins`, the binned loss's own); each file is read, written, read back to the
  same value and written again to the same text, every number to the bit (bins' edges in 17 digits,
  300 drawn descriptions, 24000 labels drawn from every finite f32 bit pattern, `-0.0` kept); the
  attribute model's description, a training set as `dash-train` wrote it (class names, nulls, keys
  of its own, labels of heads the model lacks) and predictions of class heads alone read as before,
  the predictions written byte for byte as `dash-train`'s writer test expected them; what a head
  cannot take is refused at load, a row of the training set or the predictions with its line number
  (a regression head given a class index or name, a list longer or shorter than `dim`, a value no
  f32 holds, a class head given a list, a class past the last, a missing label), a description
  naming its head (classes on a head of values, `dim` 0, names not one per value, a key the head
  does not have, bins dash-contract refuses, a condition on a head of values, channels other than 1
  or 3, replicate on three, means or stds not one per channel fed, an input of other channels).
  `dash --meta` prints a regression head's values with their names and units and a binned head's
  expectation over its bins (`cargo test -p dash-cli`, the five-head fixture through tract,
  `tests/meta.rs` 5 green), and builds and runs a model with a regression head from its description,
  its logits bit for bit, on Flex and with `burn-cuda` and `CUBECL_CUDA_TF32=0` on an RTX 5070 Ti
  (`tests/burn.rs`).
  A gray model is fed Pillow 12.3's `convert("L")`, byte for byte on the test pattern before and
  after its resize (`cargo test -p dash-image`, 7 green), once or replicated to three channels.
  Of 23 mutants planted by hand in the readers, writers and checks, the bins' expectation, the luma
  and `dash`'s printing, all 23 failed a test, once four that lived at first (a longer label, more
  names, fewer means, an answer not finite) were given the tests they lacked.
- A bound session, the path for a model run once a frame on a CPU budget the caller sets, on tract
  and on Flex: `dash_core::BoundSession` from `Runtime::bind`, loaded once at the input shapes the
  artifact declares with one f32 buffer per input and output, so that a frame writes, runs and reads
  and nothing is set up between frames; and `dash_core::Threads`, the most threads that compute at
  once and a hook each thread a session starts runs first, where the caller sets its priority or
  affinity, and whose panic fails the bind with its message rather than aborting the process from
  rayon's start handler. dash-tract holds what the graph declares of each input against the artifact
  (its type, its rank, every dimension it fixes, and every dimension it names, one value wherever
  the name comes, in one input or across them, and every one it gives as an expression of names,
  equal to its value where the names that stand alone give it one and else to itself wherever it
  comes; a mismatch refused naming both) and takes from the artifact only what the graph leaves
  open, binds a scalar input as a buffer of one, and refuses, as both backends do, a buffer of more
  than `isize::MAX` bytes, naming the input or output, with the dimensions beside a 0 held too, as a
  backend's strides multiply them.
  Each backend runs the model once on zeros at bind; where zeros are not a valid input (an index
  read from the input, which tract takes past its table's end and panics on), dash-tract binds all
  the same with `warmed()` false and returns a panic of tract's in any run as that run's error, and
  after a failed run, as after any other, has tract let go of the inputs it still holds (one a later
  operation reads), while dash-burn, whose dash-models networks compute the same operations on any
  input, keeps failing the bind there. dash-tract computes on the calling thread at one thread and,
  at `n`, hands tract's large products to a pool of `n` it starts at bind; dash-burn builds and runs
  the model on one thread of a pool of `n`, so that Flex's operations split over that pool and never
  over rayon's global one.
  Neither is free of allocations in a frame, as each backend makes every operation's output afresh;
  the session adds nothing to it, and the count is the same in every frame from the first.
  Counted by a global allocator in each crate's `tests/allocations.rs`, on an AMD Ryzen 9 9900X
  under WSL2 with Rust 1.97.1 (2026-12-04): tract, MobileNetV3-Small at 224 x 224
  (`mnv3_legacy.onnx`, `DASH_FIXTURES` set), 843 allocations and 13,206,472 bytes a frame in a
  release build (871 and 13,208,264 with debug assertions), 109 of them holding 13,108,624 bytes of
  tensor values; the tests' own ONNX block at 64 x 64, 57 and 405,436 (58 and 405,500); each the
  count of tract's own `SimpleState::run` on the same plan; a graph of five inputs, 6, the count of
  tract's run with the list its inputs go in made outside the count, as the session hands them over
  in none; at two threads the same from the first frame after the bind, none of it on the pool's
  threads, but for one block of rayon's queue (1,520 bytes) every 63 hand-offs to the pool, 6 frames
  of 200, once each thread of the pool runs the graph alone at bind (before, a pool thread grew
  tract's scratch space for a product in one of the first two frames in 5 of 163 release runs, up to
  59 allocations where one thread makes 57).
  Flex, MobileNetV3-Small at 224 x 224 with one head of 1000, 14,720 allocations and 53,230,720
  bytes a frame (release), 396 of them holding 52,789,024 bytes of values; at 64 x 64 with heads of
  3 and 2, 14,768 and 4,851,130 (debug and release); each the count of the model's own forward pass,
  the same on two threads as on one, and none on the caller's thread; and the model goes with the
  session, its thread having freed at least the bytes of its weights by the time dropping the
  session returns (6,222,973 bytes freed against weights of 6,140,372 at 64 x 64, 10,330,918 against
  10,219,872 at 224 x 224); the 14,300 or so small ones are shapes and strides dash-mag copies as
  its tensor passes through Burn's, and an operation's name formatted for a refusal not made (the
  READMEs say where, from 399 sampled stacks).
  The threads, at two, counted from the first frame after the bind: the caller's hook ran on exactly
  two threads, all before `bind` returned and none in a frame; the process's thread count rose by
  two at bind and not at all over 50 to 200 frames; no frame allocated on a thread neither the
  caller's nor the session's; and tract's frames reached its pool.
  `cargo test -p dash-core`, 21 green; `cargo test -p dash-tract`, 11 green and the MobileNetV3
  acceptance with `--ignored`; `cargo test -p dash-burn`, 10 green; `cargo test --release -p
  dash-tract --test allocations` and the same for `dash-burn`, green, and 200 and 60 times over. 43
  mutants planted by hand, each caught by these tests run one crate at a time: an allocation added
  to a run on either side of dash-burn's hand-over or in dash-tract's, a pool sized by the machine
  instead of the caller in each, the model's thread taken out of the pool, the thread count ignored
  in dash-tract, its pool started and not given to tract in a run, no run at bind, outputs not
  copied or not handed back, the hook not called, zero threads accepted, a hook's panic not caught
  or, in each backend, not made the bind's error, the graph's declared inputs not held (at all,
  their type, their fixed dimensions, those held only where the graph's is the larger, a name's
  value not held against the one it had or not kept, an expression of names not held to its value
  or, with none, to itself, or not kept), a buffer's size not checked (an input's in each backend,
  an output's in dash-tract, its bytes, the dimensions after a 0 or beside it), a size refused
  without naming its input or output, a scalar input refused, dash-tract's inputs handed over in a
  list made each frame, its pool's threads not run alone at bind, its run on zeros at bind made to
  fail the bind (on the calling thread or on the pool's) or its failure not recorded in `warmed()`,
  dash-burn's `warmed()` false, a panic of tract's not caught in a run or in a pool thread's run at
  bind, dash-tract's error returned before tract lets go of the inputs, and dash-burn's drop not
  waiting for the model's thread (caught in five runs of five, the drop returning before that thread
  had freed more than 1,960 bytes).
  On a Windows 11 x86-64 machine, the same one (`x86_64-pc-windows-msvc`, Rust 1.98.1 stable;
  2026-12-04 UTC), from a `git archive` of the branch before its reviews' fixes (the inputs held
  against the graph, the sizes checked, a panicking hook caught, the inputs set one by one, the
  pool's threads run alone at bind; then a name held wherever it comes, a bind whose run on zeros
  fails, the dimensions beside a 0 held, tract's panics caught), which touch nothing that differed
  there, each command in that copy's directory: `cargo test --locked -j 6 -p dash-core`, 19 green,
  and with `--features model-json` 23 and 11; `cargo test --locked -j 6 -p dash-tract --
  --include-ignored` with `DASH_FIXTURES` set to a copy of `mnv3_legacy.onnx` and its input, 5
  green, the MobileNetV3 acceptance among them, every allocation figure of Linux's debug build,
  bytes and all; `cargo test --locked -j 6 -p dash-burn`, 7 green, `imagenet` not run (no
  torchvision checkpoint on the machine), the count of Linux's and 485 bytes more a frame at 64 x
  64, because gemm sizes a vector of flags for each product by the cache sizes the system reports,
  which is why the test now holds the count to the README and the bytes only to the model's own
  pass; `cargo test --locked -j 6 -p dash-image`, 7 green, its two tests on preprocessing references
  not run (none on the machine).
  Not run there: the release build, so MobileNetV3-Small at 224 x 224 on Flex is counted on Linux
  alone.
  No CI leg: the runner is Linux, and this run is the record.
- One frame's latency through a bound session at a batch of one, from the frame's floats copied into
  the input to every value of every output read back, at 1, 2 and 4 threads — `cargo run --release
  -p dash-tract --example bound_bench -- <model>.onnx <shape> --threads N`, and `-p dash-burn
  --example bound_bench -- mobilenet_v3_small 224 --threads N`, on the AMD Ryzen 9 9900X (20 threads
  under WSL2, Rust 1.97.1, 2026-12-04 UTC), each 1000 frames after 50 of warm-up, p50 and p99 by
  nearest rank, and each run taken while the rest of the machine used at most 1.5 cores on average
  over it (from `/proc/stat`, less the run's own time; a run over that was taken again a minute
  later, twice in all). p50 / p99 / slowest in ms at 1, 2 and 4 threads, through tract:
  MobileNetV3-Small at 224, 4.58 / 5.90 / 6.29, 6.37 / 7.95 / 9.66, 11.19 / 13.77 / 14.43;
  BlazeFace's front model at 128, 2.27 / 2.77 / 3.19, 3.47 / 4.34 / 5.08, 5.96 / 7.39 / 8.12; its
  back model at 256, 15.90 / 18.14 / 18.64, 16.43 / 18.99 / 22.27, 24.26 / 27.87 / 29.77; Face Mesh
  at 192, 6.76 / 7.47 / 8.24, 8.18 / 9.45 / 10.27, 11.51 / 13.45 / 14.16 (the face models' ONNX
  exports from `tools/record_face.py`).
  On Flex through dash-burn, MobileNetV3-Small at 224: 7.96 / 9.69 / 11.97, 7.06 / 8.25 / 9.48, 7.64
  / 8.77 / 9.53.
  No frame of any run took more than twice its p50.
  So through tract every model is fastest on one thread: the pool that takes tract's larger products
  and element-wise operations costs more than it gains at these sizes, the process using 1.2 to 1.6
  cores at 2 threads and 1.6 to 2.1 at 4 while slower, and under WSL2 an application on a budget of
  one or two cores runs tract on one; on Flex two threads take 0.89 of one's time and four 0.96.
  Natively on Windows, on the same machine the bound sessions' tests ran on natively (Windows 11,
  rustc 1.98.1 `x86_64-pc-windows-msvc`, 2026-12-04 UTC), the same program and models give, at 1, 2
  and 4 threads: through tract, MobileNetV3-Small 3.20 / 3.83 / 5.03, 3.65 / 5.11 / 5.60, 3.12 /
  4.42 / 4.91; the front model 1.64 / 2.36 / 2.77, 1.70 / 2.51 / 3.18, 1.58 / 2.64 / 2.95; the back
  model 13.08 / 14.66 / 17.02, 12.82 / 14.94 / 16.67, 11.08 / 13.00 / 16.35; Face Mesh 4.25 / 4.91 /
  6.19, 4.20 / 5.34 / 5.82, 4.00 / 5.12 / 5.50; on Flex, MobileNetV3-Small 9.60 / 13.29 / 14.53,
  9.14 / 11.96 / 12.31, 8.08 / 9.41 / 10.22 — each run kept while the rest of the machine used at
  most 1.5 cores, from Windows' own counters each second (its total less the program's, as few as
  one sample on the shortest runs; one run taken again).
  Again no frame took twice its p50.
  Natively, tract takes 0.63 to 0.82 of its one-thread time under WSL2; two threads take 1.14 times
  one's time on MobileNetV3-Small, 1.04 on the front model, 0.98 on the back model and 0.99 on Face
  Mesh, and four 0.975, 0.96, 0.85 and 0.94 (from the p50s the program printed to the microsecond;
  0.975 is 3.120 / 3.201, and 3.12 / 3.20 as rounded here).
  So the slowdown at four threads under WSL2 is WSL2's, waking a thread there costing more than it
  saves, and not tract's; at two, the two smaller models are slower than on one natively too, by
  less.
  An application on Windows chooses its threads by the table taken there.
  Flex on MobileNetV3-Small takes 1.21 times its WSL2 time natively at one thread (not looked into;
  its frame's 14,700 or so allocations go to Windows' heap there), and four threads 0.84 of one's.
- A perspective warp of one 8-bit channel by a homography, for gaze estimation's data normalisation,
  in `dash-image`: `warp_perspective` from a `GrayView` (any row stride) into a buffer the caller
  gives, by a `Homography` made from the matrix `cv2.warpPerspective` takes (inverted as
  `cv::invert` inverts a 3x3), from its inverse map or as an axis-aligned crop, and `gray_to_nchw`
  normalising the result for a model fed it once or three times, into a buffer too.
  It is OpenCV 4's `cv2.warpPerspective` with `INTER_LINEAR` and `BORDER_CONSTANT` byte for byte —
  `cargo test -p dash-image`, 9 unit tests, `tests/warp.rs`' 9 and `tests/warp_alloc.rs`' 1 green on
  an AMD Ryzen 9 9900X, an Intel i3-10105F and under qemu's user mode emulating a Cortex-A53
  (2026-12-04 UTC): every byte of 28 cases `tools/record_warp.py` recorded under OpenCV 4.14.0
  (identity; translations whole, sub-pixel and out of the source; scales down and up; an
  axis-aligned crop; rotations with a black and a white border; two gaze normalisations; strong
  perspective; a horizon crossing the output; outputs 5 rows high and 17 columns wide; positions
  exactly halfway between two 32nds of a pixel; positions halfway in real arithmetic from entries no
  float64 holds, where another order of OpenCV's sums or other blocks of columns round 1 to 56
  pixels otherwise; the same for the homogeneous coordinate on outputs three blocks of columns wide,
  with perspective along x alone and along both, where `W` computed from the pixel's column rather
  than from its block's first, or `W0`'s own sum in another order, rounds 5 to 19 pixels otherwise;
  a homogeneous coordinate too small to divide by and one of 0; sources one pixel wide and 3 x 2);
  at most 4 levels from OpenCV 5.1.0 on all but the homogeneous coordinate of 0, which OpenCV 4
  reads at the first pixel and OpenCV 5 makes the border (OpenCV 5 reads at the position in float32,
  not rounded to 1/32 of a pixel; by the argument in `tests/warp.rs` the two can be at most 8 levels
  apart).
  The identity and translations by whole pixels are the crop, given either way; scales down by whole
  factors read every k-th pixel of it, and one factor along x and another along y every kx-th column
  of every ky-th row, a scale by 2 its pixels and their means rounded half up; the axis-aligned path
  is the general path's bytes, and each of `M1`, `M3`, `M6` and `M7` alone takes a map off it; the
  warp and the normalisation allocate nothing, counted by a global allocator.
  Of 26 mutants planted by hand in the warp and the normalisation, 25 failed a test; the one that
  lived divides the inverse's cofactors by the determinant rather than multiplying them by its
  reciprocal, as `cv::invert` does, which moves an entry by a unit in the last place of a float64
  that no recorded case rounds to another 32nd of a pixel.
  Three that a review found living (the crop's two scales swapped, `M6` dropped from
  `is_axis_aligned`, `W` computed from the pixel's column) and three more (`W0`'s sum in another
  order, `M1` or `M3` dropped from `is_axis_aligned`) fail a test now; `M1` and `M3` only the test
  of `is_axis_aligned`, as no recorded case has either alone.

- ResNet-18, 34 and 50 over dash-mag's tensor (`dash_models::ResNet`, `resnet18`, `resnet34` and
  `resnet50` in a `ModelSpec`, any number of heads) are torchvision's: its four published ImageNet
  checkpoints (ResNet-18, ResNet-34, and ResNet-50's first and second weights), read directly with
  `fc` as `heads.0`, give torch 2.13's class, 258, on the Samoyed at 224 and at 448, on an odd
  197x251 crop and in a batch of two, and every logit within 3e-5 of torch's on Flex, on two CPUs:
  at most 2.38e-5 on an AMD Ryzen 9 9900X and 2.10e-5 on an Intel i3-10105F, both for ResNet-50's
  first weights, whose logits are not the same bits on the two; tract on torch's own export of each,
  at 224 and for ResNet-18 and 50 at 448 too, gives the model's logits within 1.24e-5 and 1.05e-5 on
  the two — `cargo test --release -p dash-models --features pytorch --test resnet --
  --include-ignored`, with the checkpoints and `tools/record_resnet.py`'s record where the test's
  docs say.
  Through `dash-core`'s registry too: ResNet-18 and 50 loaded by `dash-burn` as artifacts answer as
  tract does on torch's export, within 1.24e-5, at 224 and 448 — `cargo test --release -p dash-burn
  --test imagenet -- --ignored`.
  A drawn ResNet writes torchvision's tensors by name and number, reads them back, and trains as
  MobileNetV3-Small does, the gradient reaching every parameter; its max pooling gives torch's
  values, NaN included, and sends the gradient to the first of tied maxima in row-major order, as
  torch does but on a window at the edge whose every input is -inf, which a ReLU's output never is;
  a block's `downsample` gives its running statistics after its main path's, and they are put back
  in its place — `cargo test -p dash-models --lib --test resnet`; 24 mutants planted in its code
  caught but one, ReLU on a block's input before its downsample, which changes nothing: every
  block's input is a ReLU's output.
  With `cuda` on an RTX 5070 Ti, `CUBECL_CUDA_TF32=0` (2026-12-04 UTC), the same holds there: class
  258 throughout, every logit within 2.29e-5 of torch's (ResNet-50's first weights on the 197x251
  crop), the model within 1.10e-5 of tract on torch's export, the two `dash-burn` artifacts within
  1.10e-5 of tract, and the max pooling's tests and the drawn ResNet's, its training among them,
  green — `cargo test --release -p dash-models --features pytorch,dash-mag/cuda --
  --include-ignored`, 21 green (MobileNetV3-Small's among them), and `cargo test --release -p
  dash-burn --features cuda -- --include-ignored`, 5 green.
- One frame of ResNet-18 and ResNet-50 at a batch of one with one head of 1000, from the input's
  upload to the logits read back, on Flex at 20 threads and at 1 and through tract on torch's export
  (one thread) — `cargo run --release -p dash-models --example frame_bench -- resnet18 224`
  (`resnet50`, `448`, `RAYON_NUM_THREADS=1`, or `-- --tract <export> <size>`) on the AMD Ryzen 9
  9900X (20 threads under WSL2, Rust 1.97.1, 2026-12-04 UTC), each the median of 100 frames after 10
  of warm-up, and each taken while the rest of the machine used at most 1.5 cores on average over
  the run (from `/proc/stat`, less the run's own time; a run over that was taken again a minute
  later).
  ResNet-18 at 224 x 224: Flex 97.2 ms at 20 threads (91.9 to 111.3 over every frame), 53.6 at 1
  (50.6 to 59.3), tract 22.9 (22.2 to 26.3); at 448 x 448: 180.8 (173.0 to 199.1), 215.2 (207.2 to
  240.6), 88.9 (86.2 to 103.4).
  ResNet-50 at 224 x 224: 202.5 (197.1 to 214.8), 106.1 (101.5 to 114.8), 45.1 (43.8 to 51.2); at
  448 x 448: 370.4 (362.6 to 390.2), 416.3 (408.4 to 434.1), 205.8 (201.2 to 215.2).
  So on one thread Flex takes 2.0 to 2.4 times tract's time; and at 20 threads Flex takes 1.81 and
  1.91 times its one-thread time at 224 x 224, 0.84 and 0.89 times at 448 x 448: more threads slow a
  small frame of batch 1 down, as they do MobileNetV3-Small's, the question its line leaves open.
- MediaPipe's face detector, BlazeFace, in its front (128 x 128) and back (256 x 256) models
  (`dash_models::BlazeFace`), and its face landmark model, Face Mesh, 468 points
  (`dash_models::FaceMesh`), over dash-mag's tensor and for inference alone, give the raw tensors of
  Zak Murez's PyTorch port of MediaPipe's TFLite models (https://github.com/zmurez/MediaPipePyTorch
  at 65f2549, Apache-2.0), on the port's own weights read directly from its `.pth` files: on three
  public-domain NASA portraits from Wikimedia Commons letterboxed by the port's pipeline, each
  alone, the three in a batch in [0, 1] and in [-1, 1], and a crop that is not square, and on the
  five faces the port's back detector and its crop cut from them, each alone and the five in a batch
  in both ranges.
  Every value of the detectors' regressions and scores and of the mesh's points and face logit is
  within twice torch's own f32 rounding of the port's, that rounding measured against the port run
  in f64 over every value of every case (bounds of 2.49e-4 and 8.93e-4 for the front detector's
  regressions and scores, 7.06e-4 and 4.17e-3 for the back's, whose scores reach -5262, and 2.56e-4
  and 9.22e-5 for the mesh's points and logit); on Flex on an AMD Ryzen 9 9900X at most 0.52 of the
  bound from torch (the back detector's regressions on the batch in [-1, 1]), and the same test
  binary on an Intel Core i3-10105F, an AVX2 CPU, 10 green with every largest difference from torch
  the Ryzen's to the digits printed (2026-12-04); and tract, version 0.23.9, on torch's own export
  of each at a batch of one within 0.71 of the bound from the model and 0.65 of it from torch, both
  on the mesh's points (the test holds the first to the bound and prints the second) — `cargo test
  --release -p dash-models --features pytorch --test face -- --include-ignored`, 10 green, with the
  weights and `tools/record_face.py`'s record where the test's docs say (2026-12-04 UTC).
  The model's own distance from the f64 answer reached 1.32 times torch's (the back detector's
  scores), so the bound's premise, that each f32 path rounds as torch's does, holds only roughly;
  the factor of two covers it.
  The outputs' layout, TFLite's anchors channels last, is held bit for bit on drawn weights, each
  BlazeBlock against its definition written out on the host, TFLite's `SAME` padding and PReLU bit
  for bit — `cargo test -p dash-models --lib blaze` and `--test face`, 4 and 8 green; 19 mutants
  planted in the models' code were all caught, one (the mesh's branches drawn in the other order)
  only once a fingerprint of the drawn weights was added.
  The record is reproducible: `tools/record_face.py` run twice wrote the same bytes, ONNX files
  included.
- One frame of BlazeFace's front (128 x 128) and back (256 x 256) models and of Face Mesh (192
  x 192) at a batch of one, from the input's upload to the outputs read back, on Flex at 1, 2, 4 and
  20 threads and through tract on the port's export (one thread) — `cargo run --release -p
  dash-models --example frame_bench -- blazeface 128` (`blazefaceback 256`, `blazeface_landmark
  192`, `RAYON_NUM_THREADS=1`, `2` or `4`, or `-- --tract <record>/blazeface.onnx 128`) on the AMD
  Ryzen 9 9900X (20 threads under WSL2, Rust 1.97.1, 2026-12-04 UTC), each the median of 100 frames
  after 10 of warm-up, the fastest and slowest in brackets, and each taken while the rest of the
  machine used at most 1.5 cores on average over the run (from `/proc/stat`, less the run's own
  time; a run over that was taken again a minute later, six in all).
  The front detector: Flex 5.55 ms at 1 thread (5.33 to 6.45), 5.39 at 2 (5.19 to 6.39), 7.38 at 4
  (6.76 to 9.10), 31.6 at 20 (27.7 to 34.4), tract 2.32 (2.25 to 3.09).
  The back detector: 27.9 (26.4 to 32.1), 19.0 (17.9 to 21.6), 22.6 (20.9 to 28.2), 78.6 (74.9 to
  83.3), tract 14.3 (14.1 to 17.1).
  Face Mesh: 5.49 (5.23 to 6.57), 5.13 (4.88 to 5.95), 7.33 (6.67 to 9.11), 34.9 (30.5 to 38.7),
  tract 6.81 (6.71 to 7.76).
  So tract takes 0.42 and 0.51 of Flex's one-thread time on the two detectors, and 1.24 of it on
  Face Mesh; Flex gains at 2 threads, the back detector most (0.68 of its one-thread time), and
  loses against 2 past that: at 4 the back detector is still faster than on one (0.81 of its
  one-thread time) and the other two are slower, and at 20 the three take 5.7, 2.8 and 6.3 times
  their one-thread time, as MobileNetV3-Small and ResNet do on a small frame.
  Each ratio is of the medians before rounding: Face Mesh's 34.863 ms at 20 threads against 5.493 at
  1 is 6.347, where the rounded 34.9 and 5.49 would give 6.36.
- Training on CUDA is about three times faster with Burn's autotune, and with its choices kept in a
  file it still repeats bit for bit — `CUBECL_CUDA_TF32=0 cargo run --release -p dash-models
  --example train_step_bench --features dash-mag/cuda[,dash-mag/autotune]` on an RTX 5070 Ti with
  nothing else on the card (2026-12-07 UTC): MobileNetV3-Small over dash-mag's tensor with one head
  of 1000, batch 128 at 224 x 224, its forward in training mode, cross-entropy, `vjp` and AdamW over
  every parameter, 12 steps.
  Without autotune a step takes 0.684 s and 0.675 s (the median of steps 2 to 11, as the example
  takes it the sixth fastest of the ten, two runs), and the two runs end on the same parameters.
  With it, 0.224 to 0.232 s, after a first step of 49 to 68 s spent tuning; with CubeCL's
  persistence off, as the workspace's entries leave it, every process tunes again, and four runs
  ended on four different sets of parameters, since the kernels chosen depend on timing. dash-ops'
  `autotune` feature now brings `burn/persistence`, so the choices go to the environment's file (see
  dash-mag's README, "Autotune on CUDA"): a run that tunes writes it, and three runs that each
  started from one kept copy of it took their first step in 9.5 to 9.8 s, stepped in 0.226 s, ended
  on the same parameters as the run that wrote it, and left the file as it was (with a build that
  turned persistence on before the feature did, three more runs from another file did the same).
  Two runs that each tuned afresh ended on different parameters: the file, not the build, fixes
  which kernels run.
  Earlier, on dash-train's stack (removed 2026-11-30), the same model took 0.88 s a step without
  autotune and 0.19 s with it, and Nsight Systems put 44% of the GPU time in direct convolution
  kernels and 44% in reductions, the slowest of each launched with one or two thread blocks; TF32
  made no difference to its speed without autotune.
- Why more threads slow a small frame on Flex, under WSL2 above all: each operation that splits its
  work wakes the rayon pool's threads and waits for them, and under WSL2 that costs more than
  natively on the same machine, 5 to 206 times as much back to back and 6 to 20 times after serial
  work, as a frame's operations come (108 and 15 times with every thread) — `cargo run --release -p
  dash-burn --example pool_region` (2026-12-07 UTC), one parallel region of a pool, with nothing to
  compute, back to back and after 50 us of serial work: on the AMD Ryzen 9 9900X under WSL2 (20
  threads), 3.27 and 49.3 us at 1 thread, 22.4 and 69.0 at 2, 260 and 316 at 4, 1531 and 1574 at 20;
  natively on Windows on the same machine (the program built for `x86_64-pc-windows-msvc`, 24
  threads), 0.66 and 7.85, 0.72 and 11.5, 1.26 and 16.1, and 14.2 and 102 at 24; natively on Linux
  on an AMD Ryzen AI 9 HX 370 (24 threads, the binary built under WSL2 with Rust 1.97.1), 1.84 and
  3.42, 2.04 and 4.28, 2.61 and 4.94, and 17.5 and 48.1 at 24.
  Under WSL2 the figures are the same at load averages of 0.14 and 5.5: the cost is the waking, not
  the machine's other work.
  The frames follow it.
  On the HX 370 natively (`frame_bench`, built there with Rust 1.100.1, the median of 100 frames
  after 10 of warm-up, at 1, 2, 4, 12 and 24 threads): the front detector 3.86, 3.47, 3.55, 3.97 and
  5.12 ms; the back detector 22.2, 16.1, 14.6, 19.1 and 22.1; Face Mesh 4.21, 3.31, 3.14, 3.86 and
  5.06; ResNet-18 at 224 x 224 57.2, 40.1, 34.0, 37.3 and 41.0, at 448 x 448 231.4, 150.6, 114.9,
  107.1 and 111.3; MobileNetV3-Small at 224 x 224 9.58, 7.64, 7.47, 7.73 and 8.66.
  Every model there is fastest at 2 to 4 threads (ResNet-18 at 448 at 12), and at 24 none takes more
  than 1.33 times its one-thread time, where under WSL2 the front detector takes 5.7 times at 20;
  under WSL2 again on 2026-12-07 it took 5.56, 5.50, 7.32 and 31.5 ms at 1, 2, 4 and 20 threads, as
  on 12-04.
  So a small frame's loop on Flex runs on one or two threads under WSL2 and on two to four natively;
  a large one gains from more (ResNet-18 at 448 x 448 is fastest at 12 here, and under WSL2 faster
  on 20 than on one, the ResNet line above): `dash_core::Threads` sets a bound session's
  (dash-burn's README), and `RAYON_NUM_THREADS` rayon's global pool, which the plain session and
  `frame_bench` use.
  Not measured: each operation's own time at 1 and 20 threads, which wants a sampling profiler that
  neither machine has; the region's cost is measured instead, with no model in it.
- What mag's queue of a job's items can never do is proved in Lean of a model of it, in whatever
  order the words come (2027-01-01, `verif/`): lose an item or have it twice; have one out to no
  copy, or to a copy that was not told and did not say so; forget a pull; or, once it has answered
  the pulls held, hold one back beside free items with neither limit reached. The Rust is held to
  the model by test, not by proof: 20,000 jobs drawn at random, 5,000 by each of `MAG_QUEUE_SEED` 1
  to 4, 409,734 events, the whole state the same after each. Of twelve rules cut out of the Rust one
  at a time, the model's kept answers caught all, and the tests there were before ten — `lake build
  --wfail` and `lake exe axioms` in `verif/`; `cargo test -p mag-mar --lib queue::`, with its
  ignored test against the model, by `verif/README.md`.

## Not sealed
- The decoder family (M-2.1; `dash_models::decoder`): the Llama and Qwen2 decoder-only transformer,
  loaded from transformers' checkpoint by its names, a cache and a decoding step at a fixed
  capacity that `dash_mag::step::Stepper` replays, and LoRA on each projection as PEFT names it.
  Held to transformers 5.15 and PEFT 0.20 on Flex, CUDA (RTX 5070 Ti), ROCm (Radeon 890M, not the
  R9700, which ran other work that day) and MLX (on a second Mac, an Apple M5, not the Apple M6 of
  the earlier records), with bounds set from the figures of Flex and the RTX 5070 Ti and stated in
  its test before ROCm and MLX ran: two small drawn models' logits in f32 within 1.0e-7 of 0.55
  and in bf16 within one step; Qwen2.5-0.5B-Instruct's last logits within 1.09e-4 of 23.8 in f32,
  and in bf16 at an rms from transformers' f32 of 0.153, 0.118, 0.099 and 0.084 against
  transformers' own bf16 at 0.096 (the bound twice that); greedy through the cache transformers'
  tokens; an adapter's logits within 4.0e-7 of PEFT's, its loss PEFT's, and each factor's
  gradient within 1e-5 of that factor's largest, measured at most 2.9e-6 (Flex: 6.3e-9 of 2.2e-3;
  CUDA 5.8e-9 of 2.2e-3; ROCm 6.1e-9 of 2.2e-3; MLX 5.6e-8 of another factor's 2.2e-2, 2.6e-6 of
  it). The fixed-capacity step's logits are the cache's step's within 7.5e-8 of 0.44, run and
  replayed, and a position past its capacity is held to the last place, on all four sides.
  `cargo test -p dash-models --test decoder -- --include-ignored`, with the checkpoint and its
  record (`tools/record_decoder.py checkpoint`) at `DASH_DECODER_SNAPSHOT` and
  `DASH_DECODER_FIXTURES`. Sealed with M-2.
- The decoder family's hybrid, transformers' `qwen3_5` read for its text part: linear attention (a
  causal convolution, then the gated delta rule) in the layers `layer_types` says and, in the
  others, attention with norms on its queries and keys, a gate on its output and a quarter of a
  head's features rotated. Held to transformers 5.15.1 (torch 2.13, CPU) on Flex and CUDA (RTX 5070
  Ti), the small models on ROCm (a Radeon 890M; a Radeon AI PRO R9700, 2026-12-28) and MLX (an
  Apple M5) too.
  A small drawn model's logits in f32 are within 1.4e-6 of 1.01; in bf16 their rms from
  transformers' f32 is 4.2e-3 to 4.4e-3 on the four, against 4.5e-3 for transformers' own bf16 (the
  bound 1.5 times that). Qwen3.5-0.8B's logits at 32 greedy tokens after a prompt longer than a
  chunk of the rule, of 30.7: in f32 within 3.5e-5 on Flex and 7.0e-5 on CUDA of transformers', by
  one forward and by steps from the prompt's state, the two within 3.4e-5 and 5.7e-5 of each other;
  in bf16 at an rms from transformers' f32 of at most 3.3e-2 on both, against 3.3e-2 for
  transformers' own bf16; greedy tokens transformers' in both dtypes. Where bf16 is rounded is told
  by modules and not by logits: the norm and the gated norm after the rule give every bit
  transformers' modules gave from the same inputs on Flex, and with either order turned round 26 to
  37% of the values differ; `beta` is held to stay in f32, which transformers rounds. Qwen3.5's 2B,
  4B, 9B and 27B are read by the same code, and so are Qwen3.6-27B and Qwen3.8-27B: published as
  `qwen3_5` too, with Qwen3.5-27B's text configuration and tensor names. Their weights were not run:
  a model of each configuration with its widths narrowed, whose text tensors have the published
  file's names, was drawn and gave transformers' f32 logits within 2.8e-5 (24 layers) to 1.1e-3 (64)
  of about 1 on Flex and CUDA, where transformers' f32 is 2.2e-5 to 9.2e-4 from its own f64 (a
  check, not a kept test). A whole sequence goes through the rule in f32 whatever the model's dtype
  (`dash_contract::gated_delta::chunk` says what bf16 costs). Its gradients, and an adapter's on it,
  were not held to a reference. `cargo test -p dash-models --test decoder -- --include-ignored`,
  with the snapshot at `DASH_HYBRID_SNAPSHOT`.
- The decoder family's sequences that come and go (`Decoder::prefill_each`, `extend`, `step`,
  `step_state`, `cache`; `Cache::select`, `join`; `dash_mag::step::Stepper::put`): prompts of
  unequal length in one pass, several tokens a sequence from where each stands, and between two
  steps a sequence added, taken out, put back or copied, both of linear attention's states with it,
  the others not computed again. A sequence among others is held to the sequence run by itself, on
  Flex and CUDA (RTX 5070 Ti), the small models on ROCm (a Radeon 890M) and MLX (an Apple M5, which
  records nothing) too: in f32 the same greedy tokens on the three small models, by the growing
  cache and by the fixed-capacity step run and replayed (one recording, whoever comes and goes), and
  on Qwen3.5-0.8B 48 tokens from each of four prompts of 7 to 110, the logits within 5.2e-5 on Flex
  and 1.0e-4 on CUDA, of 32. In bf16 the small models gave the same bits. Qwen3.5-0.8B's prompts run
  in one pass changed the bits, and with them the tokens of two sequences of four on Flex, after 13
  and 34, and of one on CUDA, after 2, each where the two likeliest were at most one step of bf16
  (0.125) apart; with each prompt run by itself and the states put together, CUDA gave every
  sequence its own bits for the 48 tokens. On Flex the steps move the bits too: two of the four
  parted, after 27 and 34. On CUDA the decoding kernel divides the keys by the number of rows, so
  that the bits hold only up to a length: on that card and model a sequence beside 3, 7, 15 and 31
  others parted from its own first at 281, 142, 73 and 37 keys, where its rule first makes the
  blocks of keys longer than 4 (281, 141, 73 and 37); past 32768 keys its logits were up to 0.23
  apart, of 35, beside one other (one run each, not kept tests). A prompt of 32768 tokens ran whole
  in bf16 on the 16 GB card, to the bits of eight pieces; in f32, where CUDA has no kernel for
  attention and the reference would hold 34 GB of scores, it panicked in CubeCL whole and ran in
  pieces of 1024. A recorded step keeps its number of rows, and computes an empty one at every step
  like the others. `cargo test -p dash-models --test decoder -- --include-ignored` and `cargo test
  -p dash-mag --test replay`.
- Sampling with options of each row's own (`sample_each` in dash-ops, dash-mag and dash-mlx):
  temperature, top-k, top-p, masked ids, seed and offset a row, each row the bits `sample` gives it
  alone, whatever its place and its neighbours. Held to `sample` a row at a time and to the
  reference's tokens on Flex, CUDA (RTX 5070 Ti) and ROCm (a Radeon 890M), 12 kinds of options in
  f32, bf16 and f16, in three orders; dash-mlx's was run on an Apple M5 by the decoder's test
  alone, and not held to `sample` there. `sample` gives the bits it gave before the kernel took a
  row's options from a buffer: 207 cases on Flex, on CUDA and on ROCm, one hash of every output
  each, from the two builds. Its speed was not measured. With a request's seed and the token's
  position for the offset, requests on small drawn models draw their own tokens in any row, among
  others and taken up again by a prompt run (f32). On Qwen3.5-0.8B on CUDA (top-p 0.95, temperatures
  0.6 to 1; one run, not a kept test), 16 requests of 96 tokens did in f32; in bf16, where rounding
  moves the logits (the entry above), 5 of 16 parted from their own among the others, the first
  after 15 tokens, and 7 taken up again after 32. `cargo test -p dash-ops --test sample` and `cargo
  test -p dash-models --test decoder`.
- The decoder family loaded from disk a tensor at a time, its projections in 4 bits
  (`dash_models::Checkpoint`, `Decoder::from_checkpoint`): a folder of safetensors, in shards or one
  file, and GPTQ's symmetric groups of 128 kept packed as they run, dense projections beside packed
  ones. Held to transformers over the unpacked weights on Flex, CUDA (RTX 5070 Ti), ROCm (a Radeon
  890M) and MLX (an Apple M5): a small Qwen2-shaped and a small Qwen3.5-shaped model, the latter's
  logits within 5.8e-7 of 1.06 in f32 and 1.5e-2 in bf16, the greedy tokens transformers'. GPTQ
  files store a symmetric group's zero as 8 or as 7 (its v1); the caller names which, and every
  stored zero is held to it. Loading the 1.5B took 1,325 MiB of host memory at the most, where the
  whole file in memory took 3,821. FP8, AWQ and GGUF are not read. `cargo test -p dash-models --test
  checkpoint`.
- What a decoder needs of the device's memory, summed before anything is allocated
  (`dash_models::memory`): the weights, the states, and the most held while loading, reading prompts
  and stepping. On CUDA the bytes in use at the peak were 0.91 to 1.00 of the sum for Qwen2.5-0.5B
  and 1.5B, dense and packed, and 0.80 to 1.00 for Qwen3.5-0.8B in bf16 and f32, prompts of 512 to
  32768 tokens, 1 to 8 sequences; on Flex every byte is counted by the test's allocator. A packed
  model's step holds the partial sums of its products, which the sum has since a review measured it
  3% past; conversations of unequal lengths that take their turns in one call hold up to the
  longest's length each, which the caller states. Whether attention runs a kernel or its definition,
  which holds every score in f32, is asked of the device in use, for reading and for a step apart
  (`dash_mag::kernels`), so that a sum is of the device it is made on: a Radeon 890M (RDNA 3.5,
  ROCm) has a kernel for the step alone. Before the sum asked, prompts read there in bf16 held up to
  1.79 times it; now the small models of the tests are within it there, padded as on CUDA, but for
  what CubeCL keeps of each new shape a kernel is launched with, about 600 bytes a step that grows,
  whatever the layers, the width or the sequences, and 8 MiB at the most. No published model was run
  there. Flex runs the definition in every dtype, where one test holds the sum in bf16 and f16 too
  and fails if the device is not asked. Outside the sum: the allocator's pools (2 to 29% past the
  peak on those models), and buffers let go that CubeCL now and then still counts beside those
  allocated after them, as it does around Burn's own operations with no kernel of ours: in about one
  read in a thousand on CUDA, for which the tests drop the two highest of 48 sampled peaks, and in 5
  to 9 runs of 48 on a Radeon AI PRO R9700 under Linux without WSL2, where they drop twelve. Read
  after every operation, a prompt's bytes were those summed on both. What the kernels hold beside
  their outputs is held on a card alone, by a run a person makes, and not by the forge, which runs
  Flex: the gated delta rule's states and prepared inputs, the keys and values that `extend`
  gathers, a packed product's partial sums, its weight unpacked for a prompt, and rows padded to 512
  bytes. Each was cut out of the sum there and failed a test, named in the head of
  `tests/memory.rs`. Three terms are held by no test: the keys and values that `extend` lays end to
  end, without which the sum is the same, as the room it has next for RDNA4's copy of the values is
  no less, but for one position's keys at most; the f32 norm's extra tensor (`Norm::run` for
  `Norm::Wide`), over 1350 runs of seven configurations never at the peak; and the copy CubeCL makes
  of a part of each row that does not begin at a multiple of 512 bytes, without which every test
  passes on CUDA. On the R9700 (gfx1201, ROCm 7.2.1, Ubuntu 24.04 without WSL2, 2026-12-29 UTC) the
  small models are within the sum, padded as on CUDA. The first run there found it short for a
  packed model's prompts, 1.40 times it in use: past 8 rows RDNA4's matrix kernel reads the weight
  packed and holds f32 sums of each run of the inputs, which the sum took for a weight unpacked. It
  asks the device now (`dash_ops::quant::runs_held`), 0.998 in use, and the test fails there without
  it. No published model was run there. Not measured on MLX, whose rows are laid out otherwise. For
  Qwen3.8-27B (`Qwen/Qwen3.8-27B` on Hugging Face at `37561816`, its published configuration) in 4
  bits, computed for CUDA and not run: 17.7 GB of weights, and at the peak 24.7 GB for eight
  conversations of 8192 tokens read and 1024 written, their prompts read one at a time in pieces of
  1024. `cargo test -p dash-models --test memory`.
- What the kernels hold beside their outputs, said by the operations: `quant::runs_held`,
  `gated_delta::chunk::chunks`, and in `attention` the block of the values' copy and `most_splits`,
  each used by the kernel itself, and reached by the sum above through `dash_mag::kernels`. The
  rules run on every build; the bytes of a call are held to them on CUDA (RTX 5070 Ti) and, with the
  values' copy and the matrix kernel's sums, which RDNA4 alone makes, on a Radeon AI PRO R9700. On
  MLX the figures but the chunk's are written out again, held to nothing. `cargo test -p dash-ops
  --features cuda --test held`, or `rocm`.
- M-2's rollout-and-learn example on one device (M-2.2; `examples/rollout-learn`, its README):
  Qwen2.5-0.5B-Instruct with a LoRA adapter of rank 16 on attention, sampled on GSM8K's training
  problems and trained by a policy gradient with group-normalised rewards, the algorithm the
  example's: PPO's clipped surrogate, whose clip is inert on one device, where `old` is the
  learner's own log-probabilities a moment before (every ratio 1, a `clipped` share of 0 in all
  40 steps); in M-2's pool `old` is the rollout device's, under its version. On the RTX 5070 Ti in
  bf16, 40 learner steps of 4 problems by 8 samples moved the reward on GSM8K's first 64 test
  problems by 8, from the same seeds, from 0.277 to 0.377, a paired difference of 0.100 with a
  standard error of 0.022 (the samples finished within 384 tokens from 348 to 414 of 512: part of
  the gain is answers finished in time); one run, one seed. A token's two log-probabilities, the
  rollout's and the learner's, differ by 0.0077 on average on one device, and a Flex test holds
  them within the f32 bound on a drawn decoder. Standalone rollouts: 499 and 529 sampled tokens a
  second, in two runs of the same tokens (`bench --prompts 16 --group 8 --max-new 384`), the
  decoding step replayed, which on that card takes 12 to 14 ms a step from 1 to 16 samples and 20
  at 64, against 25 to 26 and 37 run as written. On the Radeon 890M it runs and
  learns at 208 to 216 tokens a second, with or without replay. Before M-2's runs, 2026-12-29 UTC:
  the RTX 5070 Ti 531 tokens a second, a Radeon AI PRO R9700 551 to 553 in three runs, and an Apple
  M5 without a fan 454 and 456 over 16 problems and 411 over 128, 12.5 minutes. The M5 made 199 to
  226 in a dark wake, as ssh leaves a sleeping Mac: wake it fully first (`caffeinate -u`). Sealed
  with M-2.
- M-2's runs (M-2.4, 2026-12-29 UTC, the program of `e9a5e745`): the loop over an RTX 5070 Ti
  (CUDA; the coordinator, and the learner with a copy beside it), a Radeon AI PRO R9700 (ROCm) and
  an Apple M5 (MLX), at the sizes of the example above, K = 4, `stale` 2, rate 2e-5. Two runs of
  100 learner steps, 400 groups each: run A left alone (776 s, 938,693 tokens), and run B, in which
  the ROCm machine's member had SIGKILL at step 35 and came back after its `leave` line (957,065
  tokens). `rollout-learn report` over the ledger and the results: items 1, 2 and 3 hold in both
  and item 5 in B, where the one group in the killed member's hands was run again elsewhere and
  counted once. No result was too old, each device at 62 to 68% of the device rule's bound. The
  gaps between the rollout's log-probability and the learner's, by the rollout's device, mean and
  99th percentile in A: the learner's own card 0.0084 and 0.115, the R9700 0.0090 and 0.124, the M5
  0.0096 and 0.130; the clip acted on 0.2% of tokens in each. Item 4 asked 90%, which is not
  reached: 81.4% of the devices' rates alone in A and 81.0% in B, against 89.5% predicted. It asks
  81% since (Decisions, 2027-01-01), and holds in both, in B by 0.02 points. The devices were hardly
  slower while they worked (0.8% of the whole in A); 15.1% went to devices with nothing to run and
  2.6% to the copy that waits for the learner's step. The mechanism has two parts. While a
  learner's step lasts, its wait for its card counted, no more than K groups may be out or waiting,
  so the copies stand idle once four are: 77% of the idle time in A. And that wait is long, 2.5 s
  on average for 1.9 s of work, mostly because the copy beside the learner goes first when both
  want the card: of A's 100 steps 34 began as that copy ended a group, and in 31 it had taken the
  card again before the learner asked, which cost the learner 136 s (30 of 35 and 133 s in B).
  `examples/rollout-learn/pacing.py`, a model of the pacing on a virtual clock with nothing fitted,
  makes 80.9% of A and 82.5% of B from their own seconds, and with the learner first 85.3% and
  86.4%, with K = 8 87.0% and 88.3%: neither reaches 90%, and neither has been run. The rest of the
  idle time in A, by device: the copy beside the learner 51 s, nearly all while a learner's step
  lasted, read as its wait for its device (the ledger has no line for that, nor for a pull's round
  trip); the R9700 9 s with a version on its way and 11 s with neither, the M5 2 s and 6 s. The
  prediction took the step for 2.1 s, its work without its wait. A ROCm member told to leave
  (2026-12-30, a Radeon 890M, natively on Linux, ROCm 7.2, a CUDA machine coordinating): signalled
  0 to 2.25 s after its copy began, with 30 s to give back, it ended the rollout it was in and
  exited 0, 10 times of 10 (the first before it had begun one). Such a stop leaves nothing on the
  device. With 2 s to give back, signalled 3 to 7.5 s into a rollout, its own deadline ended it
  within that step: a segmentation fault, status 139, 10 of 10, 3.2 to 3.3 s after the signal. In
  all ten stacks the HIP library's exit handler was shutting its runtime down while the step's
  thread waited for the device. A member, and the coordinator, whose deadline is the same function,
  ends without the libraries' exit handlers now: status 0 at 1.84 to 1.86 s, 10 of 10. An Apple M5
  (macOS, MLX) with the same ending, 2 s to give back: 0, 10 of 10, nine at the deadline and one
  whose rollout ended first. `cargo test -p mag-mar --lib the_deadline_runs`, which fails with the
  old ending. The R9700 (ROCm 7.2.1, 2026-12-31) with the same ending, 2 s to give back: 0, 14 of
  14, twelve at the deadline and two whose rollout ended first. Run C, the loop with no copy beside
  the learner (2027-01-01, 02:53 to 03:10 UTC, the program of `0b9385cd`, the same 400 groups and
  100 steps, 1013 s, 937,124 tokens): items 1, 2 and 3 hold, no result was too old, and all three
  members ended with status 0. The last group was run twice, as the idle M5 took it over from the
  R9700 at the end of the items and ended after the job's last step: it is counted once. The other
  two devices made 925 tokens a second, 96.0% of their rates alone; 94 to 97% was predicted, from
  run A by the model (94.2%) and from B. The M5, rated again that day, before the run, over 128
  problems, made 430.8 alone and not 410.9: with that it is 94.0%. Slower while they worked took 2.2
  points of the 4.0, idling 1.8. A learner's step took 2.1 s, its wait for the card counted, against
  4.4 in A. `report` counts the learner's device among the three, so that its own line for item 4
  says 61.9%, and with the copy the loop makes more in all, 1210 tokens a second in A: this run
  shows the mechanism and is no better way to run. (The first prediction was 85 to 93%, by a model
  that put the learner first and fitted the time between items.) A try before it is not counted: the
  R9700's member had the checkpoint still to fetch and began 113 s late, and the pool was ended
  before the learner's last result was in. The learner first on its device comes after M-2. Sealed
  with M-2.
- M-2's loop in `mag` (M-2.3): a job of rollout copies and one learner that holds state, joined by a
  `take` edge of K, a staleness bound `stale`, a `version_of` edge and the job's `seed` (graph
  version 4, ledger version 5, wire version 4, closed with M-2). Each item's seed is the
  job's and its index's; the coordinator holds the rollouts' results for the learner, gives it K
  whose versions are at most `stale` behind, writes a result over the bound as `Stale` and runs its
  item again under the same seed; the learner's versions go to the members from the coordinator
  alone, each written every time a member has been given it whole (`WeightsGiven`), kept at the
  learner's level. The pool takes a copy off when its item, its version's fetch and the learner's
  step together exceed `stale` version periods, recording why (`Removal::Late`).
  Copies are given items only while those out and the results held are fewer than K, and fewer than
  `stale` times K while the learner waits, so that a result waits for `stale` less one batches at
  most, and at a staleness of 2 for the first after it came. An item is out until its result is at
  the coordinator, which a copy's pulls say by naming it, so none of several copies has more than
  its share of `stale` less one times K out, 2 at least: a copy with a slow way up would hold them
  all. The rule aims and `Stale` holds: in `mag-mar`'s pool test, on CPU over loopback, no result
  was taken over its staleness; in 60 runs under load none came stale of a copy a quarter of a
  period inside the bound; one period past the bound the slow copy was taken off; and a member
  leaving lost only its item in flight, run again elsewhere and counted once. On GPUs and across
  machines it is M-2's runs, above. Sealed with M-2.
- After a member is cut off, a job's results may come from it and from the member its parts were
  placed on again, the first counted: the coordinator counts each part's result for an item once
  and refuses a later one (`take_result`), and ignores a failure said by a member a part no longer
  runs on (`makes`), but nothing stops the parts a cut-off member still runs. That stop is M-6.2's,
  with its test (the designer's reading on the issue on M-6, point 6).
- M-6.1's chain is measured once before `Value::Device` and once after (the recipe's README, "The
  chain"): ResNet-18 in ten parts, 2000 images. Whole on an RTX 5070 Ti, 66.8 items a second with
  host values and 116.8 with device values, against 122.8 for the model alone; divided onto it and
  a Radeon 890M by a cap of 40 MiB an offer, 42.5 and 43.8, the integrated card's three parts the
  chain's rate. Every logit the same bits as the whole model alone. One run of each, on one pair
  of cards, the server's an integrated GPU and not the R9700 (busy with other work that day): a
  figure of the loop's, not a bound. Whole, the chain is 5% below the model alone, and what that
  comes from is not established: the ten parts' steps take 8.3 ms an item against the model's
  median step of 7.53 ms, and the time between them is 3.5% of a run; ten launches for one, the
  runner's work around each, and Burn's fusion stopping at each part's edge are each possible,
  and none is measured (mag.md's accept item asks for the gap's mechanism, so it is owed).
- J2's gap per device pair: first run on the RTX 5070 Ti with the Radeon 890M, whose logits
  are bit for bit the whole model's (and the 890M's whole model gives the 5070 Ti's bits on 20
  items, so the pair does not exercise the cross-backend bound). The pairs with the Mac were owed
  before M-6 was put to Bayan: "bit for bit on this pair" is not J2 done. The CUDA card with the
  Mac ran the same chain on 2026-12-17 (`examples/machine-list`'s README): every logit within
  2.1e-5 of the whole model alone on the CUDA card, against the bound of 2e-4 between two
  backends; and it trained in M-6.4 (the job with state divided, below). No run of the ROCm card
  with the Mac is recorded.
- A job with state divided across members (M-6.4; ledger version 4, wire version 3 and graph file
  version 3, closed with M-6) — ResNet-18 trained in ten pairs of a forward part and its back part,
  each pair on one member, batches of 16 images of 3 x 32 x 32, AdamW, 100 items, over the Mac
  (eight pairs) and the CUDA card (two), built from M-6.4's branch. The bound said before the run,
  the divided run against the card whole within twice the Mac whole against the card whole at step
  100, holds, and because the second gap is large: the weights' gaps 1.36 and 1.50, the optimiser's
  4.72 and 2.62, AdamW making a last-bit difference in a small gradient a step of the full learning
  rate. What shows the division right: at step 1 the divided run is as far from the card whole as
  the Mac whole is (0.1229 against 0.1225 for the weights, 1.86e-5 against 1.82e-5 for the
  optimiser); the card against itself is 0; and `mag-mar`'s `train` test trains a job with state
  divided across two members to the weights of the whole, bit for bit, on one backend. The division
  sent 32,768 bytes each way an item. One run on a quiet machine of each.
  An item took 93.3 ms against 29.0 predicted, 64.3 ms over, of which 60.6 are in three parts; the
  other 3.7 are not attributed, the parts' medians being taken apart and not adding to the item's.
  The Mac's steps, 29.9 ms over (46.5 against 16.6): its member's thread asleep while it waits for
  the card, measured on the Mac alone with a sleep between items (3.2 times after 36 ms, 1.38 after
  a spin as long, the device idle in both; the issue on a divided training job's steps on the Mac).
  Measured again on an Apple M5 (2026-12-29): 2.6 times after a sleep, 2.5 with the runner's thread
  user-interactive, 1.4 after a spin, so the thread's class is not raised. A sleep of 36 ms lasted
  41 there; the 3.2 took out 36, so it may be about 5 ms an item too high.
  The crossings, 20.8 ms over (23.8 between the members against 3.0 priced): about 10 ms each way
  against `CROSSING_SECONDS`'s 1 ms, a stated estimate (a link's latency is measured after M-6). The
  card's steps, 9.9 ms over (19.3 against 9.4 at train-100, where at train-10 they met their costs,
  8.1): no cause named. The designer ruled that the pool takes nothing new from it now (2026-12-19,
  narrowed on 2026-12-21): the costs are of steps run back to back, and `Predicted`'s doc says so; a
  job with state is weighed against its need when placed, from those costs, and is not taken off for
  it once it runs; its need then only guards it against other jobs (a candidate that would take its
  modelled rate below its need is removed, unless it is below already and left no slower, and a
  share's trial beside it that finds its measured rate below its need sends the newcomer back), and
  nothing moves it to meet its need, so a need on it is a floor the pool aimed at, not one it holds
  (the designer's sentence, made to say what `mag-mortar` does). A band on a divided serial job's
  rate, measured per device, comes back to the designer if the miss is still over 1.5 times once the
  member's thread is kept awake and a link's latency is measured; the member keeping its thread
  awake is tested next.
  J3 and J5 ran with the R9700 as the ROCm device (M-6.2's ran with the CPU), and D between the CUDA
  machine's CPU and the Mac: the fetch ahead asked at the Mac's join, fetched 10.53 s later, the
  move chosen (0.72 against 0.34), 4000 results with none counted twice. Of the three stalls of
  M-6.3's share, two have a cause: the long steps are cubecl's queue wait on a loaded CPU, measured,
  and the gaps at a share's start the driver's pinned allocations, observed (the issue on the
  stalls). The 11.7 s pause did not come back in ten runs and has no cause, and the 282 ms step of
  both jobs at once was not read. The queue wait is reported upstream, on 2026-12-20, on
  https://github.com/tracel-ai/cubecl/issues/2066.
- Reading `dash_mag::memory()` on CUDA (an RTX 5070 Ti) costs 0.7 µs with nothing queued, 0.3 ms
  right after queued products (against their 59 ms: it waits for CubeCL's server thread to take
  the queued launches, not for the device), and waits for kernels being compiled too (335 ms in
  a first round). ROCm is not measured. So no timed run reads it: a part's memory is measured in
  a run of its own (`machine-list-infer memory`).
- A part's step seconds, once a step may leave its work queued on the device for the next part,
  are measured from settled steps: a runner's first item is settled in none (it makes the
  kernels), the next eight are, then one in 32; a settled step began with nothing of the runner's
  queued and waited for what it kept (`mag-mar`'s README). The pool measures a part by them and
  prices a device's parts of a job at what their steps take past the runner's settled window (the
  first item and the next eight), each at a share in proportion to its settled seconds (the
  designer's two corrections on the issue on M-6). A trial of a job with device values is judged
  on the same: it ends once each part moved has eight steps past its window, eight items more than
  before, so that its rate and the rate before the move are measured alike; a job not yet past
  its window is priced at its stated costs. Whole on an RTX 5070 Ti: 115.3 items a second at one
  in 32, against 117.9 with none settled and 85.8 with all (one in 16 cost 3.2%); the trace's
  prediction 6.0% and 5.6% above what was measured, the rest the time between steps, against 22%
  to 27% below unscaled (the recipe's README). Wire version 3 opened with `settled`; ledger
  version 4 took it, a step without it settled. One pair of cards, two runs each.
- The chain's parts' memory, predicted from shapes, is low on MLX: the blocks' peaks 2.0 to 2.8
  times the prediction and the stem's 2.76, as `dash-mlx`'s convolution copies its weight and
  activations to channels-last at every call (about one copy of the weights in the last two blocks,
  the activations' copies in the rest); CUDA's floor passes it in the last four blocks by 18% to
  32% (the recipe's README, "Each part's memory"). Whether the prediction counts those copies, at
  the cost of a chain's sum of about 111 MiB instead of 66.7 for the weights' alone, is open.
- J6's fetch rate was a stand-in, 125 MB/s, far above two links measured (2026-12-06, `mag-mar`'s
  `examples/fetch_time.rs`, each member dialling the coordinator at the address the three machines'
  run used, CPUs shared): about 16 MB/s on one (one blob of 1 GB at 14.4 and 15.8 MB/s; 300 items of
  0.6 MB at 18.0 MB/s with 8 asks at once, and 6.8 MB/s one at a time, as the fetch was built
  before), and 2.8 MB/s on a relayed one.
  The constant stayed (the designer's answer to Q6 on the issue on M-1's remaining items) until
  M-1's acceptance: now a member states the rate it fetched at when it joins again
  (`mag_by::Member::fetch_bytes_per_second`), and a move is priced at the rate of the member that
  fetches, and an edge at the slowest rate of the members that take its tensors, the constant only
  where none was stated (`Moved::fetch_rates`).
  Before its first join a program times one probe of 8 MB from the coordinator, served on a
  thread of its own and kept nowhere, and its join states that rate (`mag_mar::member::PROBE_BYTES`;
  at the 48 ms an ask costs on the links measured, 8.3% under a 15 MB/s link, 0.58 s more to a join,
  about 2.9 s through the relay): so a move onto a member just started is priced at a measured rate.
  Once its own rounds have kept the probe's bytes their rate stands instead, and a joined member
  says it again whenever it moves past a factor of 2 either way (`Control::FetchRate`), written as a
  report that weighs no move; a re-dial states the rate last said.
  The rate is of the link to the coordinator, not to the member a weight comes from: one figure for
  every link, in the band of 100% it already had. A program started again probes again, and its
  join, at a rate the pool does not hold and nothing else new, is written as its report, its
  devices held already: a rate weighs no move (the designer's answer on the M-1 closing PR).
  Only on loopback so far: the probe's figures on the measured links are worked from them, not run.
  Fetching before the move, so that its rate leaves the price, is planned with M-6 (the issue on
  the fetch rate).
  A measured rate for each pair of members is later work.
- J14's bound (2026-12-10, the designer's answer on M-1's acceptance, row 12, the owner leaving
  its design to the designer): of two waiting jobs that want the same devices, the job of priority p
  that has waited w goes before the job of priority q that has waited v exactly when `p × (60 + w) >
  q × (60 + v)`.
  Of the jobs waiting for the same devices, the first in that order at the run of the loop that
  takes the end of the job holding them (its done, its end or its failure) is placed in that run.
  Its wait is at most that job's remaining run; the next in the order then waits on the job placed.
  The order is taken at that run, so a job that arrives before it may come first: no job waiting is
  promised its place in advance.
  Where the holder was handed its items, the pool has an estimate of that run, its items left over
  its rate, not a bound in seconds: a holder that slows runs longer.
  Where it was not, the pool has none.
  Unbounded, before loop 13: a job waiting on devices held by a job with no end the pool knows, with
  no other device it may go on (a pin, a stamp, the guard, memory), waited until that job ended or
  failed, which may be never. Loop 11's squeeze placed it where the holder had copies to spare, and
  loop 13's stop places it otherwise once its aged priority is twice the holder's: a job of priority
  p behind one of priority q is placed within `60 × max(0, 2q / p − 1)` s, plus what is left of the
  holder's floor, plus a run of the coordinator's timer, plus the step in flight (Sealed, loops 11
  to 13). It still has no bound where the holder's devices cannot place it at all, and where its
  placements pass the bound, the run greedy and nothing squeezed or stopped; and a waiting job with
  several parts in copies whose choices of one device a part pass the bound has each device alone
  for a squeeze, so it is squeezed for only where one device freed is all it still lacks (Sealed,
  loop 12).
  A waiting job that clears the bar but is not starved has no bound either: a candidate places it
  beside what runs, the score prefers to leave it waiting, and the stop, by its rule, does not serve
  it. On the patch that counted the tests for loop 13 that held in 6 of the 7 tests then thought to
  be moved only by a stop, and in 12 of the 27 where a waiting job clears the bar against a holder
  with no end: `give_up.rs`'
  `the_device_whose_jobs_lose_least_is_given_up_their_jobs_placed_again_where_they_fit` is one. A
  job that could run and is kept waiting by the score is a different question from one that cannot
  (the designer, on the issue on preemption).
  Aging alone takes no device from a running job: `mag-mortar`'s `tests/journeys.rs`, `j14_*`, hold
  a holder with an end (the threshold either side, a waiter starting in the run on the holder's end
  a million seconds in, and on its failure); `tests/squeezes.rs`' twins and `tests/stops.rs` hold
  one with no end.
  That a job of twice the priority with nowhere else to go stops a running service on arrival, the
  service with no floor unless a stop placed it, is the owner's decision of 2026-12-16 (Decisions):
  of the three choices the designer put to him, to keep it, a floor for every holder or another
  factor, he chose the first, 「1 立即吧」. The bar's factor of 2 (`STOP_BAR`) and the floor's
  factor of 20 (`STOP_FLOOR_TIMES`) were not ruled on apart: they stay the designer's proposal,
  which he left in place.
  The fetch of a stopped job placed again on members it never ran on is not priced, as for any
  waiting job placed (2026-12-15, loop 13).
  What runs the loop between changes (2026-12-12, the designer's answers on the issues on copies
  that do not share and on the timer): a step or a result does not; a report, a join, a
  submission, a leave or an end does. With no job waiting, nothing else does. With a job waiting
  and a member held, the coordinator's timer does, `TICK_SECONDS` after the last run at most
  (Sealed). So a tie with waiting, which the loop breaks only by the waiting job's aging, is
  weighed again within that interval; that bounds when the loop next runs, not how long a job
  waits, which its aging decides.
- What the timer costs (2026-12-12): a line in the ledger every 10 s while a job waits, 360 an
  hour. With 16 devices of one member each, measured: a job waiting its turn, every device full,
  writes a tick line of 2,913 bytes, about 1 MB an hour and 25 MB a day of a job waiting all day;
  a job no device can hold, 207 bytes a tick since loop 10 (2,911 before), its 16 reasons written
  once, with its submission (1,494 bytes). Each is written and synced as a report is, on the
  ledger's writer's thread, and holds only what rests on it. At its worst: a
  job that no device of the pool can ever hold waits for good, and is ticked, written and synced
  every 10 s until someone ends it, and nothing tells such a job from one that waits its turn. A
  tick weighs no move of a running job onto another device, so a job that would gain by moving
  waits for a change that weighs moves; a spread onto a device freed and not yet weighed it weighs,
  as any run does. The interval, 10 s, is proposed, not measured against a pool's cost.
- While a sync of the ledger is slow, the lines handed to its writer and the words held for it
  have no bound (2026-12-14, the review of the coordinator's writer): the coordinator goes on
  taking changes, each line and word kept in memory until the sync ends. Right while syncs are
  short; on slow shared storage the Slurm recipe says to keep the coordinator's state directory on
  its node's local disk.
- A tick may come late by up to one interval where the wall clock is set back while a sync takes
  longer than `TICK_SECONDS`: the count goes on the monotonic clock from when its loop looks, and
  back from then by the entry's age on the wall clock (the model review of the timer's PR).
- What a trial's deadline costs (2026-12-11, the designer's answer on the issue on a trial ended
  by another change): a member whose first step on a part moved comes later than twice the trial's
  seconds is judged on no step there, and sent back wherever going back pays its own stop, however
  fast it runs after.
  That is the move's price being wrong by four times, the reason the deadline is twice the seconds:
  by then the member has taken at least four times the stop the move was priced at to begin.
- With 499 or more devices freed in one run, a running job's one way a device still passes the
  bound on candidates, and the devices stay in the set to be weighed: no spread is made onto them
  until a run lists fewer (review of the copies' PR, 2026-12-10).
- A job with no end the pool knows shares a running job's device where leaving it out would score
  higher, since nothing could bring the device back to it (2026-12-11, loop 8; since loop 11 a
  spread can, onto a device no job holds and no waiting job may use, and the listing was not
  revisited; the designer's answer
  on the replicable job's wait): its copies leave no device out, and under the sum, of two jobs of
  one priority, copies on every device beat waiting whenever the other job has any cost.
  A running job of a higher priority weighs its loss more: at 3 in the case below, sharing scores
  2.889 against 3.0 waiting, and the new job waits until its aging makes up the difference.
  The kept ledger's second record is the case: `sweep`, priority 1, goes on `house` beside `label`,
  priority 2, which falls from 10 to 6.67 items a second, at 2.222, where `rented` alone would score
  2.833 and slow no one; that candidate is not listed.
  The kept ledger's third record shows the other half: `lab` joins while `sweep` and `label` share
  `house`, and its one candidate is to stay, since neither job has an end the pool knows and J6
  moves neither, so the device that would relieve both sits idle (J6's limit, from before).
  The score weighs `label`'s loss at its priority (2 × 3.33 / 10 = 0.667 lost, 0.889 gained);
  under the old rate such sharing all but never won (1.923 against 2.0), now it is the usual choice
  for such a job.
  M-1's wait, where `infer` waited ten seconds beside `atomic` with the workstation free, goes: for
  a job handed its items the workstation alone is chosen (loop 6), and for one with no end copies on
  both are placed at once at 1.151.
- Running jobs are not rebalanced by priority (loop 12, the designer's answer on the issue on
  squeezes): a job placed by a squeeze keeps the one device it was given, whatever its priority,
  until a device is freed that it may spread onto; a holder of lower priority keeps the rest.
- A job with no end the pool knows leaves no device out (loop 6's ways for copies are listed only
  for a job with an end): when it arrived nothing could bring a device back to it, and since loop
  11 a spread can, onto a device no job holds and no waiting job may use. Listing such ways for it
  is a choice not yet revisited (the reviewer's note on the squeeze's PR).
- A squeeze's and a spread's charge is `weigh`'s as it is (loop 11; the designer's planning on the
  issue on squeezes), with two departures from what a move of copies loses: a step in flight was
  charged once a member, where each copy's device loses one (charged on each since 2026-12-15,
  the issue on the step in flight charged once a member, under Sealed above); and a result made and
  not yet
  sent, and each copy's unit made again where it is started, are lost and not charged.
  Making a unit again, its weights already in the store (2026-12-15, `mag-mar`'s
  `examples/unit_time.rs`, the median of 20, on the CPU and on an idle RTX 5070 Ti): the list-of-
  machines recipe's units, `split`, `sum` and `relu` under 1 µs, `linear` of 64 by 64 0.009 ms on
  the CPU and 0.015 ms on CUDA; one `linear` of 4096 by 4096, 64 MiB of weights, 102 ms on the CPU
  and 125 ms on CUDA, the weights' files read and copied in both. Against the charge of a squeeze
  on the scale of a step, a unit of tens of MiB made again is the larger loss.
- A job whose placements on the devices its groups may go on still pass the bound keeps a greedy
  best alone (2026-12-12, loop 10): where the greedy placement misses the best, the job's rate
  alone is underestimated and its scores overestimated by that ratio, with no bound on it.
- A job with copies of any part is still placed again whole by a leave of a device only a copy is
  on: a leave of any device a job is on, a copy's included, sets every part of the job waiting
  (`remove_device`; 2026-12-12, the designer's answer on the issue on copies that do not share).
  Since loop 9 a part whose copies could not share the items has none (Sealed), so only a part that
  shares does.
- A part's memory peak is not measured: `dash_mag::device_memory` is a total, not a peak, so the
  predicted-against-measured record of a move's trial and the door's status give seconds a step
  alone.
  M-1's acceptance names the peak; Bayanasar accepted on 2026-12-06 that M-1 goes without it.
- A trial's measured side takes a part's steps on its new device however few, and a part moved that
  told none at the trial's seconds so far a step at least; staying's side takes a cost as measured
  only from 8 steps.
  Not in the designer's answer for the trial's side (put in the PR).
- A step says its member and not its device, so the pool puts it on the first device of its member
  where its part is placed: a move that gives one member two new devices of a part never measures
  the second, its trial ends only by its seconds, and the silent device is then taken at the time
  elapsed, which leans toward going back.
  Until steps say their device.
- The quantized linear's backward, its speed and memory — not measured.
  On Burn each backward dequantizes `W` to f32, `in · out · 4` bytes for the call (357 MB, 340 MiB,
  at 5120 x 17408), with no kernel of its own; on MLX it is MLX's quantized matmul over the packed
  weight, in f32 below 4 rows in bf16 and f16.
- A device-thread panic under `cuda,fusion,autotune`, not looked into — in dash-ops'
  `tests/quant.rs` on an RTX 5070 Ti (2026-11-20 UTC), at f16, "Expected type builtin.fp16 to
  implement dyn SizedType" is printed from CubeCL's device thread in the forward's test and the
  backward's, and every test passes; it reads as an autotune candidate that does not compile for f16
  and is dropped.
  If it is not that, an f16 result under `fusion` and `autotune` could come from a path the tests do
  not see.
- The speed of `dash-mag`'s entry points against calling `dash-ops` directly has not been measured.
  LoRA's whole layer against PEFT was timed with dash-lora's layer (2026-10-27,
  `crates/dash-ops/README.md`), whose example went with it; dash-mag's layer, which runs the same
  `dash_ops::lowrank` kernels behind the gateway, has not been timed.
- five-head at the deployed widths on a board — missing.
  On CUDA it has run only on data this repository does not hold: a five-head model imported from
  PyTorch gives the logits PyTorch recorded on 307 frames within 3.72e-5 (5.15e-5 on Flex), and
  PyTorch's top-1 on all 1535 frame-outputs, from the recorded pixels and from the original images
  through `dash-image` — `tests/recorded.rs` with `DASH_BURN_DEVICE=cuda` (2026-10-25).
  From here this is measured on Burn, not IREE.
- `--image` on a board — missing; a decoder or resize difference on aarch64 would surface here
  first.
- Edge TPU with more than one output — never run (no int8 `.tflite` exists).
- The training operations' speed — measured on one RTX 5070 Ti under WSL2 with nothing else on the
  card (2026-10-27; sampling, the chunked gated delta rule at heads of 128 and attention's forward
  at heads of 64, 2026-10-28), bf16, each operation and PyTorch 2.13, fla 0.5.2, FlashInfer 0.7.2 or
  PEFT 0.20 run in turn on the same card over two or three rounds, by device time unless a figure
  says wall clock; `crates/dash-ops/README.md` has the table and `examples/` the benchmarks (figures
  taken earlier, while other work shared the card, ran PyTorch's side up to a fifth slower and are
  replaced).
  Faster: conv1d, 0.56 ms forward + backward against 2.64, from initial states or over four packed
  sequences of 1536 steps the same; the recurrent gated delta step, 21.7 us a layer against fla's
  30.5 (wall clock); attention training within a causal window of 1024, 3.07 ms (2.69 with atomics)
  against flex_attention's 4.35; attention decoding against caches of lengths from 100 to 6144, 36
  us a layer against 3663 through a padding mask, and within a window of 1024, 15 us against 26 on
  the last 1025 keys (by wall clock 59 and 37 against 3716 and 34: the host's dispatch, not the
  device, sets those two); chosen-token log-probabilities at 3072 tokens and 248320 classes, 78.9 ms
  of wall clock and 216 MiB (70.4 ms with `fusion` and `autotune`) against 86.7 ms and 8730 MiB;
  cross-entropy with the output layer, its weight trained, at 8192 tokens, 293 ms of wall clock
  against 1112 to 1137 on f32 logits, which spill past the card's memory.
  Level: attention training with atomics, causal 7.62 ms against FlashAttention's 7.30, no mask 14.9
  against 14.7, four packed sequences of 1536 2.33 against 2.34 as a padded batch; attention's
  forward with heads of 64, causal 0.528 ms against FlashAttention's 0.557 (cuDNN's 0.510), no mask
  0.902 against 0.887, four packed sequences 0.145 against 0.150, within a window of 1024 0.163
  against flex_attention's 0.169; attention decoding against a full cache, 131 us a layer against
  130; the chunked gated delta rule with heads of 128 on the tensor cores, 2.57 ms of its kernels
  against fla's 2.54, and over four packed sequences 2.44 against 2.37; cross-entropy at 3072
  tokens, 102 ms and 641 MiB (94 ms with `autotune`) against 94 ms and 11672 MiB on f32 logits.
  Slower: attention training with the default deterministic backward, causal 9.17 ms, no mask 17.6,
  packed 2.59, 1.26, 1.20 and 1.11 times FlashAttention's, and its forward alone 1.27 times with
  heads of 256; the chunked gated delta rule's forward alone, 1.17 times fla's (1.13 packed), and
  with heads of 256, still on f32 kernels, 19.7 ms against 6.61; cross-entropy against PyTorch's
  bf16 logits, 64 ms at 3072 tokens, since chunking the vocabulary computes the logits' matmul once
  more and Burn's matmul trails cuBLAS's.
  Burn's own bf16 matmul reaches 62-84 TFLOPS with autotune against cuBLAS's 93-99.
  Sampling a token from 248320 logits at batches of 8 and 32, against FlashInfer 0.7.2's fused
  samplers as serving engines on CUDA call them (2026-10-28; greedy has no FlashInfer kernel):
  faster with top-k 50, 0.085 to 0.23 times FlashInfer's time, and with top-k 50 and top-p 0.95 at a
  temperature, 0.27 to 0.28 times at batch 32 and level at batch 8 (0.93 to 0.94); slower with the
  temperature alone at batch 8, 135 us against 82 (1.65 times; at batch 32 0.84 to 0.88), and with
  top-p 0.95 alone, 1.92 times at batch 8 on peaked logits and 3.86 on flat ones, where the cut
  keeps over half the vocabulary and the kernel takes its radix passes (at batch 32 0.93 and 1.83).
  Those figures give FlashInfer the token alone; with the two untruncated log-probabilities that
  dash-ops also returns formed beside it, dash-ops takes 0.072 to 1.01 times FlashInfer's time, but
  2.03 on flat logits under top-p alone at batch 8.
  Against PyTorch's sort-based path (sort, softmax, cumulative sum, multinomial, as Hugging Face's
  and vLLM's PyTorch samplers form it) every mode takes 0.090 to 0.86 times its time.
  By wall clock under Nsight Systems the host's part of a dash-ops call, about 0.12 ms, sets the
  time where the device's is shorter: greedy at batch 8 takes 0.15 ms against PyTorch's 0.11, and
  top-k with top-p at batch 8 0.18 against FlashInfer's 0.14.
  LoRA's layer is in no class: its benchmark's timed passes ran 100 ms of idle device apart, in
  which the card lowered its clocks, and the benchmark went with `dash-lora` on 2026-11-20 before
  that was mended (`crates/dash-ops/README.md`).
  From its warm-up passes, which ran without gaps, that crate's layer took with `fusion` and
  `autotune` 0.63 to 0.94 times PEFT's time over 6144 tokens and 0.78 to 1.12 over 2048, and with
  Burn's default kernels 0.83 to 1.09 where its bf16 product is near cuBLAS's and 2.2 to 9.1 times
  over 6144 tokens and at narrow outputs, all of that the base's bf16 product; its low-rank product
  within 1.1 times PEFT's in every build.
- dash-mlx's speed and memory — measured on one Apple M6 (32 GB) with MLX 0.32.3 (2026-10-28), not
  rerun on MLX 0.32.4 but for recompute, below; `crates/dash-mlx/README.md` has the tables and
  `examples/` the benchmarks.
  For `vocab_chunk` 0, chunks of 3072 are the fastest and leanest of 2048 to 32768 at 3072 rows of
  1024 and 248,320 tokens, where dash-ops takes 4096 or 8192.
  Recompute (`examples/checkpoint_bench.rs`): on eight blocks of 4096 tokens a forward and backward
  pass peaks at +914 MiB against plain autodiff's +2337, for 27% more time (375.5-376.2 ms against
  295.8-296.6; MLX 0.32.4, 2026-11-20 UTC, the blocks on a local projection; on 0.32.3 through
  dash-mlx's removed LoRA layer it was +920 MiB and 25%).
  The fused linear cross-entropy (`examples/loss_bench.rs`): at 3072 rows of 1024 against 248,320
  tokens, forward and backward take 425-432 ms at +1158 MiB with a frozen head and 574-575 ms at
  +2638 MiB with it trained, against 453-454 ms at +12378 MiB and 618-626 ms at +12863 MiB for
  mlx-rs's `CrossEntropy` over the whole logits.
  Sampling (`examples/sample_bench.rs`): at 32 rows of 248,320 tokens it takes 0.838-0.861 ms greedy
  and 36.6 ms with top-k, top-p and a temperature, against 1.25 and 42.4 ms for mlx-lm's sampler as
  MLX's operations; with top-p alone it trails that sampler, 35.8-35.9 ms at +1047 MiB against 30.6
  ms at +553 MiB, for the balanced tree's 18 passes over the sorted row that top-p's cut takes (17.1
  ms at +500 MiB with MLX's scan, whose cut differs from the definition's 2.68 times as often).
- dash-mlx's dispatch through mlx-c against mlx-rs's, the figures above being through mlx-rs —
  measured on one Apple M6 (32 GB) with a prebuilt MLX 0.32.4 (2026-10-31),
  `examples/dispatch_bench.rs`, 1000 dependent adds on `[1024]` f32, twelve processes through each
  in turn over two batches: with one evaluation a median of 1.40 µs an add (1.39-2.99) against 1.40
  (1.37-2.97), and with each add evaluated 100.0 µs (99.3-101.6) against 99.9 (96.3-102.5).
  The first two processes, straight after the builds and one through each, took 2.99 and 2.97 µs,
  and the other twenty-two 1.37 to 1.72, for a reason not looked into.
- dash-mag's training step against dash-mlx called directly — measured on one Apple M6 (32 GB) with
  a prebuilt MLX 0.32.4 (2026-11-20 UTC, the direct side on a local projection that computes what
  dash-mlx's removed LoRA layer computed), `crates/dash-mag/examples/step_bench.rs`, the gate's
  model at 80 tokens with clipping and AdamW, both ways through MLX's `fast` norm and rotation,
  twelve processes of each in turn: in f32 2.370 ms a step (2.248-3.627) against 2.254
  (2.183-2.375), in bf16 2.452 (2.347-2.556) against 2.367 (2.334-2.487); a second run of eight
  each, 2.318 against 2.256 and 2.436 against 2.376.
  Some applications were open, the load average was 1.30 to 1.48, and when sampled no other process
  used more than 5.8% of a core; f32's slowest gateway process was the first of all 48.
  In the update the gateway trails by host time per operation, 0.21 µs against 0.105 to build an add
  of one shape and 0.275 µs beside a scalar (2026-11-01), which comes to 42 µs where the gap is 42
  µs in f32 and 49 µs in bf16 (41 and 34 in the second run); evaluating in bf16 shows none (1.355
  against 1.357 ms).
  Its scalars stay on the host, where MLX's `full` took the update to 1.00-1.03 ms against
  0.77-0.79.
  The record of 2026-11-01, through that layer under a load of 2.1 to 2.8, gave 2.345 against 2.308
  in f32 and 2.554 against 2.402 in bf16.
- The quantized linear's speed — measured, bf16 inputs, groups of 128, each pass cycling through
  four copies of the weight so that it is read from memory (`examples/quant_bench.rs`, 2026-11-13,
  each card idle).
  Against Burn's bf16 matmul over the same weight unpacked, at [5120 x 17408]: on an RTX 5070 Ti, 1
  row 82 us (560 GB/s of weight) against 233, 8 rows 114 against 240, 16 rows 231 against 246, 32
  rows (decoding kernels) 338 against 259, 512 rows (prefill path) 2.78 ms against 2.51, 2048 rows
  10.0 against 9.7; on a Radeon AI PRO R9700, 1 row 139 us (330 GB/s) against 494, 8 rows 390
  against 495, 16 rows 689 against 495, 32 rows (decoding kernels) 1.89 ms against 0.50, 512 rows
  2.90 against 1.93, 2048 rows 8.01 against 7.69.
  The decoding kernels sum in f32 on the vector units, so past a few rows they are bound by those,
  not by the weight; they stop at 16 rows, where the two cards are close, and a kernel on the matrix
  units would take their place.
  At 1 row they read the weight at 62% (CUDA) and 52% (ROCm) of the card's bandwidth.
  Past 8 rows on the R9700 a kernel on RDNA4's 16x16x16 matrix products now runs in the decoding
  kernels' and the prefill path's place (`quant/wmma.rs`): each lane reads a packed word straight
  into its B operand, and `W` is never written out.
  Past 8 rows the decoding kernels cost as for 16 (their rows' variants are powers of two): at 10 to
  16 rows they took 441-463 us at [5120 x 17408] and 436-463 at [17408 x 5120], the matrix kernel
  254-263 and 353-375; at 8 rows the decoding kernels 252-274 and 253-260, the matrix kernel 251-256
  and 353-367 (2026-11-15 UTC, nothing else on the card).
  Those decoding figures disagree with the 2026-11-13 ones above for the same card, shape and
  benchmark (8 rows 390 us and 16 rows 689 at [5120 x 17408], against 252-274 and 446-455 here); the
  cause is not known.
  Against Burn's bf16 matmul, at [5120 x 17408]: 32 rows 265 us against 328, 128 rows 447 against
  616, 512 rows 1.44 ms against 2.16, 2048 rows 5.96 against 7.81 (61 TFLOPS; hipBLASLt's bf16
  matmul takes 2.67 ms at that shape, in the line on ROCm's speed below); at [17408 x 5120]: 32 rows
  668 us against 383, 128 rows 752 against 882, 512 rows 1.69 ms against 2.06, 2048 rows 6.18
  against 7.89 (2026-11-15 UTC, the card idle, a host load average of 0.13).
  Where a product makes fewer cubes than twice the device's compute units, the inputs are now split
  between cubes and their f32 sums added in order by a second kernel, which adds the bias and rounds
  once: at 32 rows of [17408 x 5120] (40 cubes for 64 compute units) that took 668 us to 363 (Burn's
  bf16 matmul 375), the other figures within 3% of those above (2026-11-15 UTC, a host load average
  of 1.5).
  The few cubes were so most of the gap, not all of it: [17408 x 5120] still takes 1.37 times [5120
  x 17408]'s 265 us at 32 rows, where the two do the same work.
  Past 64 rows a cube of the matrix kernel now takes 128 rows, so that each dequantized word serves
  eight products where it served four, and each cube reads its next step's share of `x`, words and
  scales while it computes on the current one; up to 64 rows it keeps 64 (`matrix_tiles` gives what
  switching measured).
  Against main built in the same session (2026-11-16 UTC, two passes of each, the card idle, host
  load averages 1.66-2.15): at [5120 x 17408] 16 rows 250-259 us against 260-263, 32 rows 252-260
  against 266-269, 128 rows 360-366 against 429-443, 512 rows 1.15-1.16 ms against 1.50, 2048 rows
  4.45-4.50 against 6.10 (81-82 TFLOPS, 0.59-0.60 of hipBLASLt's bf16 speed); at [17408 x 5120] 16
  rows 305-308 us against 365-367, 32 rows 310-311 against 364-370, 128 rows 416-417 against 752,
  512 rows 1.23-1.24 ms against 1.69-1.71, 2048 rows 4.61-4.63 against 6.22-6.25.
  Which outputs it computes and how it sums them are unchanged, and `tests/quant.rs` gives the same
  errors and shares as before on the R9700.
  MLX's figures are in the next line.
- The quantized linear's speed on MLX — measured on one Apple M6 (32 GB; Apple gives 170 GB/s) with
  a prebuilt MLX 0.32.4 and `MLX_ENABLE_TF32=0` (2026-11-14 UTC, the evening of the 13th in
  California), by a probe outside the tree calling MLX's quantized matmul on the repacked weight,
  scales and biases made once, for layer 0's `gate_proj` (5120 x 17408) and `down_proj` (17408
  x 5120) of the checkpoint above; each figure the median of 7 trials of 20 queued calls (decoding)
  or 4 (prefill) after 3 warm-up calls, the ranges over two runs, only terminals open, load averages
  1.07-1.37 (https://github.com/bayanasar/dashmag/issues/48).
  Decoding reads 47.4 MB (the 4-bit words, 16-bit scales and biases, and `x`), and MLX's bf16 matmul
  over the weight unpacked 178 MB; `gate_proj` then `down_proj`, with bf16 `x` and scales: 1 row
  0.292-0.361 and 0.290-0.301 ms (131-164 GB/s; `down_proj` took 0.3189-0.3193 ms, 148 GB/s, when
  measured again on 2026-11-15 UTC beside MLX's own quantization) against the bf16 matmul's
  1.145-1.151 (155-156 GB/s), 8 rows 0.611 and 0.620-0.622 ms (77-78 GB/s) against 1.417 and
  1.568-1.646, 32 rows 0.467-0.470 ms (101-102 GB/s) and 1.409-1.416 (34 GB/s) against 1.386-1.397
  and 1.490; with f16 `x` and scales, 1 row 0.314-0.345 and 0.319-0.322 ms, 8 rows 0.611 and
  0.623-0.626, 32 rows 0.491-0.494 and 1.412-1.413.
  MLX's `sum` over 1 GiB of f32 reads 163.5-163.6 GB/s, and 1 row comes up to it; at 8 and 32 rows
  MLX's kernels leave bandwidth unused, `down_proj` at 32 rows most, nearly as long as the bf16
  matmul.
  That is MLX's, not the repack's, and is left: MLX's own `quantize` (affine, 4 bits, groups of 128)
  of the same two weights dequantized to bf16 gives words, scales and biases of the repack's dtypes
  and shapes, and `quantized_matmul` from bf16 `x` took the same time over them within 0.63% at
  every row count of `gate_proj` and at 1, 8 and 32 rows of `down_proj` (8 rows of `gate_proj` 0.611
  ms either way, 32 rows of `down_proj` 1.412-1.414 against the repack's 1.409-1.411), the faster of
  the two not always the same; at 512 and 2048 rows of `down_proj` within 1.6% and 6.3%, each median
  inside the other's trials, which spread over 5.93-6.52 and 27.9-34.5 ms (2026-11-15 UTC, the
  evening of the 14th in California, the same method with the two interleaved, two runs, load
  averages 1.50-1.65).
  MLX's quantization does not keep GPTQ's weights: only 17.85% and 21.29% of its words equal the
  repack's, and dequantized against the bf16 weight it is off by up to 1.51e-2 and 6.45e-2 (the
  weights' largest 0.383 and 1.02), where the repack is off by the bf16 scales' rounding, 9.77e-4
  and 3.91e-3; MLX fits each group's own range, not GPTQ's grid, so quantizing again with MLX would
  change the model, and the repack does not.
  Prefill, 2·T·in·out over the time, with bf16 `x` and scales: 512 rows 4.891-4.892 and 6.30 ms
  (18.7 and 14.5 TFLOPS), 2048 rows 19.97-19.99 and 30.37-31.42 ms (18.3 and 11.6-12.0), against the
  bf16 matmul's 8.67-8.95 and 8.63-9.09, 41.51-41.87 and 38.43-38.54 ms (8.7-10.6 TFLOPS); with f16,
  4.922-4.923 and 6.70, 20.08-20.16 and 31.66-31.75 ms (11.5-18.5 TFLOPS).
  With f32 scales, the choice not taken, prefill from bf16 `x` ran at 4.0-4.3 TFLOPS, 2.9 to 4.3
  times as long.
  `quantized_linear` makes the scales and biases on each call, which adds to the figures above
  0.028-0.030 ms a call at 1 row in bf16 (0.345-0.348 against 0.315-0.319 ms) and 0.010-0.015 in
  f16, and at 512 rows 0.5% or less for `gate_proj`'s shape, within the runs' spread for
  `down_proj`'s (the same shapes with synthetic weights, 2026-11-14, two runs, load averages
  1.55-1.60).
- `put_along_axis_owned` writing in place — measured, not tested: the test checks that its results
  are `put_along_axis`'s and that a held clone or slice keeps its values, not that no copy is made.
  `examples/put_owned_bench.rs` on Flex, `[32, 2^21]` f32 (256 MiB), one position written per row a
  step, each step evaluated: on an AMD Ryzen 9 9900X, `put_along_axis` 96.6 ms a step (median,
  91.1-110.1) against 0.001 ms owned (2026-11-13); on an Intel Xeon at 2.80 GHz, with a probe of the
  same shape, 178.9 ms (161.4-275.6) against 0.002 (2026-11-13).
  Not measured on CUDA or ROCm.
  On MLX (an Apple M6, MLX 0.32.4) a write right after an `eval` of the tensor copies either way,
  until the GPU's completion handler releases the buffer: at 1 GiB a median of 14.3 ms either way
  (the fastest step 14.2 ms owned, 0.25 not), and with 1 ms between the `eval` and the write
  0.13-0.51 ms at 256 MiB (2026-11-13).
- Prefill on ROCm on kernels — the forward passes only.
  On gfx1201 CubeCL offers 16x16x16 matrix products and no `mma.sync` m16n8k16 or `ldmatrix`, for
  which `attention/kernels.rs` and the chunked delta rule's tensor-core kernels are written.
  Attention's forward has a kernel of its own there (`attention/wmma.rs`, see Decisions), taken
  where the products' register layout is RDNA4's, which it checks on the device first;
  `examples/mma_layout.rs` prints that layout and checks one product against the host (on the R9700,
  all 256 elements exact).
  Against torch's records (`tests/attention_masks.rs`, 2026-11-14 UTC), its output and log-sum-exp
  relative to each one's largest value: on the causal records bf16 o 2.51e-3 and lse 1.04e-7, f16 o
  4.39e-4 and lse 1.04e-7, under bounds of 3.4e-3, 2.5e-7, 4.6e-4 and 1.7e-7 (f16's o within 5% of
  its bound); on the mask records bf16 o 3.01e-3 and lse 1.08e-7, f16 o 3.66e-4 and lse 1.08e-7,
  under 3.2e-3, 1.2e-7, 3.9e-4 and 1.2e-7.
  Measured on a Radeon AI PRO R9700, causal, B 1, Hq 24, Hkv 4, D 256, bf16, with nothing else on
  the card and a host load average of 0.75 (`examples/attention_bench.rs <T> forward hq=24 hkv=4`,
  2026-11-14 UTC): the forward takes 2.20 ms at T 2048, 7.47 at 4096 and 28.18 at 8192 (23-29
  TFLOPS, at 2·T²·D·Hq for the causal half), and its largest allocation is the inputs' (48, 96 and
  192 MiB).
  The same benchmark on the reference, before the kernel (2026-11-14 UTC): 23.0 ms at 2048 and 77.9
  at 4096, with a largest allocation of 384 and 1536 MiB, the f32 scores (T² · Hq · 4 bytes).
  At T 8192 the machine lost power as the reference started (Kernel-Power 41, bugcheck 0), the
  second time under a heavy load.
  The kernel loads the next key and value tiles after a barrier, not while it computes on the
  current ones.
  At `D` 256 two waves now share each 16 queries, each holding half of the query and of the output's
  accumulator and the scores' halves added through shared memory (see Decisions; 211 registers
  spilled before, none now), a cube takes eight groups of 16 queries rather than four, and the tiles
  are read with no branch before a read.
  The forward alone then takes 1.128, 4.176 and 15.130 ms a launch at T 2048, 4096 and 8192 against
  2.001, 7.496 and 27.711 for the kernel before, built in the same session (46-55 TFLOPS; device
  time, medians of three runs taken in turn, 2026-11-17 UTC, the card idle, host load averages
  3.61-4.33); at `D` 128 0.515, 1.791 and 6.805 against 0.583, 1.998 and 7.733, at `D` 64 0.368,
  1.167 and 4.509 against 0.392, 1.264 and 4.849; causal forward and backward at `D` 256 6.91-7.08,
  21.38-21.57 and 82.82-83.32 ms against 7.90-8.01, 24.83-24.98 and 95.68-96.35.
  The scores at `D` 256 are summed in two halves, so 31 of the attention tests' 1030 printed errors
  move, 15 up and 16 down, at most 0.88 of a bound; the torch records' are the same.
  From f32 inputs the chunked delta rule's forward runs its f32 kernels, which now fit 64 KiB of
  shared memory at `Dk = Dv = 128` by three changes: the state passing has a 57 KiB form for such a
  device, reading `W` and `kt` a half at a time (90 KiB before); the prep kernel holds `A` where the
  keys were (49.25 KiB, 65.5 before); and the output kernel takes the keys 64 columns at a time,
  with `P` and the streamed rows in their place (57 KiB, 81.25 before).
  Every sum runs in the order it did, and the two state passings give the same bits on CUDA.
  From bf16 and f16 inputs with heads of 32, 64 or 128 the forward now runs kernels of its own on
  the 16x16x16 matrix products, taken on attention's check of the layout
  (`gated_delta/chunk/cube/wmma.rs`, see Decisions): they form what the tensor-core kernels form,
  with the same intermediates in the input dtype, and give their errors.
  On the R9700 (2026-11-15 UTC, `--test gated_delta_chunk --test gated_delta_packed`, 30 green), the
  recorded bf16 case against float64: output 6.12e-3 (CUDA's tensor cores 6.12e-3) and final state
  3.97e-3; packed, 4.13e-3 and 3.75e-3, where fla's bf16 path is 4.15e-3 and 3.75e-3; against the
  f32 reference, the final state at heads of 128 7.01e-3 (CUDA's 7.01e-3), from f16 the output
  3.47e-4 and the final state 5.62e-4.
  At H 48, Dk = Dv = 128, bf16, the l2 normalisation in the kernel, one sequence, the forward takes
  1.52-1.55 ms at T 2048 and 5.31-5.40 ms at T 8192, against the f32 kernels' 3.79-3.85 and
  13.21-13.33 ms built from main in the same session, 2.5 times as fast
  (`examples/gated_delta_chunk_bench.rs <T> 48 128 bf16 1 one <reps> forward`, two passes of each,
  2026-11-15 UTC, nothing else on the card, host load averages 0.36-1.52; the reference took 13.5 ms
  at T 2048).
  How that time divides between the three kernels has not been measured: rocprofv3 finds no agent
  under WSL2.
  Attention's backward has kernels of its own there now (`attention/wmma_backward.rs`, see
  Decisions): after the delta kernel, the query gradient a lane per query, as the forward, and the
  key and value gradients a lane per key, the default's sums (the query gradient in a fixed order, a
  key block's queries never split between cubes, whatever the options ask; `wmma_backward_takes`
  tells tests so).
  On the R9700 (2026-11-16 UTC, `--test attention --test attention_masks`, 19 green) the gradients
  against torch's records, relative to each one's largest value: on the causal records bf16 dq
  4.14e-3, dk 3.05e-3 and dv 3.97e-3, f16 4.46e-4, 3.44e-4 and 3.795e-4, under bounds of 4.7e-3,
  4e-3, 4.2e-3, 4.7e-4, 3.6e-4 and 4e-4; on the mask records bf16 4.08e-3, 4.08e-3 and 3.37e-3, f16
  7.08e-4, 6.54e-4 and 6.12e-4, under 4.3e-3, 4.4e-3, 3.6e-3, 7.4e-4, 6.9e-4 and 6.4e-4.
  Three are within 5% of their bound, all from f16: dk on the causal records (4.4% under) and dq and
  dv on the mask records (4.3% and 4.4%); f16's dv on the causal records is 5.1% under.
  Against the reference on the tiled cases, dq, dk and dv 7.31e-3, 4.37e-3 and 3.71e-3 from bf16 and
  6.94e-4, 6.41e-4 and 4.66e-4 from f16, under bounds of 7.7e-3, 4.6e-3, 3.9e-3, 7.3e-4, 6.8e-4 and
  4.9e-4 (`tests/attention_masks.rs`' `TILED_*`): bf16's dv and f16's dq and dv within 5% of theirs
  (4.9%, 4.97% at four figures, and 4.9% under), bf16's dq and dk 5.1% and 5.0% under (5.04% at four
  figures).
  At `D` 256 the waves that share each 16 rows split the sums of the scores and of their gradient
  over `D` and add their parts through shared memory, so that each product runs once
  (`wmma_backward.rs`' `sum_partials`); at `D` 128 the key and value gradients' waves each form them
  whole, 32 queries a step, which their shared memory leaves room for and which took 0.93 to 0.95
  times the time of splitting at T 4096, and 1.03 to 1.06 times at 2048 (3.89-3.92 ms against
  3.70-3.79).
  Causal, B 1, Hq 24, Hkv 4, bf16 (`examples/attention_bench.rs <T> causal fixed hq=24 hkv=4
  [d128|d64]`, the card idle, host load averages 1.41-3.64), against the version before the split
  built in the same session, two passes each: at `D` 256 the backward takes 8.73-8.83 ms at T 2048
  against 18.75-18.83, 27.17-27.25 at T 4096 against 72.60-73.18, and 104.05-104.92 at T 8192
  against 285.00-285.09; at `D` 128 3.95-3.97 and 11.09-11.16 ms at T 2048 and 4096 (3.96-3.97 and
  10.97-11.06), at `D` 64 2.42-2.46 and 6.10-6.28 (2.41-2.52 and 6.15-6.21).
  The reference took 31.82 ms at `D` 256 and T 2048, its largest allocation 384 MiB against the
  kernels' 48 (measured beside the version before the split, earlier that day).
  Neither kernel reads its next tile while it computes on the current one.
  They stage their tiles with no branch before a read, the rows past the limit read from row 0 and
  replaced by zeros, where a read behind an `if` the compiler could not prove taken waited for the
  one before; the forward's kernel, which then spilled, took 5% longer read that way (it reads so
  since its split, above).
  Causal, Hq 24, Hkv 4, D 256 (medians per launch over three runs taken in turn, against the tree
  before built in the same session, 2026-11-16 UTC, the card idle, host load averages 3.35-3.95):
  the key and value gradients' kernel takes 12.34 and 48.67 ms at T 4096 and 8192 against 13.94 and
  54.31, the query gradient's 4.79 and 19.28 against 5.50 and 21.78; forward and backward
  24.87-25.11 ms and 95.96-96.93 against 27.06-27.34 and 103.68-104.97, the test errors unchanged.
  The transposed tiles (the forward's value tile, the query gradient's key tile, the key and value
  gradients' query and output-gradient tiles) are now read through a view of two elements a vector,
  a unit taking a pair of columns of eight rows and writing two transposed vectors, every unit of
  the cube taking a part (half of them in the forward at `D` 256 and 64), where 32 or 64 units had
  each taken eight rows of 16 bytes and transposed them in registers.
  A lane's registers at `D` 256, 128 and 64: the forward 162, 196 and 120 against 192, 208 and 149;
  the query gradient 198, 249 and 170 against 228, 256 (8 spilled) and 176; the key and value
  gradients 256 with 83 spilled, 256 with none and 208, against 256 with 99, 256 with 26 and 248
  (`GPU_DUMP_CODE_OBJECT=1`).
  Device time per launch at T 4096 and 8192 (causal, Hq 24, Hkv 4, medians of three runs taken in
  turn against main built in the same session, 2026-11-17 UTC, the card idle, host load averages
  3.31-4.28): at `D` 256 the key and value gradients 9.250 and 36.345 ms against 12.464 and 48.470,
  the query gradient 4.660 and 18.267 against 4.918 and 19.920, the forward alone 4.112 and 14.849
  against 4.232 and 15.182; at `D` 128 5.059 and 18.874 against 5.301 and 20.159, 2.253 and 8.269
  against 2.450 and 8.975, 1.743 and 6.699 against 1.802 and 6.879; at `D` 64 2.663 and 7.284
  against 2.694 and 8.310, 1.320 and 4.915 against 1.409 and 5.143, 1.175 and 4.489 against 1.178
  and 4.558.
  Between the backward's launches the forward at `D` 256 took 3.734 and 14.015 against 3.610 and
  13.752; the cause has not been looked into.
  Forward and backward 18.09-18.24 and 69.30-69.88 ms at `D` 256 against 21.44-21.65 and
  82.53-83.29, 8.92-9.08 and 33.70-33.97 at 128 against 9.31-9.53 and 35.76-36.02, 5.39-5.50 and
  16.55-16.84 at 64 against 5.51-5.62 and 17.86-17.96; the test errors unchanged, all 1030 printed.
  The forward's value tile and the query gradient's key tile are now read from copies of `V` and `K`
  transposed ahead of those kernels in blocks of 16 keys (`[B, H, T / 16, D, 16]`, `wmma.rs`'
  `blocked_kernel`), a 16-byte read and write per column of eight keys, where each step had
  transposed them from the inputs; the key and value gradients still transpose theirs, where a probe
  that read their tiles so took 1.03 times as long at `D` 256 (2026-11-19) and the copies would be
  of the query heads'.
  Device time per launch at T 4096 and 8192 (causal, Hq 24, Hkv 4, medians of three runs taken in
  turn against main built in the same session, 2026-11-19 UTC, no other process on the GPU when
  sampled after the runs, the host's desktop in use, host load averages 1.91-4.31), between the
  backward's launches: the forward at `D` 256 4.632 and 12.127 ms against 5.500 and 14.104, at 128
  2.245 and 6.899 against 2.499 and 7.557, at 64 1.569 and 5.323 against 1.741 and 5.768; the query
  gradient 5.982 and 16.234 against 7.377 and 18.353, 2.929 and 7.430 against 3.413 and 8.650, 1.833
  and 6.871 against 2.056 and 7.133; the key and value gradients' kernel, unchanged, 12.975 and
  36.729 against 13.979 and 36.479 at `D` 256, 7.314 and 19.116 against 7.405 and 19.096 at 128,
  3.977 and 10.636 against 4.096 and 10.000 at 64 (0.93 to 1.06 times); the copies 0.015 to 0.081
  ms.
  The forward alone 4.879 and 15.026 ms against 5.462 and 17.028 at `D` 256, 2.366 and 7.784 against
  2.623 and 8.153 at 128, 1.654 and 5.572 against 1.851 and 5.880 at 64 (0.88 to 0.95 times), the
  copy ahead of it 0.017 to 0.129 ms.
  Main's own forward alone took 1.15 to 1.58 times its times of 2026-11-17 above (4.112 and 14.849,
  1.743 and 6.699, 1.175 and 4.489), while its forward and backward at `D` 256 and T 8192 took 0.96
  to 0.99 times theirs (67.27-68.77 against 69.30-69.88); the cause has not been looked into.
  Forward and backward 17.11-22.01 and 62.18-63.83 ms at `D` 256 against 17.36-18.65 and
  67.27-68.77, 9.04-12.83 and 31.43-31.53 at 128 against 11.97-13.19 and 32.54-32.58, 6.46-6.71 and
  15.48-15.88 at 64 against 7.09-8.18 and 15.55-15.91; the test errors unchanged, all 1030 printed.
  Tried on the same benchmark and not taken (device time against the tree before, built in the same
  session, 2026-11-17 and 19 UTC): the key and value gradients in two passes, which took their
  spills away and no time (35.8 ms against 36.4 at `D` 256 and T 8192, 1.04 times at T 4096);
  reading the next step's tiles into registers while the current step computes, 0.95 of the
  forward's time at `D` 256 (0.94 on 2026-11-19) and 1.02 to 1.05 of the query gradient's, likely
  held back by `sync_cube()`'s wait for every read in flight at each barrier (a workgroup-scope
  fence, `s_wait_loadcnt 0` in WGP mode in the code objects; not isolated); transposing four or
  eight elements a read rather than two, 1.15 and 1.34 times the key and value gradients' time at
  `D` 256 and T 8192; and the kernels compiled for one CU per workgroup (`+cumode`, a local patch of
  `cubecl-llvm`), which drops that wait: the key and value gradients 0.89 of their time at `D` 256,
  but the forward 1.07 and the query gradient 1.14; under it reading ahead took the forward from
  15.18 to 13.48 ms at `D` 256 and T 8192, where without it from 14.13 to 13.23, and the query
  gradient from 21.07 to 22.39, where without it from 18.55 to 18.80 (2026-11-19).
  The key and value gradients at `D` 256, the slowest of the three kernels (36.6 ms at T 8192, about
  45 TFLOPS at 4·2·T²/2·D·Hq, against the query gradient's 76 at 3·2·T²/2·D·Hq over its 16.234 ms in
  the blocked copies' measurement above), have resisted the same way (device time, medians of three
  runs taken in turn against main built in the same session, 2026-11-19 UTC, host load averages
  1.35-4.40; whether anything else used the card was not checked during these runs): four waves to
  each 16 keys (`dkdv_shape` 2, 4, 16, split) took their spills away (189 registers, none spilled)
  and took 1.31 times as long at T 8192, with 32 keys a cube, so that the query tiles are read twice
  as often a key, and the scores' parts added four ways; the transposed tiles in the row tiles'
  shared memory (a probe, 32 KiB a cube rather than 48) left the time where it was; and the two
  waves of a group each finishing half of the probabilities and their gradient and exchanging them
  through shared memory, one barrier more, took 1.02 to 1.04 times as long, and moved one of the
  1030 error lines in its fourth digit, which the same finishing without the exchange did not; why
  has not been looked into.
  Probes that leave one part of a step out (wrong values, `D` 256 and T 8192): without the S and dP
  products 0.61 of the time, without the dV and dK products 0.61, without the exponentials and the
  masks 0.78 (0.77 to 0.80 at `D` 64, where nothing spills), without adding the scores' parts 0.82.
  CubeCL 0.11's `exp` lowers on gfx1201 to 12 instructions (`llc`), `exp2` to 6; `exp2` is CubeCL's
  from 0.12.0-pre.2, which took it from https://github.com/tracel-ai/cubecl/pull/2016 (it was
  written in https://github.com/tracel-ai/cubecl/pull/2019, merged into a development branch); it is
  not in 0.11.4.
  In a masked step the `&&` of the query's interval puts the reads of its bounds behind branches,
  each waited for in turn (seen in the code objects, not measured).
  The chunked delta rule's backward runs its f32 kernels there now, fitted in 64 KiB as the
  forward's were: a 49 KiB form of the state passing (taking `kt` half of the state's rows at a time
  and `qg` and `W` 16 tokens at a time, read when each part comes), the kernels through `P`, through
  `A` and for `P^T dO` holding the queries and keys 64 columns at a time in regions reused from
  phase to phase, and the products with the state without a reduction array of their own (with one,
  at exactly 64 KiB, that kernel did not launch on the R9700, although one-cube kernels declaring
  exactly 64 KiB of arrays launch and compute correctly there, measured 2026-11-16; what refused it
  has not been looked into); at most 63 KiB.
  The kernel for `P^T dO` had held 81.25 KiB without the shared-memory count including it, so the
  count now does; it holds 49.5 KiB.
  Every sum runs in the order it did; the step of the state passing that adds `qg^T dO - W^T dV'` to
  the decayed gradient is written as fused operations, with the decayed gradient rounded on its own,
  because the two forms run the loop over the tokens unrolled and not (unrolled around its barriers,
  HIP took 73-84 s to compile the 49 KiB form, and forward and backward together ran 2.2 times as
  long), and a compiler fuses a multiplication into the next addition only where they meet in
  straight-line code.
  With that the two forms give the same bits on CUDA
  (`the_state_passings_for_64_kib_give_the_same_bits`, forward and every gradient; on the R9700,
  which launches only the 64 KiB forms, the test runs one form twice), and CUDA's test errors are
  those before but one, packed f32 `dh0` against fla, 1.245e-7 where it was 1.037e-7.
  At H 48, Dk = Dv = 128, bf16, one sequence, forward and backward through Autodiff take 13.05-13.23
  ms at T 2048 against 34.14-34.46 with the reference's backward built from main in the same
  session, the pool growing by 687 MiB against 978-1075, and 51.19-52.40 ms at T 8192
  (`examples/gated_delta_chunk_bench.rs <T> 48 128 bf16 1 one <reps> both`, two passes each,
  2026-11-16 UTC, the card idle, host load averages 2.19-3.10).
  From bf16 and f16 inputs with heads of 32, 64 or 128 the backward now runs kernels of its own on
  the 16x16x16 products (`gated_delta/chunk/cube/wmma_bwd.rs`, see Decisions): the prep kernel again
  in a form that also writes the keys and `U` by rows, `T^T` and `W^T`, the forward's state passing,
  then `P^T dO`, the state passing backward (the state's gradient transposed in registers, as the
  forward keeps the state), the products with the states, and the WY part, with the tensor-core
  kernels' intermediates in the input dtype; at most 59.0 KiB of shared memory at `Dk = Dv = 128`.
  On the R9700 (2026-11-16 UTC, `--test gated_delta_chunk --test gated_delta_packed`, 30 green,
  every launch of the bf16 case on the matrix products) the recorded bf16 case against float64: dq
  5.34e-3, dk 4.59e-3, dv 3.23e-3, dg 1.81e-3, dbeta 2.86e-3, dh0 2.04e-3 (torch's bf16 8.06e-3,
  7.02e-3, 4.57e-3, 3.53e-3, 6.10e-3, 2.19e-3; dq the same to three digits as CUDA's tensor cores,
  5.34e-3); packed, dq 5.58e-3, dk 3.38e-3, dv 5.12e-3, dg 9.12e-4, dbeta 2.89e-3, dh0 3.21e-3,
  where fla's bf16 path is 6.36e-3, 4.14e-3, 5.12e-3, 9.47e-4, 4.51e-3 and 1.71e-3; against the
  reference the largest is dg at `[1, 130, 3, 64, 128]` without the l2 normalisation, 1.12e-2.
  Forward and backward, as above: 6.79-6.98 ms at T 2048 against 13.05-13.06 for main built in the
  same session, and 31.40-31.53 at T 8192 against 51.32-52.07, the pool growing by 449 MiB against
  687 and 1552 against 2703 (two passes each, 2026-11-16 UTC, the card idle, host load averages
  2.83-3.09).
  With the products with the states reading each block of their loop over `Dv` before the products
  of the block before it: 6.78-6.80 ms at T 2048 and 31.10-31.11 at T 8192, against 6.85-6.98 and
  31.51-31.57 without, built in the same session (two passes each, 2026-11-16 UTC, the card idle,
  host load averages 2.94-3.34), the test errors unchanged.
  Device time per kernel, T 2048 and T 8192 (CubeCL's profiling logger, `level = "basic"`, before
  that change; medians of 8 iterations after the first, 2026-11-16 UTC, the card idle, host load
  averages 2.02-2.10), of 6.46 and 30.93 ms: the products with the states 1.432 and 7.902, the
  backward's prep 0.792 and 4.489, the state passing backward 0.924 and 3.569, the elementwise
  multiplications 0.582 and 2.825, the WY part 0.542 and 2.437, the two forward state passings 0.653
  and 2.231, the forward's prep 0.437 and 1.948, its output 0.403 and 1.929, `dv_local` 0.308 and
  1.615, the casts 0.184 and 0.973.
  With the reads ahead, the products with the states take 1.303 and 7.365 (2026-11-16 UTC, host load
  averages 3.22 and 3.20).
  So from T 2048 to 8192 the per-chunk kernels take 4.46-5.67 times as long and the two state
  passings 3.42-3.86, and the elementwise multiplications and casts, whose work is linear in the
  tokens, 4.85 and 5.29: likely the 64 MB cache, which holds a `[1, 2048, 48, 128]` bf16 tensor (24
  MiB) and not one at T 8192 (96 MiB); no counter here shows it (rocprof does not run under WSL2).
  The state passing backward now runs eight waves a cube (four at `Dk = 32`), each holding half the
  tiles of the state's gradient, and reads the next chunk's inputs but the state into registers
  while it forms the current chunk's gradient, as the forward's state passing does; with four waves
  those reads do not fit in a lane's 256 registers (238 spilled, and it ran slower than without
  them).
  Before, it read each chunk after a barrier and waited: with 48.5 KiB of shared memory one of its
  cubes runs on a multiprocessor, two waves a SIMD, and in the code objects
  (`GPU_DUMP_CODE_OBJECT=1`) each read behind an `if` the compiler could not prove taken waited for
  the one before; reading every chunk's inputs from one chunk, which stays in the cache, took it
  from 3.56 to 2.32 ms at T 8192, and launching a quarter of its cubes to 1.28.
  Device time at T 2048 and 8192: 0.510 and 1.947 ms against 0.927 and 3.577 for main built in the
  same session, the other kernels unchanged, all kernels 5.94 and 28.77 ms against 6.33 and 30.41
  (medians of 18 passes, six from each of three runs taken in turn, 2026-11-16 UTC, the card idle,
  host load averages 1.69-2.94); forward and backward 6.73-7.00 ms and 29.73-29.87 against 7.37-7.62
  and 31.51-31.66, the test errors unchanged.
  The WY kernel's copies into shared memory now issue a unit's reads, then its writes, and the prep
  kernel reads the keys' rows past the chunk from token 0 and zeroes them, with no branch before a
  read.
  Device time at T 2048 and 8192: the WY kernel 0.500 and 2.311 ms against 0.547 and 2.439, the two
  prep kernels 1.272 and 6.075 against 1.249 and 6.454, all kernels 5.93 and 28.33 against 5.95 and
  28.81, against the tree before built in the same session (medians of 18 passes as above,
  2026-11-16 UTC, the card idle, host load averages 3.14-3.51); forward and backward 6.86-7.06 ms
  and 29.25-29.39 against 6.84-7.05 and 29.77-30.32, the test errors unchanged.
- A clean exit on ROCm with work still queued — not with CubeCL 0.11.1, under WSL2 or natively on
  Linux: a process that exits while CubeCL's device thread is still running work it queued crashes
  with SIGSEGV in the HIP runtime's teardown. Under `rocgdb` (2026-11-16 UTC) the main thread was in
  `hsaKmtReleaseSystemProperties` destroying the WDDM device while the device thread created a HIP
  stream for a test thread's first work (`hsaKmtCreateQueueV2`, in librocdxg's `ComputeQueue`).
  `tests/operations_dtypes.rs` in dash-mag ended that way every time (40 of 40 runs, on one thread
  and on the default threads): it creates tensors to see them refused and never read them. Each of
  its tests now reads one result before it ends, and it exits cleanly (40 of 40), the whole dash-mag
  suite with it. An application that ends with work queued and unread would crash the same way after
  correct results; reading a result first waits for the work. ROCm on native Linux, without
  librocdxg, does the same (below). Reported upstream with a reproduction on Burn alone
  (https://github.com/tracel-ai/cubecl/issues/2196). Made small on 2026-12-23, with CubeCL alone on
  a Radeon 890M, natively on Linux: a program that asks for 31 small buffers and returns ended with
  0 in 10 runs of 10, with 32, 33, 48 or 64 with 139 in 10 of 10 each, and with 100 with 0. CubeCL
  hands its work over by 32 operations at a time, and the crash is its thread's first call reaching
  HIP as the process ends. On CUDA (RTX 5070 Ti) the same programs end with 0 and, from 32 on, print
  16 to 31 panics (`CUDA_ERROR_DEINITIALIZED`). A sync, a flush or a value read before the end
  leaves neither, and `dash_mag::synchronize()` says so now: `tests/loss.rs` in dash-mag, whose
  `what_does_not_fit_is_refused` crashed 5 of 5, ends with it, and 10 runs of 10 ended with 0.
  CubeCL closes its devices before the exit from 0.12.0-pre on
  (https://github.com/tracel-ai/cubecl/pull/1972 and https://github.com/tracel-ai/cubecl/pull/2137),
  not run here.
- ROCm's speed — measured once, on one idle Radeon AI PRO R9700 (gfx1201) under WSL2 with ROCm
  7.2.1, on a 4-core i3-10105F host (2026-11-13), wall clock, best of three passes.
  Burn's bf16 matmul without autotune (`examples/matmul_bench.rs --features rocm`) against hipBLASLt
  7.2.1 through a small program outside the tree, the best of the algorithms its heuristic offers,
  same shapes and inputs: at prefill shapes, which are bound by the matrix units, Burn reaches about
  36% of hipBLASLt ([2048x5120]x[5120x17408] 7.52 ms against 2.67, 48.6 TFLOPS against 136.7;
  [2048x17408]x[17408x5120] 7.63 against 2.74; [2048x5120]x[5120x248320] 111.4 against 40.6); at
  decoding shapes, which are bound by memory, it is within 2-21% ([1x5120]x[5120x17408] 0.312 ms
  against 0.296; [32x5120]x[5120x17408] 0.317 against 0.300; [32x17408]x[17408x5120] 0.363 against
  0.300; [32x5120]x[5120x248320] 4.18 against 4.11, about 600 GB/s).
  With autotune (`rocm,autotune`) the prefill shapes reach 50.0, 61.7 and 71.3 TFLOPS (7.30, 5.92
  and 73.1 ms), 37-56% of hipBLASLt, and the decoding ones stay within 2-40% (0.326, 0.351, 0.421
  and 4.19 ms).
  Which of CubeCL's kernels ran has not been looked at.
  The host lost power once, as the first autotune pass started; the rerun completed.
  Dispatch (`examples/dispatch_bench.rs`, bf16 [8x1024]x[1024x1024]): 40.7 us a matmul back to back
  (20.9 to issue), 211 us to read one element, 24 x (matmul + 10 x (mul, tanh)) 6.60 ms a step; with
  fusion 44.8 us, 533 us and 6.82 ms.
  The same chain took 1.24-1.26 ms with fusion and autotune on an RTX 5070 Ti host under WSL2, on a
  shared machine (driver 617.14, `examples/dispatch_bench.rs`' doc, 2026-10-25), 5.4-5.5 times less
  than 6.82 here, which is with fusion and without autotune; the CPU, the GPU and the runtime all
  differ between the two, so the host is the likely cause, not an isolated one.
  Fusion does not help here, and a decoding step of about a thousand small kernels is likely set by
  the host (https://github.com/bayanasar/dashmag/issues/49).
- A decoding step's speed with and without replay — measured on two machines, each idle but for the
  run (2026-12-03), and not inside a training process on either (below): a Radeon AI PRO R9700
  (gfx1201) under WSL2 with ROCm 7.2.1 on its 4-core i3-10105F host, the machine that asked for it
  (https://github.com/bayanasar/dashmag/issues/67), and an RTX 5070 Ti (driver 617.14) under WSL2 on
  an AMD Ryzen 9 9900X host, the card idle before each run but for the desktop's 2.2 GiB.
  On the R9700, medians of each of two rounds, direct then replayed: without fusion or autotune 43.8
  and 48.6 ms against 17.46 and 17.45 at 8 rows, 52.1 and 43.4 against 19.24 and 19.35 at 16, 37.7
  and 38.0 against 22.31 and 22.45 at 32; with `fusion` 38.5 and 39.0 against 16.25 and 16.21 at 8,
  38.8 against 18.51 and 18.42 at 16, 37.7 and 38.3 against 21.99 and 22.24 at 32; with `autotune`
  36.0 and 49.1 against 14.79 and 14.98 at 8, 42.7 and 46.0 against 16.87 and 16.84 at 16, 45.2 and
  38.5 against 20.75 and 20.69 at 32; with both 43.1 and 40.9 against 13.75 and 13.73 at 8, 40.1 and
  46.3 against 15.67 and 15.58 at 16, 40.8 and 40.3 against 19.45 at 32: replay takes 1.7 to 3.3
  times less time a step there.
  The first step, which records, takes 2.5 s against 2.2 directly (with autotune 12 to 26 s in the
  first round and 3 to 5 s in the second: something was kept between processes there, CubeCL's
  tuning or HIP's compiled kernels, which was not looked at); a step launches 1973 kernels on ROCm,
  48 fewer than on CUDA, all in attention.
  On the RTX 5070 Ti, `crates/dash-mag/examples/decode_bench.rs`, Qwen3.5-0.8B's shapes (24 layers,
  three of the gated delta rule to one of attention) on random bf16 weights, a cache of 1024, 50
  steps after 5, the tokens drawn on the device and read back each step, outside the replay; medians
  of each of two rounds, direct then replayed: without fusion or autotune 27.1 and 26.6 ms against
  13.25 and 13.28 at 8 rows, 27.2 and 26.4 against 14.80 and 14.81 at 16, 25.7 and 25.8 against
  17.89 and 17.87 at 32; with `fusion` 25.1 and 26.7 against 13.36 at 8, 22.2 to 26.9 against 15.20
  at 16, 22.8 to 27.5 against 19.50 at 32; with `autotune` 23.1 against 9.06 to 9.61 at 8, 22.0 to
  23.5 against 10.7 to 11.0 at 16, 22.8 to 24.3 against 13.4 at 32; with both 24.0 to 26.8 against
  8.9 to 9.5 at 8, 21.8 to 25.6 against 10.3 to 10.6 at 16, 21.2 to 23.9 against 13.3 to 14.2 at 32.
  Replay takes 1.2 to 3.0 times less time a step, the least with fusion at 32 rows; its steps stay
  within 3% of their median in all but one run, where direct steps spread from about half to over
  twice theirs.
  The first step, which records, takes 1.0 s against 0.8 s directly (with autotune both 10 to 20 s,
  the tuning); at 32 rows the card held at most 7346 MiB against 5774 directly (7.17 and 5.64 GiB,
  1.5 GiB more), at 8 rows 4916 against 4802 MiB, the most `nvidia-smi` reported in samples every
  0.2 s through each run, the desktop's 2.2 GiB included, since the recording keeps its buffers.
  Kernels a step (`decode_bench count`, CubeCL's launch observer, the same at 8 and 32 rows): 2021
  without fusion, of which the 79 RMSNorms 754 (10 kernels each, 8 for the 18 already in f32: Burn
  composes it, and MLX's own is one; 49 before the layers and the head, 18 on the gated delta rule's
  output, 12 on attention's queries and keys), the gated delta rule's layers 630 besides their norms
  (35 a layer: 5 matmuls, 2 dash-ops kernels, and 28 for the gates' sigmoid and softplus, the output
  gate's SiLU, casts and splits), attention 270 besides its norms (45 a layer), the MLPs 312 (13 a
  layer: 3 matmuls, 9 for the SiLU and 1 for the product), residuals 48, the step's positions 4,
  embedding, output head and sampling 1 each; with fusion 792, of which 189 fused element-wise
  kernels, 187 matmuls, 81 casts, 80 constant fills, 48 slices, 36 slice assignments, 79 reductions
  (the norms'), the 49 dash-ops kernels, 12 scatters (the caches' writes) and 31 element-wise
  kernels fusion left alone (12 products, 12 products by a scalar, 7 sums) (fusion launches from its
  own thread, so its kernels are not split by part).
  What fusion leaves to merge: an RMSNorm kernel of dash-ops' own would take 675 of the 2021
  kernels, and with fusion the 79 reductions and 79 of the 80 constant fills (each norm's epsilon)
  with their casts; the gates and the output gate of the gated delta rule folded into kernels of its
  own, part of the 28 a layer; SiLU, 9 kernels on Burn without fusion.
  A training process decodes about twice as slowly as decoding alone (the issue); on the Ryzen host
  and the RTX 5070 Ti, restricted to 4 cores and 8 threads (`taskset`, which alone changed nothing:
  25.1 to 27.1 ms directly at 8 and 32 rows, 13.2 to 18.1 replayed), each of what such a process
  holds and does slowed the direct step and none the replayed one: two more resident copies of the
  weights 29.4 to 33.0 ms directly (replayed 13.2 and 17.9 to 18.0), 4 GiB of tensors of scattered
  sizes, half freed, in the pools 27.7 to 38.6 (13.3, 18.0 to 18.1), four busy host threads 31.5 to
  34.1 (13.3, 17.9 to 18.0), LoRA adapters of rank 16 unmerged on every projection 30.5 to 39.9
  (15.6, 20.4 to 20.6: 2471 kernels a step, 450 more, whose device time replay keeps), and all four
  together 40.5 to 46.8 against 15.7 and 20.4 to 20.5, 1.6 to 1.8 times the direct step alone.
  The R9700's host was not measured under these loads, nor whether its tensors carry autodiff, which
  adds to each operation's host time.
  Running k steps on the device between reads back is not started.
- The other CubeCL runtimes — Metal has been timed on an Apple M6 (the Apple decision of 2026-10-27
  below) with no test results recorded here, and WebGPU has not been tried; `vulkan` crashes
  lavapipe on any kernel with shared memory, Burn's own included (CubeCL's SPIR-V compiler declares
  shared memory wrongly where a device lacks explicit workgroup layouts), so the Vulkan path tested
  is wgpu's WGSL.
- tract 0.23 on the boards — the board results above ran tract 0.21.
  On x86-64, 0.23.9 returns the same bits as 0.21.17 for the MobileNetV3 and five-head fixtures; its
  aarch64 kernels have not run on a board.
- Burn on a board — missing.
  The binary the boards are to run — the static aarch64-musl `dash` with `--features burn`, Flex
  with its SIMD kernels and threads, tract beside it — passes R0 under qemu's user mode emulating a
  Cortex-A53 (2026-10-24): 258 @ 11.728302 on the recorded input and 13.128326 on `dog.jpg` through
  `dash-image`, every logit within 2.2e-5 of tract in the same binary.
  That checks the aarch64 code paths and the A53's instruction set, not a board.
  The `dash` binary's ROCm and Metal builds compile; neither has run.
- `dash-train predict` answers as PyTorch does (the application's since 2026-11-30, where it gives
  the same answers on the gateway's model) — missing: a run anyone can repeat, on public data.
  On data this repository does not hold, fed the pixels PyTorch's pipeline decoded, all 128125 of
  its top-1 answers are PyTorch's: five heads on each of 25625 frame predictions, which are six
  calibrated models (five trained by `dash-train`, one by PyTorch) on the 4015 frames of two
  evaluation sets and the five `dash-train` models as trained on the smaller set's 307, 6 × 4015 + 5
  × 307 (2026-10-24) — so those models' scores no longer need PyTorch to compute.
  On CUDA with TF32 off, the PyTorch-trained model's 20075 answers on those 4015 frames are
  PyTorch's too; with TF32 on, one is not (2026-10-25).
- `no_std` floor — not built at all; the MCU claim is unproven.
- `dash-train` trains as well as PyTorch did (on the Burn module, and again on the gateway's model
  with the loop the application's) — missing: a comparison anyone can re-run, on public data.
  On data this repository does not hold: `dash-train evaluate` and `calibrate` reproduce a
  PyTorch-trained model's validation report and calibration exactly (2026-10-21); five complete runs
  on Flex fall no more than 3 standard errors of the difference below five PyTorch runs of the same
  recipe, per head on two evaluation sets (2026-10-23); the test is one-sided, so it says dash-train
  is not worse by more than that, not that the two are equal.
  One of those ten cells passes only because the margin includes dash-train's own spread; it follows
  which epoch each run's selection kept.
  Those runs kept only their best epoch, so both trainers ran again keeping every epoch and were
  compared at fixed epochs (2026-10-25): there that cell shows no gap, so the gap came from
  selection.
  The late drift that moved the selection is not selection's: it is there at every fixed epoch,
  where on validation dash-train's `traffic` head turns cautious about `congested` sooner, by about
  four of 74 such frames (2.3 standard errors); the two evaluation sets, with 11 and 16 `congested`
  frames, do not show it.
  Whether it is dash-train's or chance in those five runs is open: dash-train's side was the same
  five runs again, so only PyTorch's side was new, and new dash-train runs would tell.
  A full run on CUDA with TF32 off (2026-10-25) scores inside the range of the five Flex runs, and
  of those and the five PyTorch runs together, on nine of the ten cells, above both on the tenth;
  two runs of its seed in separate processes on that GPU keep the same weights bit for bit through
  the 8 epochs compared.
  On the gateway's model, trained by the application's loop over dash-mag with `cuda` on the RTX
  5070 Ti, TF32 off (2026-12-01, at ca746ab): five new runs, each calibrated and scored the same
  way, hold the same line on all ten cells; the cell that passed on dash-train's own spread passes
  on it again (sd 0.093, as before), its mean 0.038 below PyTorch's against 0.089 before.
- A member saying a part's failure again after a join — no test: it needs the channel lost while a
  part fails.
  The coordinator's checks on the failure's arrangement and item, which keep a stale one from ending
  a job, have tests; if the member's side is wrong, a failure lost with a channel leaves its job
  holding its devices until someone ends it.
- A step said again is known by its part, item, member and the bits of its seconds — so a step that
  ran again on the same member and took the same `f64` of seconds is recorded once, and the ledger's
  one entry for each step attempted misses one.
  Rare, since a step's time is in nanoseconds, not impossible.
  Every restart of a job's runners is a new arrangement number now (step 5b of M-1's rest); exact
  once the arrangement is carried in `Stepped` and in `Change::Step`, both versions being open.
  The same root: a step of an earlier arrangement said late, after the entry of a move (a member
  says again what it kept), is added to the new arrangement's steps to run again (J6) and overstates
  the next move's stop, and so is a step a member kept and says again after the entry that began its
  job's runners again (`Change::Differs`), as at a coordinator's start; dropped once `Step` carries
  its arrangement.
- A job whose runners begin again runs each item without a result again from its first part, steps
  that ran and whose results were lost with the program among them — nothing resumes what the
  runners still alive had (`Pool::resume`, not built, step 5b of M-1's rest); a member started
  without its state directory, holding no runner, begins its jobs' runners again at every join.
- Copies sharing items: a part placed as copies with an edge from or to another part still runs on
  its first copy, through every item (Q1 of the issue on M-1's remaining items); the batch's 2 s and
  8 steps are not checked on the three machines, only on synthetic steps of 20 ms to 1.5 s on one
  CPU.
- M-1's inference job (step 3 of M-1's rest; the designer's answer to Q2 on the issue on M-1's
  remaining items) — built, and measured on the three machines: `machine-list-infer`
  (`examples/machine-list/infer/`, a workspace member not published, so that no `mag-` crate depends
  on `dash-models`), `mag-mar`'s program carrying `resnet18`, ResNet-18's whole forward from
  `dash-models` as one unit, its one weight torchvision's checkpoint as published
  (`resnet18-f37072fd.pth`, read with no model built), a blob by hash; and the recipe's tools:
  Imagenette's images made items as torchvision's transform makes them, the graph, the unit's
  standalone throughput on one device, and the job's throughput from the ledger against the sum of
  the members' standalone rates.
  Held by `tests/pool.rs` on Flex in the workflow: two members, a copy on each, a ResNet-18 drawn
  from a seed over 24 random images, each result `dash-models`' forward of its image alone bit for
  bit and counted once, each copy a quarter of the results at least and the steps run twice a
  quarter at most; ignored by default, the same on the published checkpoint (the Samoyed class 258
  through the pool) and the Samoyed's JPEG within three levels of torchvision's input.
  Of 7 mutants planted by hand (channels reversed, batch statistics, the part atomic, the first pull
  given every item in `mag-mar`'s queue; against the ignored tests, `fc` not renamed and the crop
  one row and one column off) all 7 were caught.
  On one shared CPU (indicative): the unit alone 9.2 items a second at 224 by 224, and 200 images
  through two members on that CPU 18.6.
  On the three machines (2026-12-07; an RTX 5070 Ti, a Radeon 890M, an Apple M6 over a relay; 36000
  synthetic items, the job's blobs staged at each member before the clock, Bayanasar's ruling of
  2026-12-06): 433.7 items a second summed alone, the job 419.4 and 409.3 in two runs, 96.7% and
  94.4% against M-1's 90%; with the fetch inside the clock 115.7, 26.7%, the links 13.1 MB/s to the
  server and 2.8 relayed to the laptop, for items of 0.6 MB.
  Four changes got it there from 22.5%, each measured on the machine it was for: a copy reads ahead
  and sends on threads of its own while it steps, an Apple GPU fed with pauses running at a lower
  clock (its sender bounded to one item, so that a copy whose results cannot go stops); a runner's
  thread at user-initiated service on Apple's systems, where a plain one may run on the efficiency
  cores (an M5's steps 10 ms against 3.9); an outbox of 128 tensors in place of 16, counts over
  Wi-Fi taking up to 290 ms (wire version 2, closed with M-1); and four items read ahead, a
  spinning disk's reads taking 4 to 15 ms against a step of 8.5.
  Not sealed: a copy holds four items' inputs read ahead, with no bound in bytes (items of 100 MB
  hold 400 MB), and reads the first item of each batch as it comes (accepted for M-1 in review).
  Not built: a batch sized by what its member can fetch as well as by its step rate (a copy on a
  slow link holds items the others could run), and a result handed to its outbox named in one pull
  only.
- The pool under Slurm (M-S; Bayanasar's order of 2026-12-04, M-1 first; accepted on 2026-12-17,
  Decisions) — run in Docker on CPU, not in CI: `examples/slurm/`, a Slurm 24.11.5 cluster of a
  controller and four compute nodes, the coordinator a Slurm job of its own on a partition never
  preempted, the members one job array, a lease each, each lease issuing its member a new
  certificate from the pool's authority on the shared storage and writing its start file as it
  starts, and running `mag-mar` in a job step; the door a step of the coordinator's job (`srun
  --jobid --overlap`).
  `run.sh`, 2026-12-07: two jobs submitted at the door and placed against each other; a member's
  lease preempted by a job of a higher partition while it ran a part, its program told by Slurm with
  SIGTERM 0.7 s after that job was submitted and exiting 0 0.06 s after, within its
  give_back_seconds (5 s, the partition's GraceTime 10 s), its leave in the ledger and the rest of
  its part run on another member; 6000 results bit for bit, each in the ledger once; the lease,
  queued again, joining again 147 s after with a new certificate.
  Two things of Slurm's it is built around: a preempted job's steps are sent SIGTERM at once and its
  batch script only after the GraceTime and the controller's next check (25 to 31 s in the batch
  script), and QOS preemption needs the accounting daemon, so it preempts by partition tiers.
  `contend.sh`, 2026-12-16 (the author's plan on the issue on deployment recipes, approved by the
  designer, for Bayanasar's decision of that day that contention is shown under Slurm before M-S is
  accepted): two members whose devices, as the description declares them (24 MiB against parts of 16
  MiB; nothing allocates near either), hold one part each, so a job of two parts wants both. Of
  three jobs, `tally-b` (priority 1) and `tally-c` (2), submitted while `tally-a` ran, were each
  answered that it waits; `tally-a`'s done placed `tally-c`, the later, by J14's order (2 x (60 +
  19.0) against 1 x (60 + 19.9), the waits in seconds rounded to a tenth), and `tally-b` waited on
  until `tally-c`'s done; no record held a squeeze or a stop. Then `holder`, submitted with no
  items, so with no end the pool knows, held both devices running nothing, and `tally-d` (priority
  2) stopped it on arrival (`Move::Stop`, its record's choice), `holder` placed again at `tally-d`'s
  done. 4000 results bit for bit, each in the ledger once. `run.sh` run again on 2026-12-14 (main
  `12e51b98`; exiting 0 0.09 s after its notice) and on 2026-12-16 (0.06 s), every check held.
  A job with no end at the door is one handed no data, which runs nothing: so the squeeze and the
  stop act in a running pool only on a job holding devices idle, and what a stopped service loses
  is priced in `mag-mortar` and run by nothing (a service that runs is M-6's).
  Not built: the members' names from the allocation (a person writes them, as on a list of
  machines), costs measured, GPUs under Slurm (GRES), Kubernetes.
- That a member which refuses a channel or a tensor goes on reading and dropping what the sender
  still sends, for up to `LINGER` (2 s), so that its refusal is not lost with a reset — held by no
  test: a `refuse` that returns right after its close passed every test of the lib and of
  `tests/member.rs` (2026-12-04 UTC, 104 and 70).
  On one machine that is expected: over loopback the refusal is delivered before the reset, and
  Linux keeps the bytes received readable after one.
  Between machines a reset can overtake the refusal, and a refusal no word lifts would then be taken
  as a channel lost and sent again.
  Unproven until recipe 1d, or a test, shows it.
- Recipe 1d, the three machines, ran once, by hand, and is not in CI — missing: a run CI can make,
  which needs a CUDA, a ROCm and an MLX machine.
  The members' start checks came after that run.
- That a member built for a backend chooses its device before anything touches it — held by no test:
  on a machine with one card, a tensor made first fixes device 0, and choosing device 0 after it is
  accepted, so a mutant that makes the start's tensor before the choice passes every test on Flex
  (2026-12-04 UTC).
  Only a machine with two cards shows it: there a member listed with device 1 whose device something
  touched first is refused, device 0 being in use already.
- The regression heads' losses on MLX — not run: no Apple machine was used for these losses.
  They are written over dash-mag's tensor alone, from operations whose MLX side dash-mag's own tests
  hold, and `tests/regression.rs` runs unchanged there; if it fails, the first suspects are MLX's
  `exp` and `logsumexp`, which the binned bounds allow `2K + 16` and `4K + 40` roundings for.
  Not run on ROCm either.
- The application's own training sets, `model.json` files and predictions loading unchanged under
  these readers — not run: they are not this repository's to read.
  Held instead by the formats `dash-train` wrote, which they were written in (its writer's expected
  text, its manifest's rows); if one fails, the first suspects are what the old reader passed over
  and these refuse: a key a head object does not have, `preprocessing` means or stds of another
  length than the channels fed, a list as a class head's label.
  A regression head through `dash --backend burn` on MLX is not run either.
- The face models (BlazeFace, Face Mesh) on Flex through a bound session — not measured: a bound
  session on dash-burn builds an architecture of `dash_models::Model` from the artifact's
  `ModelSpec`, and dash-models has the face models as types of their own (`dash_models::BlazeFace`,
  `dash_models::FaceMesh`), not as such architectures.
  Still to do, a next step of the dash line: `Model` gains them as architectures, built from a
  `ModelSpec` that names them and their raw outputs, and dash-burn's `bound_bench` writes that spec
  for them rather than a class head of 1000; then `cargo run --release -p dash-burn --example
  bound_bench -- <arch> <size> --threads N`. tract times their ONNX exports meanwhile (Sealed
  above).

- BlazeFace and Face Mesh on CUDA and on MLX — not run: the CUDA card was in another's use while
  they were written, and no Apple machine was used.
  They are written over dash-mag's tensor alone, of convolutions, pad, max pooling, comparisons and
  select, and `tests/face.rs` runs unchanged on either, its bound the arithmetic's and not a
  device's; if one fails there, the first suspect is a depthwise convolution summing in another
  order than the bound allows for, which `tests/face.rs` prints per case.
- A new architecture traced through `burn-capture` to ONNX and run by tract, which the application's
  boundary checklist asks before training compute is spent on it — not done for ResNet or the face
  models (BlazeFace, Face Mesh), nor ever for MobileNetV3-Small: an issue of its own, the ONNX
  export issue, after the perspective warp (Bayanasar's decision of 2026-12-04, below).
  Burn 0.22.1 records a forward pass on its capture device, but burn-onnx 0.22's exporter, the only
  lowering of what it records to ONNX, takes a Burn module and lowers a fixed set of operations
  (Burn's module operations, the four arithmetic ones and their scalar forms, pad, sum, reshape,
  slice, concatenation, ReLU, sigmoid, exp, log, square root, tanh, matmul), while a model over
  dash-mag records others (ReLU as a comparison and a select, broadcasting as an expand, average
  pooling as a mean, batch norm from the tensor's own reductions, max pooling as maxima of slices),
  and dash-mag's Burn side has no way to put a model's tensors on a capture device. tract is held
  instead to torch's own export of each ResNet and of the face models' PyTorch port (Sealed above),
  as for MobileNetV3-Small.
- ResNet on MLX — not run: no Apple machine was used for it.
  It is written over dash-mag's tensor alone, its max pooling of pad, slice, reshape, comparisons
  and select, whose MLX side dash-mag's own tests hold; `tests/resnet.rs` runs unchanged there.
## Decisions
- 2026-10-30 Dashmag is two families of crates, `dash-` on one machine and `mag-` across many —
  because the end goal is an algorithm that ignores hardware entirely, and a library for one machine
  is where it starts.
- 2026-11-22 mag is three crates, `mag-by`, `mag-mar` and `mag-mortar`, and the graph file is part
  of `mag-by` behind its `graph` feature, not a fourth crate — because each of the three is linked
  alone by something (a small processor that only speaks the wire form, every working machine, what
  places for a pool: since 2026-11-23 a library, below), and only `mag-by` can give its own types
  serde, so a crate for the files would save nothing.
- 2026-11-22 The graph file is JSON, with a JSON Schema generated from the types, and DOT is written
  from it one way only — because agents write these files and JSON is the format a model's output
  can be constrained to by a schema; it shares CBOR's data model; and DOT's attributes are untyped
  strings, fit for looking at, not for reading back.
- 2026-11-22 A job's graph says where its work may be divided; mag never divides a part — because
  where an algorithm may be cut is its author's knowledge, and dividing it automatically would make
  mag a compiler, which it is not to be.
- 2026-11-22 What is computed from a local-only input is local-only unless a part releases it —
  because a mark on inputs alone would let an embedding, a prediction or an adapter computed from
  private data leave without anyone choosing to send it.
- 2026-11-23 `mag-mortar` is a library, and mag keeps no server of its own: the placement loop runs
  in the control plane of the home system that pools the devices, or, on its own, in the program
  that submits the job (where it runs is superseded by the next entry but one, 2026-11-24); the
  library does no I/O, and hands its host its state as a ledger of what the pool was told, which the
  host saves and replays — because a system that pools devices already has one always-on control
  plane with durable state, and a second server beside it would duplicate it.
  The three crates stay; what changed is what runs `mag-mortar`.
- 2026-11-24 Who may use which compute stays with the home system that links mag, and is not
  published ("the home system that links mag" is superseded by the next entry: it is a host, and
  links nothing of the pool's); mag's placement mechanism is public.
  On the condition that the gap is small and stated: the README says plainly what mag does not cover
  and what a user on their own must write ("What mag covers, and what it leaves to you") — because a
  pool's policy is its owner's, while a user without a home system must still be able to tell what
  runs, what they write, and what will never be mag's.
- 2026-11-24 A host allocates a pool, and the pool places its jobs: a host (a person with a list of
  machines, Slurm on a cluster, or a home system) decides which machines are in the pool and when
  one is taken back, starts the same program on each, and never reads a graph; the pool, one library
  under every host, queues the jobs submitted to it, weighs their priorities and places them against
  each other, run by one of its machines that the host names as coordinator.
  The first recipes are a list of machines, then Slurm; Kubernetes later — because a library whose
  code differs by host is not one library, and placing jobs against each other is what mag is for.
  The division is the one between Slurm and an MPI library.
- 2026-11-24 Members are to be linked through one replaceable interface, first over TCP with TLS
  1.3, both ends authenticated by keys the host gives; over RDMA only after a run shows the link
  limiting, and only where the host says the fabric is trusted — because no one protocol both
  exhausts RDMA and runs over Wi-Fi, and a slow link is first a matter of placement, which already
  keeps large edges off slow links.
- 2026-11-23 The chunked gated delta rule keeps fla's bf16 intermediates for bf16 inputs, and a
  caller who needs results that agree across devices passes f32 — because the bf16 path is fla's to
  the same accuracy, and f32 inputs throughout cost twice the memory.
  It stands with the f32 path's time known (2026-12-22, below): no option keeps f32 intermediates
  for bf16 inputs.
  Measured on 2026-11-22 (UTC) on an RTX 5070 Ti (CUDA 13.3, driver 617.14, `CUBECL_CUDA_TF32=0`)
  and a Radeon AI PRO R9700 (ROCm 7.2.1), Burn 0.22.1 and CubeCL 0.11.1, without fusion or autotune
  (both change which kernels run, and so the low bits this is about).
  Inputs are synthetic and shaped as a trained model's: 16 heads of width 128, 15841 tokens, queries
  and keys normalised by the caller, `g` in f32 and the rest in bf16; keys alike, `beta` 0.901 to
  0.999, `g` in [-0.0201, -1e-4] (`XCHECK_GDA_CORR=1`). "Mean relative" is `mean |a - b|` over
  `mean |b|`.
  - The bf16 output is 1.23e-2 from the f32 computation of the same inputs, mean relative, on both
    cards.
    On the 5070 Ti all six of dash-ops' kernel launches ran on tensor cores, and on the R9700 all
    six on WMMA; in f32, none on either.
  - `g` moved one unit in its last place in 23.6% of its elements moves the bf16 output by 3.41e-3,
    and the f32 output by 7.47e-7.
  - With the same inputs on both cards, the bf16 outputs are 4.91e-3 apart, and 64% of their
    elements differ.
    Computed in f32, they are 8.78e-7 apart; rounded to bf16, 0.10% of elements differ.
  - With independent keys and `beta` 0.01 to 0.99, none of this shows: the cards' bf16 outputs
    differ in 0.02% of elements.
  - fla 0.5.2 under torch 2.13 on the 5070 Ti, run by a script kept outside this repository on the
    same inputs (`XCHECK_SAVE_INPUTS` writes them): its bf16 output is 1.26e-2 from its own "f32",
    and `g` moved as above moves its bf16 output by 4.8e-3.
    Its "f32" output moves by 6.2e-4, about 800 times dash-ops' f32.
    Likely because Triton's `tl.dot` defaults to TF32; not checked.
  - Memory, from dash-ops' `gated_delta_chunk_bench` (16384 tokens as one sequence, forward and
    backward): the CUDA memory pool grows by 911 MiB with bf16 inputs and 1807 MiB with f32 inputs
    throughout. f32 intermediates under bf16 inputs were not measured.
  - Time, measured on 2026-12-22 by the same benchmark with `one` on the 5070 Ti, with no other
    compute on it and the host busy (`cuda` alone, Burn 0.22.1, driver 617.14), as the kernels'
    summed device time under nsys, the median of 20 calls after 3, two runs in turn: forward and
    backward 7.39 and 7.07 ms with bf16 inputs, 23.83 and 24.70 ms with f32 (3.2 to 3.5 times);
    forward alone 2.17 and 2.17 ms against 7.31 and 7.32 (3.4 times).
    An option for f32 intermediates under bf16 inputs would run the same f32 kernels, so it would
    cost that time and save at most the caller's f32 copies of the inputs; read from the code, not
    measured. A caller has the same result today by passing f32.

  The mechanism is likely the delta rule's correction, `U - W S`, a difference of near-equal terms
  when keys are alike and `beta` is near 1, whose bf16 operands' rounding it amplifies; not
  isolated. dash-mag's `examples/xcheck.rs` reproduces every figure here but fla's and the memory:
  `run` with `XCHECK_DTYPE=bf16` or `f32r` and the `gda` case prints the kernel launches and the
  effect of moving `g`, and `compare` (with `bf16` to round both runs first) gives the rest.
- 2026-11-13 The quantized linear takes GPTQ's symmetric 4-bit layout as stored, with the zero fixed
  at 8 and `qzeros` checked rather than read — because the published checkpoint stores 8 (not GPTQ
  v1's 7) with no format key, so a reader that assumed v1 would put every weight one scale step low,
  and a check refuses a file in another convention instead of reading it wrong.
  Its scales and biases on MLX take `x`'s dtype — because with bf16 the scales' rounding is the same
  kind and size of error as the Burn side's prefill path rounding `W` to bf16, and exact f32 scales
  made prefill take 2.9 to 4.3 times as long (512 and 2048 rows of `5120 → 17408` and `17408 →
  5120`, Apple M6, MLX 0.32.4, 2026-11-14).
- 2026-09-04 On NVIDIA silicon TensorRT is the speed tier and IREE the portability tier — because
  IREE's kernels run at 8-9% of SM compute against TensorRT's 63% on the same GPU, and closing that
  needs hand-written tuning specs per shape.
- 2026-10-13 Commits carry a GitHub noreply address and merges are fast-forward only — because a
  forge-made merge commit publishes the merging account's address, which a pull-request check cannot
  see.
- 2026-10-13 zune-jpeg is built without SIMD — so the host and every board decode through the same
  scalar code.
- 2026-10-20 Models are defined, trained and run in Rust on Burn; Python, torch.export, iree-turbine
  and IREE retire; ONNX and int8 tflite become exits written from Rust for TensorRT and the Edge TPU
  compiler — because one definition that both trains and runs has no format crossing to prove equal,
  and every board result so far had to be proven across one.
  The torch.export-on-a-board item is retired with it, not pending.
- 2026-10-20 A Burn model's weights are stored as safetensors in PyTorch's convention (PyTorch's
  parameter names and layouts) — because such a file is also a PyTorch `state_dict` that any tool
  reads, and Burn's own record format stopped loading across 0.21 to 0.22.
- 2026-10-20 tract moves from 0.21 to 0.23 — because tract 0.21.11 to 0.21.19 pin `half` to exactly
  2.4.1 while Burn 0.22 needs 2.7.1 or later; one lockfile cannot hold both, and cargo's only other
  answer was to fall back to tract 0.21.10.
- 2026-10-20 TF32 is turned off for comparisons by a patched cubecl-cuda (`patches/cubecl-cuda`, one
  hunk, opt-in through `CUBECL_CUDA_TF32=0`), not by widening tolerances for it — because every
  agreement recorded here is per logit at f32 precision, and TF32 rounds each matmul input to 10
  mantissa bits.
  Upstream has the request (https://github.com/tracel-ai/burn/issues/6140); the patch goes when a
  Burn release has a setting.

- 2026-10-21 Training runs on Flex, the CPU device, until a GPU is free — because a full run takes
  about 95 minutes on ten cores, and the one other GPU in reach, an RDNA2 card under WSL2, has no
  ROCm: AMD's WSL support starts at RDNA3.
- 2026-10-24 `dash-models` names no Flex features; `dash-burn` and `dash-train` turn on its SIMD
  kernels and threads — because the crate that defines the model stays device-agnostic, and which
  kernels run is decided where the device is chosen.
- 2026-10-25 Training operations Burn lacks live in `dash-ops` and `dash-lora`, which depend on Burn
  alone — because they extend Burn's backends and share this workspace's Burn pin, its patched
  cubecl-cuda and its way of holding results to recorded references, while nothing else here depends
  on them, so they can move out or upstream unchanged.
  (dash-lora removed 2026-11-20, below.)
- 2026-10-25 `fusion` and `autotune` are opt-in features — because they change which kernels every
  Burn crate in a build runs, and with autotune the kernel depends on timing, so results stop
  repeating bit for bit between runs; the agreements and the determinism recorded here are made
  without them.
- 2026-10-26 Dashmag is a general machine-learning library in Rust on Burn, not an inference
  framework for one model family — because what it holds is general (architectures, training
  modules, operations, runtimes, exits), and with Burn it is to serve Rust as PyTorch serves Python;
  the model it was first built for uses it and does not define it.
- 2026-10-26 An operation enters the library for its whole family, not shaped to the model that
  asked for it: attention for the masks models train with, a causal convolution of any small width —
  because a library grows by its own logic (one convention across operations, a reference for each,
  kernels on every CubeCL backend), and a requesting model is one test case among others.
- 2026-10-26 A kernel holds what it asks of the device (units per cube, shared memory, a plane
  width, the tensor cores' instructions, 64-bit integers, its dtypes) against the device's
  properties before it launches, and a device that falls short runs the operation's reference —
  because one CubeCL source compiles for every runtime while devices differ in what they offer, and
  the reference is what every device has.
- 2026-10-27 Dashmag's scope is the compute layer applications build on, and inference.
  The compute layer is operations in forward, backward and decoding-step forms with a kernel per
  backend, layers (LoRA), autodiff utilities (activation checkpointing) and the modules training
  uses (losses, optimisers, learning-rate schedules), each built for a family of models
  (transformers for language, convolutional networks), never shaped to one, held to its reference
  and benchmarked one operation at a time at its workload's shapes.
  Inference runs trained models, whole models among them (`dash-models` and the runtimes), and
  whole-model inference is one forward call, tensors in and tensors out.
  The application writes the rest on top of these: modules, training code and stacks of layers
  shaped to its one model, its training loop, its training algorithms and their objectives (PPO,
  GRPO and their kind), the orchestration of a backward pass taken in segments, the generation loop
  that calls the model step by step, samples, keeps each sequence's state and decides when to stop,
  the scheduler around that loop, and its task harness.
  `dash-train` keeps its loss, optimiser and schedule and what is general in its calibration and
  metrics; its training loop, data and cache handling, `predict` and command line move to the
  application that uses them — because those are the application's own and change with it, and there
  are too many training algorithms for a library to hold, while operations generalise; the library's
  part is that its operations support such uses (states and their gradients, attention against a
  key-value cache, the gated delta rule's recurrent step, and later sampling on the device) and run
  fast.
- 2026-10-27 Attention's backward sums the query gradient over the key blocks in a fixed order by
  default, and with f32 atomics only when asked (`AttentionOptions::deterministic` set to `false`,
  as flash-attn's `deterministic` the other way round), so that by default its every output repeats
  bit for bit — because the 2026-10-25 decision makes what does not repeat opt-in, and the atomic
  sum, FlashAttention-2's five products to the fixed order's seven, buys a quarter of the backward's
  time (5.16 ms against 6.70 at 6144 causal tokens on an RTX 5070 Ti) at the cost of the query
  gradient's last bits.
- 2026-10-27 On Apple machines dashmag's operations run on MLX for now, through a `dash-mlx` crate
  that shares `dash-ops`' contract and tests, while the Burn side keeps Metal and ROCm as targets
  beside CUDA — because on an Apple M6, Burn's bf16 matmul on Metal reaches 3.5 TFLOPS against MLX's
  18.6, and a training step's time is mostly matmul: CubeCL's MSL multiplies on the 8x8 simdgroup
  matrices, which peak near 5.1 TFLOPS there, while MLX runs its matmuls on the GPU's neural
  accelerators through Metal 4's tensor operations, which CubeCL does not reach yet
  (https://github.com/tracel-ai/cubecl/issues/1952).
  This replaces what the closing of https://github.com/bayanasar/dashmag/issues/12 said, that the
  MLX counterparts would live in the application and dashmag would not run on Metal.
- 2026-10-28 PEFT's file format lives in `dash-peft`, which depends on no tensor library;
  `dash-lora` re-exports it, and each backend's LoRA layer implements its `AdapterLayer` — because
  one implementation of a byte-for-byte format, with the checks applying an adapter makes, serves
  Burn and MLX alike, and the contract crate stays free of I/O
  (https://github.com/bayanasar/dashmag/issues/13).
  (dash-mag's layer re-exports it now; dash-lora removed 2026-11-20.
  No longer holds: see 2026-11-24.)
- 2026-10-31 One gateway, `dash-mag`, is the crate an application names: above `dash-ops` and
  `dash-mlx`, the side chosen at compile time, so that its model and algorithm are one source, and,
  as the `mag-` crates are built, the way in to them (it does not reach `mag-by` yet) — because
  sharing the contract and the tests made the operations agree but left an application with two
  tensor types and two ways to a gradient, and so with two trainers.
  It is one crate above both rather than a change to `dash-ops` (whose operations are Burn's backend
  extensions, which would bring Burn to macOS) or MLX as a member of Burn's `Dispatch` (which would
  put Burn's tape over MLX's own).
  Gradients have one form, `vjp(f, primals, cotangents)`, which is what both sides' conformance
  adapters already compute.
- 2026-11-01 On CUDA the gateway refuses the first tensor on a device that would run f32 matmuls in
  TF32, unless `CUBECL_CUDA_TF32=1` says that is wanted — because Cargo applies the cubecl-cuda
  patch only in this workspace, so an application would otherwise get f32 results far past the
  gate's bounds with nothing to say so.
  It asks the device what the matmul kernels ask, so it also catches a patch Cargo did not use.
  It goes when Burn has the setting and the patch goes.
- 2026-11-01 On MLX the gateway's `rms_norm` and `Rope` are MLX's `fast` functions, not the f32 form
  and tables Burn's side runs — because an application moved onto the gateway must keep the numbers
  it had under MLX, and the sides already differ by low bits the gate bounds.
  It moved the gate's gradients against the recording from 4.58e-6 to within 5.58e-6 in f32 and from
  1.15e-2 to within 1.21e-2 in bf16, under the same bounds.
- 2026-11-14 On RDNA4 attention's forward is a kernel of its own, written for the 16x16x16 products'
  register layout and taken only where the device shows that layout, rather than the m16n8k16
  kernels ported or one kernel for both layouts — because in RDNA4's layout the accumulator holds
  what B holds, so the transposed products (`S^T = K Q^T`, `O^T += V^T P^T`) keep the probabilities
  in registers from one to the next with a lane per query, and the softmax and its rescaling need
  one shuffle; in m16n8k16's layout the same holds of A and the untransposed products.
  A layout read from the device, not assumed from the runtime's name, keeps RDNA3, whose layout
  differs, on the reference.
- 2026-11-15 On RDNA4 the chunked delta rule's forward is three kernels of their own, every product
  formed as `Y^T = Z^T X^T` with both operands staged along the inner dimension, the keys and `U`
  written transposed by the prep kernel and the state kept transposed by the state passing — because
  in RDNA4's layout both operands are eight consecutive elements along the inner dimension in one
  lane, and the card has no `ldmatrix` with transposition: a product over a chunk's tokens reads its
  token-major operands as one 16-byte vector per fragment only if they are stored with the tokens
  along the rows, which costs one transposition in the kernel that writes each, where gathering per
  fragment would cost eight reads; and the accumulator then holds eight consecutive columns of a row
  of `Y`, written as one vector and used as the next product's operand as it stands (`P` in `P V'`).
  They keep the tensor-core kernels' intermediates in the input dtype, not f32, so that one set of
  bounds holds both sets and their errors can be compared to CUDA's, which they match to three
  digits.
- 2026-11-16 On RDNA4 attention's backward is two kernels of its own, the forward's transposed
  products run once a lane per query (the query gradient) and once a lane per key (the key and value
  gradients, with the query and output-gradient tiles staged by rows and transposed), the default's
  sums only — because in RDNA4's layout the accumulator of a transposed product is the next
  product's B operand, so a lane per row keeps `P` and `dS` in registers from one product to the
  next, as the forward keeps `P`; and the summing of `dQ` with atomics and the split of key blocks
  between cubes are speed options of the CUDA kernels, whose results the fixed-order kernels give
  within their bounds, which a first version for this card can leave out.
- 2026-11-16 On RDNA4 the chunked delta rule's backward forms each transpose it needs of a product
  (`P^T`, `dP^T`, `dA^T`, `W^T`, `U` by rows) as a second product with the operands' roles swapped,
  or has the kernel that writes an operand write it both ways, rather than transposing an
  accumulator through shared memory — because in RDNA4's layout an accumulator holds eight
  consecutive columns of one row, the operand of a next product over those columns as it stands but
  not of one over its rows; the swapped product reads operands already staged, where a transposition
  costs a pass through shared memory and a barrier.
  The column sums the gate's gradient needs are the row sums of the transposed products, added in a
  fixed order as the row sums are.
- 2026-11-16 Where two forms of a kernel must give the same bits and run a loop one unrolled and one
  not, the step whose rounding a compiler may fuse is written out as fused operations, and a product
  that starts the sum is rounded on its own — because NVRTC fuses a multiplication into the next
  addition only where both meet in straight-line code (measured on CUDA: the keys' gradient differed
  between the two forms until that step was written out, and `dh0` changed once the decayed gradient
  was rounded on its own; whether HIP does the same was not checked, the R9700 launching only one
  form), so the same sums in the same order gave other bits once a loop around barriers stopped
  being unrolled, which HIP needs to compile the kernel in under a second rather than 73-84 s.
- 2026-11-17 On RDNA4 attention's forward at `D` 256 splits each 16 queries' head dimension between
  two waves, the scores' halves added through shared memory in the order of the waves, rather than
  holding each query whole in one lane — because a lane's query (64 registers) and output
  accumulator (128) left too few of its 256 for the products: 211 spilled, and with four groups and
  the tiles read behind branches the forward took 1.59 to 1.63 times as long as split: 1.999, 7.424
  and 27.608 ms a launch at T 2048, 4096 and 8192 against 1.224, 4.673 and 16.929 (device time,
  medians of three runs taken in turn, 2026-11-17 UTC, the card idle, host load averages 2.66-2.99).
  At `D` 128 and below each wave keeps its queries whole: there two waves a group took 1.45 to 1.48
  times as long, 2.919-2.963 and 11.004-11.051 ms at T 4096 and 8192 against 2.004 and 7.564 (16 or
  32 keys a step; device time, medians of three runs taken in turn, 2026-11-17 UTC, the card idle,
  the host load not logged).
- 2026-11-20 The quantized linear's backward gives `x` and the bias their gradients, the weight
  frozen, through a reference that dequantizes `W` to f32 on every device rather than a kernel —
  because LoRA over a quantized base needs the gradient through `x` to reach the adapters below a
  layer, the definition is a plain product in f32, and a kernel reading the packed weight transposed
  waits on a measurement saying the backward's time matters.
  On MLX the gateway at first still refused the call inside `vjp`, rather than take MLX's own
  quantized matmul backward unchecked; the entry below takes it where it holds.
- 2026-11-20 LoRA's layer is `dash-mag`'s alone: `dash-lora` is removed, its PEFT recordings and the
  tests on them moved to dash-mag, its format tests to dash-peft, and its checkpointing test and
  memory example to dash-ops with a local projection — because an application names only dash-mag,
  whose layer is written once over `dash_ops::lowrank` on Burn and dash-mlx's product on MLX, and a
  second layer of the same arithmetic for Burn's modules had no user left and would drift.
  Lost with it: LoRA dropout (dash-mag refuses an adapter that asks for it), choosing an adapter
  across a Burn module tree by walking it (dash-mag's `lora::set_adapter` chooses across the layers
  an application lists, and refuses a name none of them holds, as dash-lora did), and LoRA on Burn's
  wgpu, Vulkan and Metal runtimes, which dash-mag does not build for. dash-lora's checks that a bf16
  batch gives each sequence's bits and that a folded update rounds away moved to dash-mag's
  `tests/lora.rs`. dash-mlx's layer went once the MLX side passed `tests/lora_peft.rs` (2026-11-20
  UTC), and LoRA dropout on MLX with it.
- 2026-11-20 Two AdamW stay: `dash-train`'s, a Burn optimiser over modules with beta1 set by the
  one-cycle schedule each step, and `dash-mag`'s, over the gateway's tensors by name — because the
  convolutional family trains on Burn's modules (`dash-models`, through `dash-train`), which
  dash-mag cannot hold, while the language family trains through dash-mag on both sides.
  Each is held to `torch.optim.AdamW` on its own: dash-train's over all 1875 steps of a recorded
  schedule, dash-mag's over three steps on PEFT's recordings and alone on torch's gradients.
  One goes when one family's models move to the other's module system.
  (No longer holds: see 2026-11-25.)
- 2026-11-20 On MLX the quantized linear's backward for `x` is MLX's own from 4 rows of a matrix,
  and below them in bf16 and f16 dash-mlx's own in f32 through `custom_vjp`, which the gateway takes
  only inside `vjp` — because MLX's matrix path rounds what the forward's does and no more, which
  the contract's Backward allows as its forward section does (the scales and `W` to `x`'s dtype
  before the products, written into the contract the same day), while its vector path, from 1024
  outputs on, rounds the parts of a split sum to `x`'s dtype and adds them in it, which it does not;
  and `custom_vjp` costs every call a little (at one row in bf16 on the M6, 0.0014–0.0035 ms against
  5120 x 17408 and 17408 x 5120, 0.3–0.8%), which decoding need not pay.
- 2026-11-21 `Rope` takes the family transformers' models use: the features paired as halves or as
  neighbours, and the frequencies as transformers' `default`, `linear`, `dynamic`, `yarn` and
  `llama3` compute them, each held to transformers' own on recorded inputs — because an operation
  enters for its family (2026-10-26), and these are what Llama 3, Qwen with YaRN, GPT-J-style and
  long-context models rotate with.
  `dynamic` takes its frequencies for the length the `Rope` holds, where transformers grows them
  with the longest position it has seen: a `Rope` built for the sequence's length rotates as
  transformers does at that length.
  `longrope` (per-dimension factors switched by length) and `proportional` are not taken yet.
  On MLX the default rotation stays MLX's own `fast` one (2026-11-01); the rest rotate from the
  gateway's tables on both sides.
- 2026-11-24 PEFT's file format is dash-mag's `peft` module, and `dash-peft` is removed — because
  the reason for a crate of its own (2026-10-28) was two LoRA layers reading PEFT's files through
  it, dash-lora's on Burn and dash-mlx's on MLX, and both were removed on 2026-11-20, leaving
  dash-mag its only dependant.
  The module names no `Tensor` and neither side, which is what lets both sides share it and what
  would let it be split out again; `dash_mag::lora` re-exports the same names, so an application's
  paths do not change.
  Lost: reading PEFT's files without linking Burn or MLX, which no user did.
  `dash-peft` was never published.
- 2026-11-25 Training has one stack, dash-mag's: every training module is written once over
  `dash_mag::Tensor`, the convolutional family's model is to be rewritten over it, and `dash-train`
  is dissolved in stages, each its own pull request begun only after the one before is accepted —
  stage 1 moves the modules that need no new operation (`OneCycleLR`, the multi-head loss, macro-F1,
  calibration) and keeps one AdamW and one clipping, dash-mag's, held to the torch recordings that
  held `dash-train`'s; `conv2d` and batch norm come next.
  Because two stacks meant two AdamW and two clippings, a choice of stack for every new training
  module, and no way to MLX or to the `mag-` crates for the convolutional family, whose modules were
  written on Burn's types rather than the gateway's.
  Bayanasar approved the design on 2026-11-25.
  What is lost: `dash-train`'s Burn `Optimizer`, which an application training a Burn `Module`
  directly could have used; the training loop itself goes to the application, as the 2026-10-27
  Decision on dashmag's scope puts training loops there.
- 2026-11-30 The Burn module and `dash-train` are removed: a model is a Rust type over
  `dash_mag::Tensor` for every family (`dash-models`), `dash-burn` runs it on dash-mag's device, one
  a build, and the loop, command line, cache and `predict` are the application's — the fifth stage
  of the 2026-11-25 Decision, which supersedes the 2026-11-20 "Two AdamW stay": one AdamW and one
  clipping, dash-mag's, are left.
  Because once the loop ran on dash-mag's modules nothing in the workspace used the Burn module but
  the tests holding the new model to it, and its figures (the logits' bits on Flex, the training
  step's gradients within 77.659 and 87.878 roundings on two AVX-512 CPUs and 57.522 on an AVX2 one)
  were recorded before it went.
  The fourth stage's loop inside dashmag was a temporary exception to the 2026-10-27 scope, ended
  here.
  Stages 3, 4 and 5 are reviewed together, not one after another (Bayanasar, 2026-11-30).
  What is lost: on Flex, speed and memory, the largest loss and the one a board will feel first: one
  frame takes 1.20 to 1.50 times the Burn module's time at 1, 2 and 4 threads, the gateway's model
  the faster only at 20 (the third stage's line); a training step at a batch of 128 takes 2.11 to
  2.16 times the Burn module's, an inference pass at that batch 0.817 to 0.841 s against 0.289 to
  0.295 s, and the process's peak resident memory is 4.24 GB against 3.26 GB (the fourth stage's
  line); none of it is taken apart yet.
  Also: a GPU build of `dash` or `dash-burn` has no CPU fallback beside its card; Burn's Metal
  device in `dash-burn`, MLX taking its place on macOS; a Burn `Module` as a model source.
- 2026-12-03 Within a pool a blob's level only rises, as a member's trust only falls: the
  coordinator keeps the highest level each hash was kept at, rebuilt from its ledgers, and refuses a
  submission that gives one a lower level — because the store keeps blobs by hash alone, and without
  it a later job could name an earlier job's `owner` data, or a result computed from it, at
  `outside`, and the guard would give it to an outside member (the review of the mag-mar milestone).
- 2026-12-03 Ledger version 3 stays open until M-1 is accepted or the crates are published,
  whichever comes first, and the records still to come (a part that failed, the blobs a lowered
  member held, `Pool::resume`, a tensor's submission) go into it — Bayanasar's ruling, on the
  proposal in the review of the mag-mar milestone: no reader outside this repository has read a
  version 3 ledger, and closing it now would cost a version 4 within weeks.
  It narrows his earlier "version 3, one change of format".
- 2026-12-03 A ledger's `written_by` names the loop, `mag_mortar::VERSION` = the crate's version +
  `+loop.N`, N raised by any change to a record the loop makes — because a coordinator replays a
  ledger of its own `written_by` and refuses one whose records differ, and the workspace's version
  does not change when the loop's decisions do (the review of the mag-mar milestone).
- 2026-12-03 An item is handed in, and a result written out, at the door as a safetensors file of
  one tensor; in the store and on a link a tensor is its bytes alone, kept by their hash, with each
  input's dtype and shape recorded beside its items (`InputItems`, ledger version 3) and a result's
  in its `Change::Result` — Bayanasar's choice, of three put to him: mag.md section 7 says the blobs
  are safetensors, but a file whose header length varies would make a blob's size differ from the
  input's `bytes`, which a fetch checks and `ItemsHeld` relies on; at the door the files are a
  standard any tool reads, and a part reads an item in the shape it was handed in, where raw bytes
  gave it one dimension.
  A weight stays its bytes alone, named by its hash in the graph.
- 2026-12-03 Replaying a decoding step from a device graph is a switch the application sets,
  `StepOptions::replay` on `dash_mag::step::Stepper`, off by default, and without it the stepper is
  the call to the step — because Bayanasar ruled that some machines' CPUs cannot keep up and need a
  flag (「有的機器cpu不行需要有flag」, https://github.com/bayanasar/dashmag/issues/67), and because replay
  changes what a step means in ways the library cannot check: a host value the step reads is frozen
  at the recording, weights are read by their buffers, a tensor the step keeps is written over by
  every replay, and nothing else may use the device while a step records.
  The measured gain is no reason to turn it on unasked: it is 1.7 to 3.3 times on the R9700's 4-core
  host and 1.2 to 3.0 on a fast one (Not sealed), at the cost of the first step's recording and, at
  32 rows, 1.5 GiB of memory held.
  It sits on the stepper, not on a model's decode call, since dash-mag has no generation loop: the
  loop is the application's, and the stepper is what it calls each step.
  The state is a `State` that knows the replay it came from, so that handing it back costs nothing
  and anything else is copied in: without that, a view of a returned tensor could not be told from
  the tensor itself.
- 2026-12-04 A refusal on a job's channel carries the submission of the job's work it was judged by,
  and the sender takes it as final only if that is its own submission and no word from the
  coordinator could lift it — because a member told of a new submission later than the sender judges
  the sender's tensor by the old graph, and a final refusal it made then would fail a part of the
  new submission that is right.
  The rest of the word, `until_told` and the failure it ends in, is the designer's rule (his review
  of the sender's hold on a tensor).
- 2026-12-04 Each arrangement of a job's work is numbered by the place in the ledger of the entry
  that last changed where the job's parts are (`Work::arrangement`, from `Pool::arranged`), each
  tensor says the number its sender's runner runs under (`Tensor::arrangement`), and a member judges
  a tensor for a part by the number it is told: its own is taken into that arrangement's mailbox, an
  earlier one is counted at once and dropped, a later one is refused until told; a result is not
  judged by it, being its item's result whichever runner made it.
  A refusal says how many tensors were taken on the channel before the one refused
  (`Refused::taken`) — the designer's rule (the arrangement-number issue), because on the wire a
  tensor a restarted runner upstream sends anew and one sent again after a lost count were the same
  word: a member told a change late had its old runner take what the next runner needed, and a timer
  could not make that right, since spares kept 2 s for a next runner turned that leak into a job
  that hangs whenever a member is told later than that, when the network is already slow.
  The ledger's place needs no record of its own and is the same from a coordinator that took up the
  ledger, as a submission's number is its submit's place; wire version 2 stays open, so the fields
  need no version 3, and the ledger is unchanged.
  Two of what the READMEs say of it are held by tests of `tests/member.rs` since 2026-12-07, each
  failing with the mutant that passed every test before: a real receiver refusing a tensor for good
  says the three it took before it, one counted and two held ahead (`taken` made 0), and a member
  told another arrangement counts on the same channel what the one before held ahead, no item
  reached (`Runners::update` not closing the mailboxes it removes).
- 2026-12-04 An outbox holds at most 64 MiB of tensors besides 16 of them, a larger tensor alone,
  and no start file sets the bound yet — the designer's rule (his review of the sender's hold on a
  tensor), because activations over dash-mag will be tens of MiB, and a runner has an outbox for
  each member it sends to.
- 2026-12-04 The losses of heads that output continuous values are dash-mag's training modules,
  `loss::regression` beside the multi-head cross-entropy, their options and bins plain data in
  dash-contract's `regression` as `clip`'s are; a head with no target in a batch has no loss
  (`None`) and `mean_over_heads` leaves it out, as the cross-entropy leaves out a head whose targets
  are all masked; a bin stands for its centre by default, as the application asking for these losses
  wants, or for its lower edge, which L2CS-Net's and Hopenet's published training code take (`4 i -
  180`, `3 i - 99`), so that both are instances and nothing is fixed to either; a target outside the
  edges falls in the nearer end bin — because `dash-train` is removed (2026-11-30) and every
  training module is written once over `dash_mag::Tensor` (2026-11-25), because a binned head's
  description in `model.json`, the change that follows, uses the same `Bins`, and because Bayanasar
  chose on 2026-12-04 that the dash line does these losses and then the description of heads of
  continuous values in the training set, `model.json` and the predictions.
- 2026-12-04 A head says its kind in `heads`: its name for a class head, as before, or an object
  with `kind` (`regression`, `binned_regression`), `dim`, `units`, names or none, and a binned
  head's `bins`, the binned loss's `Bins` (dash-core now depends on dash-contract, which depends on
  nothing, and `ModelSpec`, `OutputSpec` and `ArtifactMeta` are no longer `Eq`, as bins are f64);
  the training set's and the predictions' formats, `dash-train`'s until 2026-11-30, are dash-core's:
  a class label by its name or index, written by its name as the old files are; a head of values'
  label and answer a list of `dim` numbers; a binned head's answer its expectation, its logits in a
  `logits` key that only a model with a binned head writes; every number in the fewest digits that
  read back to its bits, read with `serde_json`'s `float_roundtrip`, as the default parser can be a
  unit in the last place off; a gray model fed Pillow's luma before the resize, replicated to three
  channels on request — because a description of class heads alone is then written exactly as before
  and read by every reader of one, a class model's predictions stay byte for byte what they were,
  and a binned head is described by the very data its loss is configured with; because the
  application asking for heads of values needs them in the three schemas dashmag owns; and because
  Bayanasar chose on 2026-12-04 that this follows the regression losses.
- 2026-12-04, decided by Bayanasar: dash-core depends on dash-contract for `Bins`, so that training
  and `model.json` share one bin definition, and dash-contract is published before dash-core's next
  release — because dash-core is on crates.io and dash-contract is not yet, and the other way,
  keeping `Bins` out of dash-core's types, would describe a binned head with a second definition of
  its bins.
- 2026-12-04 A unit is one `dash-mag` operation or module, generic over its family, never a model;
  `linear`, `relu` and `add` first — because a unit over an MLP block would put the layers on one
  device, the opposite of what recipe 1d shows; a block can come as a unit of its own when a recipe
  needs one part to save the transfers between layers (the designer's ruling on recipe 1d).
- 2026-12-04 A member built for a backend offers at most one device, of that backend, and runs on
  it: it chooses it by its index before anything touches it, makes one tensor as it starts, and
  refuses to start otherwise; a build without a backend offers what is listed — because dash-mag
  runs one process on one device, so a second card is a second member, and a device of another
  backend would run its parts on the build's backend while the pool placed them by that device's
  tolerances and memory (the designer's ruling on recipe 1d).
- 2026-12-04 The memory an offer lists is the host's allocation, capped by the backend's figure for
  the card, never measured as free at start — because the host allocates the pool, and what is free
  at one moment records other processes' use, not a decision (the designer's ruling on recipe 1d).
- 2026-12-04 Recipe 1d's bound is the count per operation carried through the layers, `γ(in + 2)`
  for `linear` with its inputs' errors carried by `|W|`, kept in `examples/`, the recipe's check;
  taken from dash-contract if it gains a bound for a matmul — because dash-contract has none, and
  one per layer would still have to carry the inputs' errors.
  It catches wrong arithmetic, not TF32: how a member is started keeps TF32 out, on CUDA
  `CUBECL_CUDA_TF32` unset refusing a card that would use it, `0` keeping f32 products IEEE and `1`
  running them in TF32, which a member listed with `f32` must not be started with and nothing checks
  yet, and on MLX `MLX_ENABLE_TF32=0`, which nothing checks either (the designer's ruling on recipe
  1d, corrected there for `1`).
- 2026-12-04 dash-image's perspective warp follows OpenCV 4's fixed point, not OpenCV 5's float32:
  positions in 1/32 of a pixel from one float64 computation in OpenCV's order, then 15-bit integer
  weights — because after the position it is integer arithmetic and the position's float64 is
  IEEE's, which Rust neither fuses nor reorders, so every platform gives the same bytes; OpenCV 5's
  own output depends on its SIMD width, its vector body computing positions with fused multiply-adds
  and its scalar tail without; the request described OpenCV's bilinear as fixed point, which is
  OpenCV 4's, the 4.x line pip installs as `opencv-python`; and OpenCV 5 is held to a bound instead.
  The axis-aligned path is chosen by the matrix, not by the caller, and computes each position by
  the same operations, so it cannot give other bytes; a source is narrower and shorter than 32767
  pixels, as OpenCV keeps positions in 16 bits.

- 2026-12-04, decided by Bayanasar: tracing ResNet through `burn-capture` to ONNX, one of the
  acceptance checks of the request for ResNet, is split out into an issue of its own after the
  perspective warp, and ResNet is held to tract on torch's own export, as MobileNetV3-Small is —
  because no lowering of dash-mag's models to ONNX exists: burn-onnx 0.22's exporter does not lower
  the operations they record and dash-mag cannot put a model on a capture device, so the export is
  dashmag's to write (a capture hook in dash-mag, burn-ir lowered to ONNX, the protobuf written),
  larger than ResNet itself (Not sealed above).
- 2026-12-04 ResNet-18, 34 and 50 are one type, `dash_models::ResNet`, of three depths, with
  torchvision's parameter paths and its `fc` as `heads.0` of any number of heads on the pooled
  feature, as MobileNetV3-Small's heads are on its neck; its max pooling is made of the gateway's
  pad, slice, reshape, comparisons and select, in `dash-models`, not an operation of dash-mag's on
  both sides, because a maximum is exact and so the same on every side, and each window keeping its
  first greatest value in row-major order sends the gradient where torch's backward sends it, all of
  it to the first of tied maxima, but on a window at the edge whose every input is -inf; its initial
  weights are torch's layer defaults, not the Kaiming normal draw torchvision's constructor makes
  after them, because a normal draw needs a logarithm and a cosine whose bits are not the same on
  every platform, and `dash_mag::random` draws in integer and IEEE f64 arithmetic alone.
  Batch norm, the linear layer, pooling and the walk over a model's tensors moved to
  `dash_models::layers`, shared by both models; MobileNetV3-Small's logits on Flex are the same
  bits.
- 2026-12-04 The face models' weights and reference are Zak Murez's PyTorch port of MediaPipe's
  TFLite models (https://github.com/zmurez/MediaPipePyTorch at
  65f2549ba35cd61dfd29f402f6c21882a32fabb1), its `blazeface.pth`, `blazefaceback.pth` and
  `blazeface_landmark.pth`, loaded under the port's own names — because MediaPipe's models are
  Apache-2.0 and the port is licensed as they are, so both may be redistributed and used; it holds
  the detector and the landmark model of one family of blocks; torch runs it in f32 and in f64 and
  exports it to ONNX for tract, where TFLite itself would need a runtime and a converter outside
  torch; and dash-models' PyTorch reader reads its files directly, legacy ones included.
  Its weights are not Matthijs Hollemans' earlier port of the front detector (every tensor differs,
  and every value of this port's two detectors is a float16 value, as from MediaPipe's float16
  files), which is why the commit is pinned.
  MediaPipe's iris model is not taken: its one PyTorch port
  (https://github.com/cedriclmenard/irislandmarks.pytorch, Apache-2.0) marks its own depthwise
  padding as possibly wrong, and recording from it would hold dashmag to a reference nobody has
  checked against the TFLite model.
- 2026-12-04 The face models give raw tensors: the detector the port's forward pass, regressions and
  score logits by anchor, and the mesh the port's network without the division by 192 and the
  sigmoid its forward pass ends with — because MediaPipe's graph runs those outside the TFLite model
  as it decodes the detector's boxes, and what an application does with them (anchors, suppression,
  crops, mapping points back, thresholds) is the application's, as the request scoped it.
  The inputs are recorded in [0, 1], the port's pipeline, and in [-1, 1], MediaPipe's graphs of
  mid-2020 (TfLiteConverterCalculator's default `zero_center`), because the two disagree and which
  range the weights were trained on is not settled here; the model takes either.
- 2026-12-04 The face models' bound is twice torch's own f32 rounding, measured against the port run
  in f64 over every value of every case, and the same expression on every device — because then the
  record sets it, not a figure taken on the machine under test, and a bound taken from this CPU's
  own differences would be a measurement relabelled as a bound.
- 2026-12-04 BlazeFace refuses an input whose sides are not multiples of 16 (front) or 32 (back),
  rather than reproduce the port's padding there — because on any other side a layer of stride 2
  meets an odd side, where TFLite's `SAME` padding (one zero each side of a 3 x 3 map) and the
  port's fixed padding (two after) part ways: the port's back model at 48 x 48 gives the same 2 x 2
  last map and 42 anchors as `SAME` does, with other values.
  The port is the reference, but reproducing it there would only trade agreement with TFLite for
  agreement with the port on sizes neither model was trained at, and the port's own residual blocks
  fail on most of those sides.
- 2026-12-07 dash-mag's small allocations stay: shedding the two sources where every operation
  passes saves allocations, not time.
  A throwaway build, not kept, returned `Arm::shape` as an inline array (`SmallVec<[usize; 6]>`;
  Burn's own `Shape` is one) and used it in place of `Tensor::shape`'s `Vec` in `aligned`,
  `broadcast_to`, `rank` and `size`, and passed `aligned` and `broadcast_shapes` the operation
  itself, formatted only for a refusal.
  A frame of MobileNetV3-Small on Flex at one thread then made 11,923 allocations at 224 x 224
  against 14,720, and 11,959 at 64 x 64 against 14,768, 19% fewer (`cargo test --release -p
  dash-burn --test allocations -- --nocapture`, x86-64, Rust 1.97.1).
  Its time did not move past the spread between runs: on an AMD Ryzen AI 9 HX 370 natively on Linux
  (`RAYON_NUM_THREADS=1 cargo run --release -p dash-models --example frame_bench --
  mobilenet_v3_small 224`, and `64`, Rust 1.100.1, four rounds alternating the two builds, each the
  median of 100 frames after 10 of warm-up), 9.13 to 9.56 ms at 224 x 224 before and 8.98 to 9.52
  after, 1.63 to 1.70 ms at 64 x 64 before and 1.63 to 1.65 after.
  So about 2,800 allocations a frame are worth less than that spread, under 0.6 ms at 224 x 224 (the
  runs after span 0.54 ms, the two builds together 0.58).
  The rest (shapes the models' own code asks for, handles cloned with their layouts) were not tried.
  Pro rata, not measured, the 11,900 left would cost at most about four times that bound, 2.5 ms;
  only a build that sheds them would say whether they cost anything.
- 2026-12-11 M-1 is accepted — Bayanasar's acceptance, given on the table of its items as they
  stand on main after the copies' pull request (the issue on M-1's acceptance): the three machines
  ran recipe 1d and M-1's inference job once each, the job's 4125 results bit for bit and each
  counted once, its throughput 96.7% and 94.4% of the sum of the members' rates alone against
  M-1's 90% (Sealed).
  It stands on his rulings of 2026-12-08, confirmed on 2026-12-10: the loop's decisions are
  accepted on CI; "not interrupted" is waived, a program started again ending its job where it
  stood, and `Pool::resume` is not built; the ROCm machine's device in those runs, a Radeon 890M
  and not the R9700, counts; and the fetch rate is built, its evidence on loopback and its figures
  on the measured links worked, not run (Not sealed).
  J14's bound is the designer's, which he left to the designer on 2026-12-10 (Not sealed);
  preempting a running job for a waiting one is planned with M-6.
  A job handed its items whose copies leave out a device another job holds is tested on its pool
  given as data, not run on the machines.
  With it ledger version 3 and wire version 2 close as they are (the entry of 2026-12-03 on
  ledger version 3): a record added after it is ledger version 4, a word added on a link wire
  version 3, each with its behaviour.
- 2026-12-16 A starved job stops a running job with no end on arrival, and a job placed by no stop
  has no floor before it may be stopped — Bayanasar's choice, 「1 立即吧」, of the three the
  designer put to him on `mag-mortar`'s loop 13: keep what it built, give every holder a floor, or
  another factor. So nothing in the code changed. The bar's factor (`STOP_BAR`, 2) and the floor
  of a job a stop placed (`STOP_FLOOR_TIMES`, 20) were not ruled on apart: they stand as built,
  the designer's proposal.
- 2026-12-17 M-S is accepted — Bayanasar's acceptance, 「接受 M-S」, given on the table of its items
  as they stand on main `cadf51ee` (the issue on deployment recipes), with the designer's reading
  of it. Two jobs submitted at the door were placed against each other by the pool under Slurm:
  in `contend.sh`, `tally-b` and `tally-c` both waited for the same two devices, and the later
  was placed first by J14's order. A member preempted by Slurm exited 0, 0.09 s and 0.06 s after
  its notice, within its `give_back_seconds` (5 s) (Not sealed, the pool under Slurm). Beyond the
  accept list: a stop on arrival in a running pool, of a job that runs nothing.
  The evidence is runs made by hand on one machine, on 2026-12-14 and 2026-12-16, on main
  `12e51b98` and `96ed6ff6` (whose crates are those of `34bef64a`); the recipe is not in CI. The
  costs written in its descriptions are 20 to 1,000 times those measured, which decides nothing
  in these runs.
  Accepted without being shown under Slurm: a squeeze (it needs a part in copies whose copies
  share the items); a stopped service that was running, a job with no end at the door being one
  handed no data (M-6); costs measured; the members' names from the allocation; GPUs (GRES); the
  recipe in CI.
- 2026-12-20 M-6 is accepted — Bayanasar's acceptance, 「驗收」 to the designer (the issue on M-6) and
  「都好，報吧」 to the two questions put to him that day, whether M-6 is accepted and whether the stalls
  are reported upstream: one decision said twice, on M-6 as it stands on main `4deb24a5` after
  M-6.4's pull request, with the designer's review of it. M-6.1 to M-6.4 divided a chain over
  members and measured it, ran a service with its asks, shared a device, fetched a move's weights
  ahead and copied parts, and trained a job with state divided across the CUDA card and the Mac (Not
  sealed, a job with state divided across members).
  Accepted with the list put to him: the three limits of a job with state, each to be looked at
  again when a state can be moved: it is never placed from waiting beside another job's part, it is
  not taken off for its need while it runs, and a coordinator begun again ends it. The step time's
  prediction missed by 3.2 times, in three parts: the Mac's part explained since and not yet
  remedied, the crossings' the stated estimate, the card's with no cause named. A crossing priced at
  a stated 1 ms where the link took about 10. The bound at step 100 holding only because the two
  backends differ that much, the division shown right by step 1's gaps, the card against itself at 0
  and the bit-for-bit test on one backend. J3 and J5 run on the R9700, not the integrated GPU. And
  the stalls' queue wait reported upstream that day, not fixed.
  With it ledger version 4 and wire version 3 close as they are (Bayan, 2026-12-18), and the graph
  file's version 3 with them, since both carry a graph: a record added after it is ledger version
  5, a word added on a link wire version 4, a word added to a graph its version 4, each with its
  behaviour.
- 2027-01-01 M-2 is accepted — by Bayanasar's answers to the three questions its acceptance was put
  to them with, put down that day on M-2.4's pull request, on M-2 as it stands on main `c77dcde8`.
  Asked then whether M-2 is accepted with the two bounds below and the three versions closed, they
  answered 「確認」. M-2.1 to M-2.4 made the decoder, the rollout-and-learn example, mag's loop of
  rollouts and a learner, and ran it over an RTX 5070 Ti, an R9700 and an Apple M5 (Not sealed,
  M-2's runs).
  Item 4, the pool's throughput against its devices' alone, asks 81% in place of 90%:
  「那把標準降低到81％好了。」 Run A made 81.37% and run B 81.02%, so the bar stands where the runs
  are, and a run that varies a little may fall under it. The other way the item had, a gap measured
  with its mechanism named, is not what it was accepted by. No change modelled so far reaches 90%
  with a copy beside the learner.
  Item 3's bound, set from the first measurement: for each pair of a rollout's device and the
  learner's, in each run, the gaps of a token's log-probability are at most 0.015 in the mean and
  0.20 at the 99th percentile, 「3 按你的建議可以」. The largest in runs A, B and C are 0.0096 and
  0.130.
  The mends of dash that M-2 needed went in with it, in one pull request: 「dash 的修正這次一起合」
  (2026-12-29), and 「2 可以」 when asked again.
  `rollout-learn report` judges by both bounds. With M-2 ledger version 5, wire version 4 and the
  graph file's version 4 close as they are: what is added after is the next version of each.
## Open
- While a job waits, `Pool::wants` says no device, and not what stops it, when no kind it tries
  gains at every place its device's id could sort at, even grown to the memory of every waiting part
  (2026-12-04): past that memory what stops a kind is not its memory, and the host is not told what
  it is.
  The issue on `Pool::wants` asked it to name what stops it there; that is not built.
- Depthwise convolution's backward on Flex took 1.35 s of `dash-train`'s 3.0 s training step,
  against 0.13 s for its forward (2026-10-21, the Burn module, batch 128 on 10 cores; `cargo run
  --release -p dash-ops --example depthwise_backward`, `dash-train`'s until 2026-11-30): Flex has a
  depthwise path for the forward only. `dash-train` is gone; the step on main is the gateway's
  model's, 5.73 to 5.83 s idle on 2026-11-30, 2.11 to 2.16 times the Burn module's (the fourth
  stage, above). Depthwise backward is no longer its largest share: 0.54 s of a `vjp` of 5.10 s on
  2026-12-14, where batch norm's backward is 2.23 s (the fourth stage, above).
  The input gradient goes through its transposed convolution, a GEMM per image and channel with an
  inner dimension of 1; the weight gradient through Burn's generic grouped path, a serial loop over
  every channel.
  A depthwise backward in Flex was written and measured outside the repository (2026-12-08), under
  another job's load, so no figure of it is recorded; the step's gain was not told apart from the
  run-to-run spread. The owner decided on 2026-12-09 that it is not posted upstream; the patch is
  not kept in the repository.
- One frame's time of MobileNetV3-Small on Flex at a board's thread count, four to six cores, the
  gateway's model against the Burn module, carried to the fourth stage and owed by the fifth, which
  removed the module: on the AMD Ryzen 9 9900X the Burn module is the faster at 1, 2 and 4 threads
  and the gateway's model only at 20 (Sealed, the third stage), and a review on a 2-thread Xeon
  found the gateway's model about twice as slow there, so the fourth stage's check of the training
  step's time does not start from the gateway's model being the faster.
  `cargo run --release -p dash-models --example frame_bench`, with `RAYON_NUM_THREADS` set to the
  board's cores, takes the model's; the Burn module's side is gone with it (902b5a6 has both).
  Not yet run on a board or at 6 threads.
- Next on Burn: Flex on an aarch64 board (it passes on an emulated Cortex-A53).
  Trained PyTorch weights come in through `dash-import` (checkpoint to `model.safetensors`, strict),
  and `tests/recorded.rs` holds an imported model to logits its old framework recorded.
  Image preprocessing is already one crate, `dash-image`, for training and inference to share; the
  workspace is on edition 2024 and asks for Rust 1.95 or later, which Burn 0.22 needs.
- IREE stays until Burn covers its targets, then is archived; tract stays only as an independent
  check over the exported ONNX.
- Each unfused operation costs 30-40 us of host-side scheduling on WSL2: three threads hand work
  along in batches of 32 and sleep while idle (`examples/dispatch_bench.rs`).
  A decoding step pays it per kernel unless it is replayed (`dash_mag::step`, which reaches CubeCL's
  graphs through Burn 0.22.1's backends); a replayed step still copies each attention cache twice
  inside the graph, once by `put_along_axis_owned`, which cannot write in place while the stepper
  holds the cache, and once writing the result back, which keeping the stepper's hold out of the
  step would save.
- With fusion, a view of a step's state (a transposed square matrix) goes unseen by `Stepper`, since
  fusion gives a view an identity of its own and `can_mut` does not see the shared buffer: returned
  by the step as the next state it is written back wrongly, and kept by the caller from a replayed
  state the next replay changes it without refusing.
  A rule of replay with fusion, in the module's documentation, and refused nowhere.
- `dash_mag::ops::low_rank` passes bf16 factors through on Burn, where dash-ops' `low_rank` panics
  on them, rather than refusing them (found by `decode_bench`).
- Burn's bf16 matmul stays 14-33% behind cuBLAS with autotune because cubecl-cuda's default LLVM
  backend drops asynchronous copies and TMA.
  Its NVRTC backend (`cubecl/cuda-cpp`) reaches the TMA kernels, but one candidate for
  [6144x3584]x[3584x1024] fails at launch inside autotune and the product is never written,
  silently; not enabled (`examples/matmul_bench.rs`).
  Reported upstream (https://github.com/tracel-ai/burn/issues/6234), with fixes proposed for both of
  its causes (https://github.com/tracel-ai/cubek/pull/961,
  https://github.com/tracel-ai/cubecl/pull/1935); with them applied to local copies of cubek and
  cubecl, the C++ backend with autotune comes within 1% and 8% of cuBLAS on the MLP products and 23%
  behind on the output head, whose 1200 rows make 10 tiles that the traversal's groups of four do
  not divide.
  Those figures wait for a release that carries the fixes; until then the backend stays off.
  Without autotune Burn always runs one strategy, at 6.3 TFLOPS on [6144x3584]x[3584x1024], and
  offers no setting to pick another: training wants `autotune`.
- The chunked gated delta rule runs on the tensor cores for heads of 32, 64 and 128 in bf16 and f16,
  1.01 times fla's device time (1.03 over packed sequences) since its backward moves fewer bytes,
  against 1.07 and 1.10 for the kernels before in the same rounds (2026-10-28).
  What is left is not isolated: the first kernel inverts `I + A` in f32 on CUDA cores where fla
  merges blocks on tensor cores (0.33 ms against 0.20 in fla's three kernels), and the backward's
  kernel for all but the WY part holds 68.5 KiB of shared memory, one cube per multiprocessor (0.55
  ms against fla's 0.40), while fla runs the queries' and keys' l2 normalisation in kernels of their
  own (0.30 ms) that these fold in; no change has been switched on and off to measure what any of
  that costs.
  Heads of 256 still run f32 kernels, three times fla's time.
  Attention's forward with heads of 256 takes 1.27 times FlashAttention's; it runs 128-query blocks
  where FlashAttention runs 64, and at that width what this costs has not been measured on an idle
  card.
  With heads of 64, blocks of 64 queries take 0.82 to 0.90 times the time of blocks of 128 for every
  mask, measured by switching (2026-10-28), and bring the forward level with FlashAttention's.
  Its backward takes 1.25 times FlashAttention's by default and 0.96 with atomics: the difference
  between the two, measured by switching, comes from summing the query gradient in a fixed order,
  whose own kernel recomputes the scores and their gradient.
  FlashAttention-3 orders its atomic additions with semaphores for a deterministic backward near the
  atomic one's speed; that is not started here.
- Upstream, found running on runtimes other than CUDA: cubecl-wgpu registers no plane operations on
  a CPU device (lavapipe), so `logprob`'s pass takes its reference there although its kernel runs
  correctly when forced; WGSL spells no infinity, which CubeCL's WGSL compiler emits for
  `f32::NEG_INFINITY`; Burn 0.22's matmul over an inner dimension of one asks CubeCL's CPU runtime
  for more shared memory than it has, which the references avoid by multiplying such products out.
- Sampling trails FlashInfer's fused samplers with the temperature alone and with top-p alone at
  batch 8 (Not sealed).
  Both launch one block of 1024 units a row there, so the gap is in a row's work, and where that
  time goes has not been profiled.
  The Gumbel pass has cost three logarithms and two divisions a token since it stopped using
  CubeCL's `log1p`, and a form with two logarithms and one division is known.
  On flat logits, top-p's cut sends the kernel to its radix passes.
- Publish dash-contract before dash-core's next release: dash-core depends on it for a binned head's
  `Bins` (Decision 2026-12-04).
- Iris points for the face models: Face Mesh's 468 points have none.
  MediaPipe's iris model is a network of its own on 64 x 64 eye crops (Apache-2.0); taking it needs
  a reference checked against its TFLite model first (Decisions, 2026-12-04).
  Not started.
- BlazeFace and Face Mesh as `dash_models::Model` architectures, named in `ARCHITECTURES` and chosen
  by a `ModelSpec`'s `arch`, with a description of their two raw outputs, so that `dash-burn` can
  load them from an artifact and bind them: they are types of their own here, `BlazeFace` and
  `FaceMesh`, outside `Model`, so `dash-burn` can do neither yet.
  Not started.
