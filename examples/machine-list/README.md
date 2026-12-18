# A list of machines

The smallest host a mag pool can have: you. There is no scheduler and no queue in front of the
pool. You write down which machines are in it, and you start the program on each, by hand or
over ssh, as `mpirun` runs from a hostfile. The target is one job's graph run across three
unequal machines: one with a CUDA card, one with a ROCm card, and a Mac with MLX.

What runs today is the first step, planning. You write the pool file, and `mag plan` shows where
the pool would place a graph on it, and why. The program each machine runs (`mag-mar`) starts,
joins the pool at the coordinator, which records the join in the pool's ledger, and gives its
machine back on SIGTERM; and at the coordinator's door you submit a job to the running pool,
which places it and writes it to the ledger, and take a device back by need, which the pool
chooses and its member gives back. A coordinator killed and started again takes up its ledger,
and the members join it again. The parts placed on each member run there, one item a step, and
their results come back to the coordinator, which writes them out at the door. Three containers
on CPU run three jobs so, one machine taken back while they run (below): two of the units built
into `mag-mar`, `split` and `sum`, and a small MLP of `linear` and `relu`, the units over
`dash-mag` a member built for a backend carries, here Flex. And three machines, one with a CUDA
card, one with a ROCm card and a Mac with MLX, run a small MLP with each of its layers pinned to
one of the three, the Mac taken back while it runs (below). M-1's inference job, ResNet-18 in a
copy on each of the three machines, the copies sharing the job's images, runs in a program of its
own over `mag-mar`'s library (below), at 96.7% of the sum of the three machines' own rates.

## The files

- [`pool.json`](pool.json): the pool, written by hand. It has three machines, named by role
  (`workstation`, `server`, `laptop`), five devices and no costs. The format is `mag-by`'s
  [pool file](../../crates/mag-by/schemas/mag-pool.schema.json).
- The graph is the workspace's example,
  [`crates/mag-by/graphs/example.json`](../../crates/mag-by/graphs/example.json): a labelling job
  whose frames are kept at `owner`, a two-block model that may be divided, a classifier pinned to
  CUDA, and a count that alone is released.
- [`plan.txt`](plan.txt): what `mag plan` prints for the two. A test in `mag-mortar` and the CI
  check that the command still prints it.
- [`infer/`](infer): `machine-list-infer`, the program of the inference job, `mag-mar`'s program
  carrying ResNet-18's forward as a unit, and its tools (below).

## Running it

From the repository's root, with Rust:

    cargo run --locked -q -p mag-mortar --features files --example mag -- plan \
        examples/machine-list/pool.json crates/mag-by/graphs/example.json

or in Docker, on CPU, with nothing else installed:

    docker build -f examples/machine-list/Dockerfile -t mag-machine-list .
    docker run --rm mag-machine-list

Both print [`plan.txt`](plan.txt) and exit 0. Exit status 3 means the job would wait, and the
plan says what removed every place for it.

One container is enough for this step. Only the machine that coordinates plans, and the other
two would have nothing to run. Three containers come with the member program, when there is
something to start on each.

## Reading the plan

    decode  on server/1
    b0      on laptop/0, with chain model
    b1      on laptop/0, with chain model
    head    on workstation/0
    count   on server/1

- Each group is counted only on the devices it may go on, 2 × 3 × 1 × 2 + 1 = 13 candidates, all
  listed; the rest are under "Kept off a device, and why", with the first reason why.
- `decode` and `count` ask for the reference's bits (`exact`). Only the CPUs are offered as
  `exact` here, so they run there. `decode` is marked atomic: it feeds the model's first block, so
  copies of it could not share the frames, and the loop would place it on one device whatever its
  mark.
- `head` is pinned to CUDA, so it runs on the workstation's card.
- The model's two blocks stay together, on the laptop. That is a tie, not a judgement: no cost
  is written, so every cost is the same guess, the laptop and the server score the same, and the
  first device in name order wins. The plan says so with its band, ±100%. Time your units and
  write the costs, and the blocks go where the costs say.
- Everything is `owner`, so the guard on kept data removes nothing. A rented machine would be
  written with `"trust": "outside"`, as in the workspace's
  [example pool](../../crates/mag-by/pools/example.json), and its plan shows the guard.

## What you fill in for your own machines

No host fills in the pool file here, so every field is yours to find out. For each machine, write
a member. For each device on it that you give the pool, write an offer.

| field | what it is | how you find it |
|---|---|---|
| member `name` | a name for the machine, used in every device's name, in the plan and in the machine's certificate | a DNS name in lower case: letters `a` to `z`, digits and `-`, in labels joined by `.`, the last not all digits; the pool file refuses any other. A role (`workstation`) keeps your hostnames out of files you share. |
| member `trust` | how far you trust the machine: `owner`, `site` or `outside`. Data kept at a level never goes to a machine trusted less. | yours. Your own machines are `owner`. A machine on your site that is not yours is `site`. A rented one is `outside`. |
| member `give_back_seconds` | how soon the machine gives its devices back when you take it back | yours: how long you will wait. The member program holds to it: on SIGTERM it exits 0 within it, whatever the other machines do. |
| offer `device` | the member and an index, one per device | number each machine's devices from 0. Here the card is 0 and the CPU is 1, as a plan may have them. A member program built for a backend runs on one device of it, so a pool you run lists one device a member: a machine's second card, or its CPU beside its card, is a member of its own (Three machines, below). |
| offer `backend` | `cuda`, `rocm`, `mlx` or `flex` (the CPU) | the build of dash you run on that device |
| offer `memory_bytes` | the memory the device gives the pool: what is free of anything else holding it, in bytes | for a card, its total less what other programs keep (`nvidia-smi --query-gpu=memory.total,memory.used --format=csv`, `rocm-smi --showmeminfo vram`). On a Mac the GPU and the CPU share one memory (`sysctl -n hw.memsize` gives the total), so give the pool only what you can spare. A Mac's member offers MLX alone: a member runs on one device, and `flex` does not build on macOS. |
| offer `tolerances` | the numerics classes the device's measured bounds meet: `exact` (the reference's bits), `f32`, `bf16`, `int8` | dash's tests on that device, for the operations your parts use. Write `exact` only where you have seen the reference's bits. No command reports this yet: measuring it is the member program's, and not built. |
| offer `dtypes` | the element types the device computes in | those your build of dash runs on it, for the dtypes your graph's edges carry |
| offer `costs` | seconds per step of each unit on the device, each with a `band` and `estimate` | time one step of each unit yourself, at the batch the memory allows, after a warm-up and on an idle device. `band` is how far a later measurement may fall from it, relative. A cost you leave out is taken as the slowest any other device measured for that unit, or 1 s, and flagged as an estimate with a band of 100%. This file leaves all of them out, because the example's units are sketches with no code to time. |
| `at`, `jobs`, `formats` | the pool's time, the jobs it holds, the file versions it reads | copy them from [`pool.json`](pool.json): `0.0`, none, and the list as it is. A pool a coordinator writes out fills them itself. |

A graph names no machine, so nothing in it changes with your machines, except a `pin` that names
a member.

## Next

- The pool's certificate authority, and a certificate for each member. You make them once, on
  the machine you keep the pool from, from the repository's root:

      cargo run --locked -q -p mag-mar --features issue --example certs -- \
          new pool-certs workstation server laptop

  This runs today. It writes `authority.pem` and `authority.key` into `pool-certs`, and for each
  member `MEMBER.pem` and `MEMBER.key`, and prints each member's certificate serial. Keep
  `authority.key` where you run this, and give it to no member. Copy each member's two files to
  that machine, the key readable only by the user the program runs as (`chmod 600`): a member
  refuses a key file its group or others can read, write or run. For a machine you add later, or
  one that comes back after you took it out, run the same with `add` in place of `new`: the
  same authority signs a new certificate, and the pool needs no other word of it.

  The members' certificates last 365 days, unless you give `--days N` before the directory, and
  the authority ten years. A pool that outlives a member's certificate loses that member: it
  cannot start on the certificate, and the other members refuse every new channel to it or from
  it as not the pool's, though channels open when it ended carry on until they close. Before
  then, issue that member a new certificate from the same authority,

      cargo run --locked -q -p mag-mar --features issue --example certs -- \
          add pool-certs server

  copy its two new files over the old on that machine, and start its program again. The other
  members need nothing new, since they trust the authority and not one certificate. When the
  authority itself ends, make a new pool with `new`. `certs help` says the same.
- A start file for each of the three members, named by `MAG_START`: the member, where it
  answers the others (`listen`, such as `0.0.0.0:7340`; leave it out for a machine behind
  address translation, which only dials), the pool, the authority's certificate (the text of
  `authority.pem`), its peers and their addresses, which member coordinates, the ledger, the
  door, the idle time, and the paths of the member's certificate and key, as `mag-by`'s
  [start file](../../crates/mag-by/starts/example.json) has them. The coordinator needs a
  `listen` address, and every other member's start file gives it as the coordinator's address,
  since every member dials it. The door is a path on the coordinator's machine, such as
  `door.sock`, at most 101 bytes long on Linux and 97 on macOS, since a Unix socket's path is
  short; a relative one counts its own bytes, and is taken from the directory you start the
  program in.
- The member program on each machine, from the repository's root:

      MAG_START=server.json cargo run --release -q -p mag-mar

  This runs today, as far as it goes. The coordinator begins the ledger at the start file's
  `ledger`, or takes up the one there (below). Each other member reads its start file, binds its
  `listen` address, dials the coordinator until it answers, waiting 250 ms and then twice as long
  each time, up to 2 s, and joins; it says `joined the pool` once the coordinator has the join in
  its ledger. The coordinator records one entry
  in the ledger for each device the member offers, from the offers its start file's pool gives
  for it, so write an offer for each device there: a member with none is recorded nowhere.
  `kill -TERM` on a member ends it with status 0 within its `give_back_seconds`, once the
  coordinator has written its leave to the ledger. A machine you did not list in the
  coordinator's start file, issued a certificate later with `certs add`, joins too, and is
  recorded at `outside` whatever its own start file says. The ledger is one JSON object per line,
  as `mag-by`'s [ledger schema](../../crates/mag-by/schemas/mag-ledger.schema.json) has it.
- The door, on the coordinator's machine. With the three members running, ask the pool with
  the coordinator's start file, from the repository's root, where you started the coordinator:

      MAG_START=workstation.json cargo run --release -q -p mag-mar -- door status
      MAG_START=workstation.json cargo run --release -q -p mag-mar -- door submit \
          crates/mag-by/graphs/example.json
      MAG_START=workstation.json cargo run --release -q -p mag-mar -- door end label-frames
      MAG_START=workstation.json cargo run --release -q -p mag-mar -- door take-back '{}' 10

  This runs today, as far as it goes: the pool places the job and writes it to its ledger, and
  nothing runs on any machine. Each command prints the coordinator's answer as JSON, and a line
  for you on standard error. Run by hand on one machine, the three members on loopback, the
  pool file above in each start file:
  - `status` says `3 members, 5 devices, 0 jobs; wants no device; would give back no member`,
    and prints the pool as one virtual device: the three members at `owner`, and the devices as
    their start files offer them, in name order: `laptop/0` (MLX), `server/0` (ROCm), `server/1`
    (CPU), `workstation/0` (CUDA) and `workstation/1` (CPU). Its `asks` are what the pool asks
    of you: `wants`, the kind of device it most wants while a job waits, and `gives_back`, the
    members that have held no part for the coordinator's start file's `idle_seconds`, never the
    coordinator. You poll it and decide; the pool never calls you.
  - `submit` says `` `label-frames` is placed `` and exits 0, once the job is in the ledger. It
    prints the loop's record: the 13 candidates listed, with their scores, and in `kept_off` each
    part's devices it may not go on, with the first reason why. Then the
    job's arrangement: the parts where [`plan.txt`](plan.txt) puts them, `decode` and `count` on
    `server/1`, the model's blocks on `laptop/0` and `head` on `workstation/0`. A job that waits
    exits 3. With `--stamp stamp.json` after the graph, the stamp file holds your stamp, such as
    `{"by": "you", "priority_ceiling": 1}`.
  - `status` then says `1 jobs`, and shows `label-frames` with that arrangement, at priority 2,
    having waited 0 s.
  - `end label-frames` ends it, in the ledger before it answers, and `status` shows no job again.
    Ending it a second time is refused, with exit 4: the pool holds no job of that name.
  - The same graph with each of the model's two blocks at 20 GiB (`memory_bytes`
    21474836480), named `label-large`, waits, with exit 3: the chain's 40 GiB fits no device.
    `status` then says `wants a device {"memory_bytes":42949672960,"trust":"owner",
    "tolerances":["bf16"],"dtypes":["bf16"]}`: a device with 40 GiB for the chain, of a member
    trusted at `owner`, since the frames are kept there, meeting `bf16` and computing in it.
  - With `idle_seconds` 10 in the coordinator's start file, `status` 10 s after the members
    joined says `would give back server, laptop`, longest idle first; with `label-frames`
    placed on every member, `would give back no member`; and 10 s after it ended, `laptop,
    server`, equal in time and so in name order.
  - With no coordinator running, each command fails at once with exit 5.

  Taking a device back by need, also run by hand on one machine with the three members on
  loopback, before any job:
  - `take-back '{}' 10` asks for any device within 10 s. The laptop gives a device back within
    2 s, the server within 30 and the coordinator within 5, and the coordinator's own devices
    come last, so the pool gives up `laptop/0`: it writes its leave to the ledger, tells the
    laptop, which offers it no longer, and says `laptop/0 is given back`, exit 0. The laptop,
    its only device gone, says it stays a member until its lease ends; `kill -TERM` still ends
    it.
  - `take-back '{}' 1` is refused, with exit 4: `the devices of the kind asked for (server/0,
    server/1, workstation/0, workstation/1) are each of a member that takes longer than the
    deadline to give a device back`. A kind no device is, such as
    `'{"backend":"cuda","memory_bytes":68719476736}'`, is refused as `no device in the pool is
    of the kind asked for`. Nothing refused is written.
  - With `label-frames` then submitted and placed (in this run, under loop 8, `decode` in copies
    on `server/1` and `workstation/1`, the blocks on `server/0`, `head` on `workstation/0`,
    `count` on `server/1`), `take-back '{"backend":"flex"}' 60` asks for a CPU. Of the two, the
    coordinator's comes last, so the pool gives up `server/1`, and the loop places the job
    again: `decode`'s one copy and `count` on `workstation/1`. `status` then says `3 members, 3
    devices, 1 jobs`. Since loop 9 `decode` is placed on one CPU, not in copies; after the
    take-back it would go on `workstation/1` all the same, the one CPU left that is `exact`
    (reasoned from the tolerance, not run again under loop 9).

  The door answers once the member says it gave the device back, or at the deadline, when the
  device is yours whatever the member says. Taking a machine back by name is not the door's:
  send its program SIGTERM.
- Stopping the coordinator, and starting it again. The ledger is the pool's state, and the
  coordinator takes up the ledger it finds at its start file's `ledger`. Of the same version of
  `mag-mortar`, it replays it, each record checked against the one logged, and goes on writing
  it; a ledger that does not replay is refused, exit 2, and left as it is. Written by another
  version, it is kept beside its place as `ledger.jsonl.1`, and a new ledger begins that follows
  it, with the jobs it held submitted again. A last line a crash cut short is dropped. Those three
  are held by `mag-mar`'s tests. While no coordinator runs, the members run on and dial it again,
  and each door command fails at once with exit 5. Run by hand on one machine, the three members on loopback, with `label-frames`
  placed:
  - `kill -KILL` on the coordinator. `status` fails at once with exit 5, `no coordinator
    answers at the door`. The server and the laptop each say `the control channel ended ...; it
    runs on, and dials the coordinator again`, dial again 0.25 s later, and, refused, wait 0.5,
    1 and 2 s before the next dials.
  - The coordinator started again, the same start file and the same command. It says `takes up
    the ledger ledger.jsonl, which this version wrote: its 4 entries replayed, each record as
    logged, and appended to`, and `awaits` the laptop for 5 s and the server for 30 s. Each
    joins again (`` `server` joined again with 2 devices, at trust owner: 2 held already, 0
    joined, 0 left ``), and says `joined the pool`. Nothing is written to the ledger, and
    `status` prints what it printed before the kill, `label-frames` where it was.
  - `kill -TERM` on the server, the laptop and then the coordinator: each exits 0, and the
    ledger holds the five devices' leaves. `kill -TERM` is how you stop the coordinator for
    good: it writes its own devices' leave. Killed, it writes nothing more, and the next one
    awaits its members.

  The coordinator waits for a member no longer than its grace: a member that has not joined
  again within its `give_back_seconds`, and at least 5 s, from when the coordinator took up the
  ledger or found its channel gone, has its devices' leave written then (held by the tests).

  Starting the coordinator on another machine, with the ledger copied to its start file's place
  and the other members' start files giving its address, is what you do when the coordinator's
  machine is gone; that has not been tried yet.
- Three containers on CPU (below).
- Three machines with CUDA, ROCm and MLX (below).
- The inference job's throughput on the three machines (below).

## Three containers on CPU

One machine of the list per container, on one Docker network, each running `mag-mar` from one
image ([`Dockerfile.member`](Dockerfile.member)), built with `flex`: it carries the units over
tensors, `linear`, `relu` and `add`, on dash-mag's Flex, besides `split` and `sum`. From the
repository's root:

    examples/machine-list/three-containers.sh [DIR]

It needs Docker, bash and python3, builds the image, makes the pool's certificates with `certs`
in the image, and writes in DIR (a new directory under `/tmp` by default) a start file for each
machine, a CPU device each (`flex`), and three graphs, each with no pin, and two more for step 4
([`three-containers.py`](three-containers.py) writes them and makes every check):

- `tally-a` and `tally-b`, each `split` then `sum` over 3000 items of 64 KiB, each a safetensors
  file of one `F32` tensor;
- `mlp`, a small MLP: `split`, then three layers of `linear` (32 to 16, 16 to 16, 16 to 4), the
  first two each followed by `relu`, then `sum`, over 3000 items of 64 `F32`. Its six weights,
  each layer's `W` and `b`, are random from a seed, each a safetensors file of one tensor, handed
  in at the door with `--weight`. Its weights and items are small integers, so every product and
  sum along the way is an integer below 2^24, which f32 holds exactly whatever the order of
  adding: its results are worked out in Python bit for bit, as the sums are.

The pool file in the start files gives each machine's costs as if timed: the laptop splits
fastest, the server sums fastest, the workstation between. The server is held to a tenth of a CPU
(`SERVER_CPUS`), since a part that takes microseconds an item on a fast machine has sent every
result before it can be taken back. Then:

1. It submits `tally-a` with its items at the coordinator's door, and `tally-b` and `mlp` while
   `tally-a` runs. A job the pool has no device for now waits, and is placed when one is.
2. Once a tally job has a tenth of its results in, it sends SIGTERM to the member running its
   `sum`, if that is not the coordinator.
3. It waits for the three jobs to be done, writes their results out with `door result`, each a
   safetensors file of one tensor named `sum`, checks each against the result worked out in
   Python, bit for bit, and checks the ledger: one result for each part and item, the three jobs
   done, the member taken back's leave, and no step it ran after it.
4. A fourth machine, `rented`, joins, listed at `outside` and the fastest at `split` and `sum`.
   It submits two more graphs:
   - `release`, `split` over 200 items of its own kept at `site`, its output released to
     `outside`, then `sum` pinned to `rented`. `split` stays off `rented` for the data it reads,
     and `sum` runs there, on what was released. Its results are checked bit for bit, and the
     ledger: the release in its submission, `rented` recorded at `outside`, every step of `sum`
     and every result on `rented`, each once, and no step of `split` there.
   - `reuse`, pinned to `rented`, naming as a weight `tally-a`'s first result, kept at `site`
     as it was computed from `site` data and never released. It waits (`submit` exits 3), the
     guard's removal of `rented` in its record, and is ended without having run.
5. It checks each file the run wrote that has a schema against it, with `mag-by`'s `validate`:
   the ledger, the four start files and the five graphs.
6. It stops the others with SIGTERM, and removes the containers and the network. `KEEP=1`
   leaves the containers when a check fails, to read their logs.

What it printed on 2026-12-04 (UTC), on one x86 machine under WSL2 with Docker 26, shortened:

    tally-a submitted with its 3000 items in 1.12 s
    tally-a: split on laptop/0, sum on server/0
    mlp submitted with its 3000 items in 0.81 s
    mlp: waits for a device
    tally-b submitted with its 3000 items in 0.97 s
    tally-b: split on workstation/0, sum on server/0
    tally-b: 383 of 3000 results in
    == taking server back with SIGTERM
    server exited 0 after 0.52 s
    mag-mar server: stopped its parts of 3 jobs at their step boundary
    mag-mar server: left: the coordinator recorded it
    tally-a: 3000 results, each the sum worked out here, bit for bit
    tally-b: 3000 results, each the sum worked out here, bit for bit
    mlp: 3000 results, each the MLP worked out here, bit for bit
    ledger: 9000 results, each once
    ledger: mlp layer1: 3000 steps (laptop 3000)
    ledger: mlp layer2: 3000 steps (laptop 3000)
    ledger: mlp layer3: 3000 steps (laptop 3000)
    ledger: mlp relu1: 3000 steps (workstation 3000)
    ledger: mlp relu2: 3000 steps (workstation 3000)
    ledger: mlp split: 3000 steps (laptop 3000)
    ledger: mlp sum: 3000 steps (workstation 3000)
    ledger: tally-a split: 3000 steps (laptop 3000)
    ledger: tally-a sum: 3000 steps (server 2, workstation 2998)
    ledger: tally-b split: 3533 steps (laptop 2495, workstation 1038; 533 run again)
    ledger: tally-b sum: 3000 steps (server 505, workstation 2495)
    ledger: the three jobs done; server ran steps, then left, and ran none after
    ledger: after it left, tally-b split ran on laptop (2495), workstation (438)

and on 2026-12-07, its steps 4 and 5:

    release: split on laptop/0, sum on rented/0
    mag-mar door: `reuse` waits
    release: 200 results, each the sum worked out here, bit for bit
    ledger: release's submission releases split's output to outside
    ledger: rented joined, recorded at outside
    ledger: release split ran on laptop (200); sum on rented alone (200)
    ledger: 200 results of release, each once, from rented
    ledger: reuse held off rented by the guard, for its weight kept at site; never ran
    /w/ledger.jsonl: valid
    /w/workstation.json: valid
    ...
    /w/reuse.json: valid

- Each member says as it starts what its units over tensors run on and which device it runs on,
  `runs its units over tensors on Burn, Device<Flex(Cpu)>, its device workstation/0, which
  reports no memory of its own` (the coordinator's log): each is built with `flex` and listed with
  one `flex` device, so the start checks pass, and Flex reports no memory, so each offer keeps its
  start file's figure.
- The three jobs are placed against each other. `tally-a`'s parts go where the costs say, `split`
  on the laptop and `sum` on the server. `tally-b`, submitted while `tally-a` runs, has its
  `split` on the workstation and its `sum` on the server too. `mlp` waited at first, and ran
  only after the server had left: by the ledger, its `split` and three layers on the laptop, its
  `relu`s and `sum` on the workstation. So each of its items crossed between the two machines
  five times, from `layer1` on, on the job's channel, and came out as Python works it out.
- The server gave its device back within its `give_back_seconds` (10), and exited 0. The pool
  placed both `sum`s again on the workstation. The step in flight when the server was told to
  stop finished, and sent its result, so no `sum` ran twice; had one run twice, it would be
  counted once.
- `split` of `tally-b` ran again on 533 items: those whose split was sent to the server and whose
  sum had not come back. A part holds no state between items, so an item without a result runs
  again from its first part. After the server left it ran on the workstation for 438 items, and
  on the laptop for the other 2495.
- Throughput is not measured here: the parts are too small to say anything of a real unit's,
  and the server is held back on purpose.

## Three machines: CUDA, ROCm and MLX

One machine with a CUDA card, the workstation, which coordinates; one with a ROCm card, the
server; and a Mac with MLX, the laptop. Each runs `mag-mar` built for its own backend, which
carries `linear`, `relu` and `add` over dash-mag on it, and runs on one device of it, the one its
start file lists for it; it refuses to start on any other list. So a member is a card: a machine
with two cards runs two members, each with its own start file and certificate, and each seeing
its own card by `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`. The builds:

    cargo build --locked --release -p mag-mar --features cuda    # the workstation
    cargo build --locked --release -p mag-mar --features rocm    # the server
    cargo build --locked --release -p mag-mar --features mlx     # the laptop

and the workstation a second build with `flex`, for the run on its CPU the numbers are checked
against. On the machine you keep the pool from, from the repository's root:

    cargo run --locked -q -p mag-mar --features issue --example certs -- \
        new DIR/certs workstation server laptop
    python3 examples/machine-list/three-machines.py write DIR 2000 ADDRESS:7340

[`three-machines.py`](three-machines.py) writes in DIR a directory for each member, and `flex` for
the run on the CPU: its start file, `start.json`, and its certificate and key under `certs/`,
every path in the start file relative to that directory. ADDRESS is the workstation's address as
the other two reach it. In DIR too it writes:

- `mlp`, a small MLP: `split`, then three layers of `linear` (64 to 64, pinned to `cuda`; 64 to
  64, pinned to `rocm`; 64 to 8, pinned to `mlx`), the first two each followed by `relu`, then
  `sum`, over 2000 items of 128 `F32`, random from -1 to 1. Its six weights are random from a
  seed, `W` from ±1/√in and `b` from ±0.1, each a safetensors file of one tensor under
  `weights/`, handed in at the door with `--weight`. A pin to a backend puts a part on a device
  of that backend only, so each layer runs on its own machine, and the pool places the other
  parts.
- `mlp-flex`, the same graph without the pins, for the run on the CPU.

The pool offers each machine's card at 1 GiB, and each member offers no more than its backend
reports. Copy `server` to the server and `laptop` to the laptop, and in each member's directory
start it, the workstation first: `MAG_START=start.json mag-mar`, with `CUBECL_CUDA_TF32=0` on the
workstation and `MLX_ENABLE_TF32=0` on the laptop, so that no f32 product runs in TF32. Then, at
the workstation's door, from its directory:

    items=(); for f in ../items/*; do items+=(--item numbers "$f"); done
    MAG_START=start.json mag-mar door submit ../mlp.json "${items[@]}" \
        --weight ../weights/w1 --weight ../weights/b1 --weight ../weights/w2 \
        --weight ../weights/b2 --weight ../weights/w3 --weight ../weights/b3

take the laptop back with SIGTERM while the job runs, start it again, and once `door status`
says `` `mlp` done ``, write the results out with `door result mlp DIR/results-mlp`. Run
`mlp-flex` the same way in `flex`, with the build on the CPU alone, into `DIR/results-mlp-flex`.
Then `three-machines.py check DIR 2000 laptop` checks the results and the ledger.

What it printed on 2026-12-03, the three machines on one WireGuard mesh, each at its address on
it, the workstation and the server under WSL2: every member's port reached from the other two
before the run, with nothing to open. The server ran beside other work on its card, whose memory
in use rose some 70 MiB while it ran. That run came before the members' start checks: a member
now also names its device as it starts (`its device workstation/0`), refuses a second device or
one of another backend, and makes a tensor on its device before it serves. Shortened, the first
three lines from the members' logs, as they were then:

    mag-mar workstation: runs its units over tensors on Burn, Device<Cube(Cuda(Cuda(0)))>, which reports 17066033152 bytes
    mag-mar server: runs its units over tensors on Burn, Device<Cube(Hip(AmdDevice(0)))>, which reports 34156285952 bytes
    mag-mar laptop: runs its units over tensors on MLX 0.32.4, Metal, which reports 26800603136 bytes
    mag-mar door: 3 members, 3 devices, 0 jobs; wants no device; would give back no member
    mag-mar door: `mlp` is placed
    mlp: split on laptop/0, layer1 on workstation/0, relu1 on server/0, layer2 on server/0, relu2 on laptop/0, layer3 on laptop/0, sum on server/0
    mlp: 200 of 2000 results in
    == taking the laptop back with SIGTERM
    mag-mar laptop: has its notice: giving its devices back
    mag-mar laptop: stopped its parts of 1 jobs at their step boundary
    mag-mar laptop: left: the coordinator recorded it
    mag-mar door: 3 members, 2 devices, 1 jobs; `mlp` 261 of 2000 results in; wants no device; would give back no member
    == the laptop started again, on a new certificate from the same authority
    mag-mar door: 3 members, 3 devices, 0 jobs; `mlp` done; wants no device; would give back no member
    mag-mar door: the 2000 results of `mlp` are written
    mlp: 2000 results, each within its bound of the Flex run's and of Python's in f64; 190 the Flex run's bit for bit; the largest difference 4.8e-05 of its bound, and from Python's 8.2e-05 of its own
    ledger: 2000 results, each once
    ledger: mlp layer1: 2001 steps (workstation 2001; 1 run again)
    ledger: mlp layer2: 2001 steps (server 2001; 1 run again)
    ledger: mlp layer3: 2000 steps (laptop 2000)
    ledger: mlp relu1: 2001 steps (server 2001; 1 run again)
    ledger: mlp relu2: 2000 steps (laptop 2000)
    ledger: mlp split: 2001 steps (laptop 2001; 1 run again)
    ledger: mlp sum: 2000 steps (server 2000)
    ledger: each layer ran on its own machine's kind only
    ledger: laptop left with 261 of 2000 results in, and joined again

- Each layer ran on its own machine, and the pool put the other parts where it chose: an item
  went from the laptop to the workstation, to the server, back to the laptop and to the server
  again, each time over the job's channel between the two, and its result to the coordinator.
- The laptop gave its device back, and exited 0. With no MLX device in the pool, `layer3` could
  go nowhere, so the whole job waited, every part of it `waiting` in `door status`, and no result
  came in until the laptop joined again, when the pool placed the job as before. The item in
  flight when the laptop stopped, its `relu2` not yet run, had no result, so it ran again from
  `split`: one step more of each of the first four parts, and still one result.
- While the job waited the pool said it wants no device, not an MLX device: a gap in
  `mag-mortar`, found here and mended since. `Pool::wants` asked for a device the size of the
  parts it would take, here `layer3`'s 16 MiB, and the loop, which past 500 candidates places
  part by part, does not place the job with a device that small: replayed from this run's
  ledger, an MLX device of 16 or 32 MiB joining places nothing, and one of 1 GiB places the job.
  `Pool::wants` now doubles a kind's memory until the loop places parts on its device, wherever
  the device's name sorts among the pool's; replayed from the ledger again, it asks for an MLX
  device of 64 MiB, of a member at `site`, and the laptop's device of 64 MiB places the job.
- Throughput is not measured: the server ran beside other work, and the parts are small.

**The bound.** Each result is checked against Python's, worked out in f64 from the same weights
and items, and against the Flex run's, within a bound worked out for each item from its values
(`bound` in [`three-machines.py`](three-machines.py)): the count of each operation's roundings,
carried through the layers. As dash-conformance holds conv2d, a sum of `n` terms computed in f32
in any order, with or without fused multiply-adds, is within `γ(n + 1)` times the sum of its
terms' absolute values, where `γ(k) = k·u / (1 - k·u)` and `u = 2^-24`. An output of `linear` is
a sum of `in + 1` terms, `in` products and `b`, and `b` is added after the product, one rounding
more: within `γ(in + 2)`, here `γ(66)`, of the sum of its terms' absolute values, each term's
input taken at its value plus what it may be off by. An input off by `e` puts an output off by
`|W|·e` more; `relu` moves no two values further apart; `sum` adds in f64 and rounds once to f32.
Python's own roundings in f64 are counted in too, so a run is within the bound of Python's
result, and two runs within twice it of each other; and the bound, computed in f64 itself, is
multiplied by `1 + 2^-40`, above its own roundings. The bounds run from 0.0019 to 0.0026, for
results from -0.53 to 0.64. The largest difference between the two runs, 2.2e-7, is 4.8e-5 of
twice its bound. If dash-contract comes to hold a bound for a matmul, the recipe takes it from
there.

So the bound catches wrong arithmetic, a transposed `W`, a `b` left out, other weights or another
unit, but it is some 10^4 times what a run is off by, and does not catch a loss of precision such
as TF32's at these sizes. What keeps TF32 out is how each member is started. On CUDA,
`CUBECL_CUDA_TF32` decides: unset, a member refuses to start on a card that would run f32 products
in TF32; `0` keeps them IEEE, as the recipe starts the workstation; `1` runs them in TF32, which
`dash-mag` takes as wanted, and a member whose card is listed with `f32`, as here, or `exact`
then refuses to start, saying so. On ROCm a member refuses such a card, no switch turning TF32
off. On the laptop the recipe sets `MLX_ENABLE_TF32=0`, as `dash-mag` asks: unset or `1`, MLX runs
f32 products in TF32 on a GPU that has the units for it, an Apple M6 among them, and a member
listed with `f32` refuses to start there too. A host that wants TF32 lists `bf16` alone for the
device, and the member says as it starts that it runs f32 products in TF32.

## The inference job: ResNet-18 in copies on the three machines

M-1's inference job: a model over a set of public images, one part that every machine runs a copy
of, the copies sharing the job's items. What it is held to is its throughput across the machines
against the sum of each machine's standalone throughput of the same unit on the same device.

**The program.** `mag-mar` carries units of one `dash-mag` operation or module and depends on no
model. A model's forward comes in as a unit of one's own, in a program over `mag-mar`'s library:
[`infer/`](infer) is that program, `machine-list-infer`, a crate of the workspace kept with this
recipe and not published. It is `mag-mar`'s program, the door's command included, carrying
besides `mag-mar`'s own units one more, `resnet18` at version 1: ResNet-18's whole forward from
`dash-models`, in eval mode, on the device the program was built for. Its one weight is
torchvision's ImageNet checkpoint as published, the `.pth` file read with no model built (or the
same tensors as safetensors, as `dash_models::ResNet::to_safetensors` writes them); its input one
`f32` tensor `[N, 3, H, W]`, images normalised as the weights were trained; its output the
logits, `[N, 1000]`. It holds nothing from one item to the next, so the graph marks its part
replicable, and since the part reads the job's input and makes its results, its copies share the
items (`mag-mar`'s README, "Copies sharing a job's items"). The checkpoint is the part's weight, a
blob by its hash, handed in at the door and fetched once by each member that runs a copy, before
any item.
ResNet-18 is the smallest ResNet torchvision publishes and `dash-models` has.

Each machine builds it for its own backend, as `mag-mar` is built:

    cargo build --locked --release -p machine-list-infer --features cuda   # the workstation
    cargo build --locked --release -p machine-list-infer --features rocm   # the server
    cargo build --locked --release -p machine-list-infer --features mlx    # the laptop

Built without a backend it runs no unit over tensors, and says so.

**The weight and the images.** The checkpoint, on each machine (its name carries the first digits
of its SHA-256, `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`):

    curl -LO https://download.pytorch.org/models/resnet18-f37072fd.pth

The images are Imagenette's validation set, fast.ai's public ten-class subset of ImageNet's, 3925
JPEG images, 320 pixels on the shorter side; only the coordinator's machine needs them. Keep them
out of the repository, where data goes on your machine:

    curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
    tar -xzf imagenette2-320.tgz imagenette2-320/val

`machine-list-infer items OUT [IMAGE...]` makes each image an item, `OUT/00000.safetensors` and on
in the order given (with none given, the paths on standard input, a line each), one `f32` tensor
`[1, 3, 224, 224]` each (602,112 bytes): decoded to RGB, resized so that the shorter side is 256 by
Pillow's bilinear resize byte for byte, cropped to 224 at the centre with torchvision's offsets,
scaled to [0, 1] and normalised by ImageNet's mean and standard deviation, as torchvision's
`Resize(256)`, `CenterCrop(224)`, `ToTensor()` and `Normalize` do on a PIL image. Decoding is the
one step not the same: `dash-image` decodes in pure Rust and Pillow with libjpeg-turbo, a few levels
apart on some pixels (on the Samoyed of dash-models' tests, every value within three levels in the
channel of the smallest deviation of torchvision's, held by an ignored test of the crate). For 2000
items:

    find imagenette2-320/val -name '*.JPEG' | sort | head -n 2000 | machine-list-infer items DIR/items
    machine-list-infer graph resnet18-f37072fd.pth DIR/items/00000.safetensors infer > DIR/infer.json

The graph is the job `infer`: the input `images`, of 602,112 bytes an item, into `resnet18`,
replicable, 512 MiB, holding the checkpoint by its hash, whose output is the result.

**Each machine alone first.** On each machine, with nothing else on its device, the unit's
standalone throughput on the device its member is to run on, with the same switches the member is
started with (`CUBECL_CUDA_TF32=0` on the workstation, `MLX_ENABLE_TF32=0` on the laptop):

    machine-list-infer standalone resnet18-f37072fd.pth DIR/items/000{00..31}.safetensors --seconds 60

It chooses the device as a member chooses it (`--device N`, by default 0, the index its start
file lists), makes the unit from the checkpoint through the same registry, runs 3 steps untimed,
then steps over the items given in turn until 60 seconds have passed, each step the unit's own,
the image made a tensor on the device and the logits brought back, as in the job. It prints the
items a second, and the median step. Copy those 32 items to the other two machines for it.

**What each result is held to.** On each machine, the unit alone again, each item once:

    machine-list-infer reference resnet18-f37072fd.pth DIR/reference DIR/items/*.safetensors

writes the unit's output for each item given, `DIR/reference/resnet18-I.safetensors` in the
order given, as `door result` names a result. A result of the pool is held to the reference of the
machine whose member made it, as the ledger's `result` entry names it: bit for bit, as M-1 asks.

**The pool.** The start files are those of the three machines above (`three-machines.py write DIR
2000 ADDRESS`; its `mlp` is not used here): the pool offers each card at 1 GiB, room for one copy
of the 512 MiB part. Start `machine-list-infer` in place of `mag-mar` in each member's directory,
the workstation first, with the same switches, and at the workstation's door:

    items=(); for f in ../items/*; do items+=(--item images "$f"); done
    MAG_START=start.json machine-list-infer door submit ../infer.json "${items[@]}" \
        --weight ../resnet18-f37072fd.pth

The answer gives the arrangement: one place for `resnet18`, its copies one on each card. Once
`door status` says `` `infer` done ``, `door result infer DIR/results-infer` writes each item's
logits, `resnet18-I.safetensors`. Then, from the ledger, against the standalone figures:

    machine-list-infer throughput workstation/ledger.jsonl infer \
        workstation=RATE server=RATE laptop=RATE

It counts the job's results, each once, and takes the job's throughput from its first step's
beginning (a step's ledger entry less the seconds its member said it took) to its last result's
entry, on the coordinator's clock; and prints the seconds from the submission to the end besides,
and for each member the results counted from it, its steps and the seconds they took, the rate of
its own steps. The last line is the job's throughput against the sum of the rates given: M-1 asks
90% of it.

**What is held, and where.** `infer/tests/pool.rs`, in the workflow on Flex: two members, each
running the program with one device and a copy, over a ResNet-18 drawn from a seed and 24 random
images of 32 by 32; each result is, bit for bit, `dash-models`' forward of that image run alone in
the test's process on the same backend, each counted once; each copy's results are a quarter of
the items at least, the steps run twice a quarter at most, and each copy pulled more than one
batch. Ignored by default, as dash-models' checkpoint tests are: the same on torchvision's
checkpoint as published, the Samoyed and its mirror image class 258 through the pool; and the
Samoyed's JPEG made an item within decoding's levels of torchvision's own input.

**Measured.** On one machine only first, an AMD Ryzen 9 9900X shared with other work (load
average about 12), the build on Flex, 2026-12-05: indicative, and not M-1's figure, since two
members on one CPU share it. The unit alone: 9.2 items a second, the median step 107 ms. The job
of the first 200 images (every one a tench of ImageNet's class 0, 185 of them given class 0) on
two members on that CPU: 18.6 items a second, 105 results from the workstation's copy and 95 from
the laptop's, one step run twice.

On the three machines, 2026-12-07, the workstation an RTX 5070 Ti, the server a Radeon 890M (an
integrated GPU, gfx1150) and the laptop an Apple M6 Mac mini reached over a relay, each card idle
before each run: 36000 synthetic items of the same shape (random values: the unit's work does
not depend on them), the job's blobs staged in each member's store before the clock
starts, as Bayanasar ruled on 2026-12-06. Alone, 60 s each: 113.6, 20.3 and 299.8 items a second,
433.7 in all. The job: 419.4 and 409.3 items a second in two runs, 96.7% and 94.4% of that sum,
each member's own steps near its standalone rate, 74 and 73 of 36000 items run twice. With the
items fetched inside the clock instead, the members' stores empty at the start: 115.7 items a
second, 26.7%. Each item is 602,112 bytes; the server's link brought 13.1 MB a second (22 items,
about its own rate), the laptop's, relayed, 2.8 (4.7 items, against 300 it could run), and the
workstation ran 27975 of the items, its own in its store. On such links the job is its links', as
below; and a batch is sized by its copy's step rate alone, so a copy on a slow link holds items the
others could run.

**With an atomic job, a member leaving and joining again, each result bit for bit.** On the same
three machines, 2026-12-07, each card idle before it: the standalone rates measured first (129.1,
20.6 and 299.7 items a second) written into the offers as the cost of `resnet18`, and two jobs
submitted together, the items fetched inside the clock: `infer` over all 3925 images of
Imagenette's validation set, and `atomic`, the same graph with its part marked atomic, over the
first 200. `atomic` was placed on the laptop, the device of the best rate, and `infer` in copies
on all three. With 1031 of `infer`'s results in, the server was sent SIGTERM: it stopped its part
at its step boundary and its leave was in the ledger, its process gone 0.24 s after the signal (10
s allowed). Ten seconds on it was started again on a new certificate (`certs add`: a member whose
lease ended is refused on its old one), joined, had its copy again, and ran 433 more steps. Each
result once in the ledger, 3925 and 200, `infer`'s from the workstation (3397), the server (505)
and the laptop (23), `atomic`'s from the laptop; and each result bit for bit the output of
`reference` run alone on the device whose member made it, 4125 of 4125. Each step against its
offer's cost: the workstation 8.4% slower than predicted, the server 10.8%, and the laptop 268.7%,
its copy fed over a relayed link, a step after each pause (below).

Four things held it under 90% before they were changed, each on one kind of machine. On an Apple
GPU, a step begun after a pause of a fraction of a millisecond runs at a lower clock, so a copy
reads its next items and sends its results on threads of its own while it steps. On Apple's systems
a thread spawned at the default quality of service may run on the efficiency cores, so a runner's
thread runs at user-initiated service. On a link whose counts come back in 60 to 290 ms, an outbox
of 16 tensors held a copy of 250 items a second to about 160, so it holds 128. And a store on a
spinning disk whose items are not all in the page cache reads one in 4 to 15 ms, against a step of
8.5 on the workstation's card, so a copy reads four items ahead.

**What it may meet there.** Each member that runs a copy fetches from the coordinator the
checkpoint first, then only the items its copy is given, while it runs the batch before. A copy
waits for the items of its batch to arrive: on a card that runs the unit faster than its link
brings the items, the job's throughput is the links', not the cards'. The throughput command
shows it if so: each member's rate of its own steps near its standalone rate, and the job's below
their sum.

## The chain: ResNet-18 divided between machines (M-6)

M-6's first stage runs one model over several cards: a chain of parts that no one device holds,
divided between them. The model is the inference job's, ResNet-18, as ten parts in one chain: its
stem, its eight blocks and its heads, each a part of the unit `resnet18-piece` at version 1, which
holds that piece's tensors alone (`dash_models::ResNetPiece`) and runs it as the whole model's
forward runs it. `machine_list_infer::chain` splits the checkpoint into one file per piece, each a
weight of its own, and makes the chain's graph: each part declares the memory its piece is
predicted to hold at most at once, from shapes (its weights, its input, and three tensors as large
as the largest it makes), and each edge carries the tensor one piece gives the next.

**What the loop is told, and what it is not.** A chain some device holds whole is placed whole. To
divide this one, each machine's start file lists less memory than the chain's predicted sum, and
more than half of it: `mag-mar` holds an offer to what is listed and to what the backend reports,
the smaller (`mag-mar`'s `dash.rs`, `capped`). That cap is on the loop's view only: nothing limits
what a member allocates. So a run here shows that the pool was told the chain could not fit on one
device, not that it could not; the cap is set to force a division.

**What the results are held to.** On one backend, divided and undivided, bit for bit: the same
kernels run in the same order, and a division moves a tensor's bytes unchanged. Across backends,
each pair's gap on the logits is reported against the bound `dash-models`' ResNet tests hold every
logit to against torch's: 3e-5 on Flex and 1e-4 on any other device, so 2e-4 between two of CUDA,
ROCm and MLX, and 1.3e-4 between Flex and one of them.

The pool test of `machine-list-infer` runs the chain in two members whose devices each offer less
than the chain's prediction and more than half of it, on random weights and small images: the loop
divides it between them, the edge at the division crosses as a host value, and each item's logits
are the whole model's run alone, bit for bit.

**Running it on two machines.** The workstation and the server, each built as in the inference
job above. On the workstation, from the repository's root, the checkpoint split and the start
files, each device offered at 40 MiB, less than the chain's 66.7 MiB and more than its half:

    machine-list-infer chain resnet18-f37072fd.pth DIR/pieces deep > DIR/deep.json
    cargo run --locked -q -p mag-mar --features issue --example certs -- \
        new DIR/certs workstation server
    python3 examples/machine-list/three-machines.py chain DIR ADDRESS:7340 41943040

Each offer states the piece's step, the whole model's step alone on that card in M-1 over its ten
pieces, so the loop fills the faster card first: the workstation takes the stem and the first six
blocks, 31.7 MiB, and the server the last two blocks and the heads, 35.0 MiB. Start the members
as for the inference job, and submit with each piece's file a weight:

    items=(); for f in ../items/*; do items+=(--item images "$f"); done
    weights=(); for f in ../pieces/*.safetensors; do weights+=(--weight "$f"); done
    MAG_START=start.json machine-list-infer door submit ../deep.json "${items[@]}" "${weights[@]}"

For the chain on one card, the same with each device offered 1 GiB: the chain is placed whole, on
the faster card. `door result deep DIR/results` writes each item's logits, `heads-I.safetensors`;
`machine-list-infer throughput workstation/ledger.jsonl deep` reads the job's rate from the ledger.

**Measured.** 2026-12-17, the workstation an RTX 5070 Ti, the server a Radeon 890M (an integrated
GPU, gfx1150), on one WireGuard mesh, each card idle; the first 2000 of Imagenette's validation
images. Before, every edge crossed host memory; after, an edge between two parts on one member stays
on the device (`mag_mar::unit::Value::Device`), and only the edge between members, and the results,
cross:

| | items a second, before | after |
|---|---|---|
| ResNet-18 alone on the workstation's card (`standalone`, 60 s) | | 122.8 |
| The chain whole on the workstation | 66.8 | 116.8 |
| Divided: 7 parts on the workstation, 3 on the server | 42.5 | 43.8 |

Whole on one card the chain ran at 54% of the model alone before, and runs at 95% after: the ten
parts' steps take 8.3 ms an item against the model's median step of 7.53 ms. Divided, the server's
three parts set the chain's rate, 7.6 ms a step before and 7.4 after (43.9 and 45.0 items a second
at most), while the workstation's seven parts took 11.2 ms an item before and 6.5 after; on this
pair, a division onto a card this much slower costs the chain more than host values did. The chain
is slower divided than whole, as is to be expected when a cap set to force a division sends parts
to a slower card, and the crossing is not what limits it. Every item's logits, in all four runs, are
the bits of the whole model run alone on the workstation's card (`machine-list-infer reference`):
each part's bytes cross unchanged, and the parts on each card compute what they would alone. That
is not a claim that the two backends agree with each other: that the whole model run alone on the
server gives the same bits too (20 items checked) is a separate observation, and it means this
pair of cards does not exercise the cross-backend bound above.

**The CUDA card and the Mac.** The same chain, 2026-12-17, the workstation's RTX 5070 Ti and the
laptop an Apple M6 Mac mini (MLX), 111 ms away and fetching at 2.6 MB a second, each offered at
40 MiB; the first 200 of the same images. The Mac's stated rate is the faster, so it was filled
first: seven parts on the Mac, three on the workstation. Every item's top class is the whole
model's on either card, and its logits are within 2.1e-5 of the whole model's run alone on the
workstation's card (median 9.5e-6, p95 1.5e-5) and as near those run alone on the Mac (p95
1.7e-5), against the bound of 2e-4 between two backends; the whole model run alone on each card
differs by at most 3.1e-5 between them. None is bit for bit, as is to be expected across two
backends. The rate, 11.0 items a second from the first step to the last result, is the link's:
each image crosses to the Mac, and its parts' steps took 2.0 s of the run's 18.2.

Whole, the chain is 5% below the model alone (116.8 against 122.8 items a second; 117.9 with no
item settled in the runs below). What that comes from is not established. What is measured: the
ten parts' steps take 8.3 ms an item against the model's median step of 7.53 ms, so most of it is
inside the steps, and the time between them is 3.5% of a run (below, what the pool predicts
from the trace). The cut itself costs nothing measurable: `machine-list-infer standalone WEIGHT
ITEM... --pieces DIR` steps the ten pieces in turn in one process, each output kept on the device
for the next and the logits brought back, with no runner between them, and ran at 125.0, 125.6 and
128.7 items a second (median step 7.37 to 7.59 ms) against the whole model's 118.8, 125.8 and
125.8 (7.51 to 7.81 ms), three runs each on the idle card, 2026-12-18. So neither the ten launches
nor Burn's fusion stopping at each piece's edges makes the gap: it is the member's own work around
each part's step, which is not split further here. PROGRESS lists it as not sealed.

**Kept on the device, queued or waited for.** A part that keeps its output on the device returns
once its work is queued; the part that next waits for the device pays for it. So one part's seconds
are not its own, though the sum of the member's are its time an item. The other way is to wait for
the device at the end of each step that keeps a value there, so that each step's seconds are its
own; the runner does that in some items only, its settled ones (`mag-mar`'s README, "a runner
settles some items"), and the pool measures a part by its settled steps and prices the parts on a
device together at what their steps past the runner's settled window take. Measured the same day,
the same cards and items, each configuration twice in a row; the second and third columns with
builds that settle no item and every item, for the comparison, and the last two with the runner as
it is on this branch, one in 16 settled and then one in 32:

| | items a second, none settled | every item | one in 16 | one in 32 |
|---|---|---|---|---|
| The chain whole on the workstation | 118.4, 117.4 | 86.1, 85.4 | 114.2, 114.1 | 115.5, 115.2 |
| Divided, as above | 43.3, 43.1 | 42.3, 42.5 | | |

Whole, waiting at every step costs 27%, about 0.33 ms for each of the ten parts an item; one item
in 16 cost 3.2%, and one in 32 costs 2.2%, which the runner takes. Divided, the server's three parts
set the rate either way. Every logit in the twelve runs has the whole model's bits.

What the pool predicts from the trace of the whole chain on the workstation, against the 115.5 and
115.2 items a second measured in the two runs at one in 32: from the parts' settled seconds
summed, 11.9 and 11.1 ms an item, 83.8 and 90.0 items a second, 27% and 22% low; scaled to what the
steps past each runner's settled window take, as the pool prices, 8.17 and 8.22 ms an item, 122.4
and 121.6 items a second, 6.0% and 5.6% high (scaled to every step from the first settled one,
121.8 and 121.4). What is left is the time between steps, outside them: the 20000 steps took 16.7
and 16.8 s of the runs' 17.3 and 17.4 s from the first step to the last result. A trial is judged
on the same figure: it ends once each part moved has eight steps past its window, so that the
rate on trial and the rate before it are measured alike.

**Each part's memory, predicted and measured.** `machine-list-infer memory resnet18-f37072fd.pth`
runs each piece alone, in a process of its own that has held nothing on the device before, one
step at `[1, 3, 224, 224]`, and sets beside the part's `memory_bytes` what the device held: on MLX
the peak of live tensors during the step (`dash_mag::Memory::peak`, reset before it); on CubeCL's
CUDA and ROCm, which keep no peak, what was held once the step's output was computed, its freed
intermediates not counted: a floor. Measured 2026-12-17, each figure the same in two or three runs:

| part | predicted, MiB | MLX peak (Apple M6) | CUDA floor (RTX 5070 Ti) |
|---|---|---|---|
| stem | 9.80 | 27.02 (2.76) | 1.57 (0.16) |
| layer1.0, layer1.1 | 3.35 | 7.86 (2.35) | 2.13 (0.64) |
| layer2.0 | 2.80 | 7.76 (2.77) | 2.47 (0.89) |
| layer2.1 | 2.66 | 5.99 (2.25) | 2.38 (0.89) |
| layer3.0 | 4.47 | 10.01 (2.24) | 5.29 (1.18) |
| layer3.1 | 5.27 | 10.96 (2.08) | 6.45 (1.22) |
| layer4.0 | 14.50 | 29.19 (2.01) | 18.85 (1.30) |
| layer4.1 | 18.40 | 37.07 (2.01) | 24.23 (1.32) |
| heads | 2.06 | 2.07 (1.00) | 2.12 (1.03) |

In brackets, measured over predicted. The prediction is low on MLX, every block's peak 2.0 to 2.8
times it: `dash-mlx`'s convolution makes channels-last copies of its weight and its input at every
call, and of its output back (`dash-mlx/src/conv2d.rs`). In the last two blocks, whose weights
dominate, the peak is the prediction and about one copy of the weights; in the earlier blocks and
the stem, whose weights are small, the activations' copies make the rest, with the convolution's
own work space, not broken down here. On CUDA the floor passes the prediction in the last four
blocks by 18% to 32%, and the weights alone do so as soon as they are loaded, before any step
(layer4.1's file 18.9 MB, held 25.2 MB): CubeCL holds a tensor's last dimension padded, rows of
3, 7 and 9 `f32` (12, 28 and 36 bytes) in 16, 32 and 64 bytes, while a flat tensor of the same
bytes is held exactly, as are rows of 1 or of 4608 (each read alone, 2026-12-18). So a 3 x 3
convolution's weight `[O, I, 3, 3]` takes 4/3 of its bytes on CUDA, the stem's 7 x 7 8/7, and a
1 x 1 one its bytes; the blocks' excess is a third of their 3 x 3 weights. The parts' `memory_bytes`
are the prediction as above, which the runs on this page were divided by; a prediction that counts
the weights' copy, at the cost of more than the floor on CUDA, would make the chain's sum about 111
MiB instead of 66.7.
