# mag-by

The words the `mag-` crates share. mag is to place the work of one algorithm across the machines of
a pool: its author describes the work as a graph and names no device, a host gives the pool its
machines, and mag decides where each piece runs (`mag-mortar`, on offers given as data so far).
This crate holds the words that description and that decision are made of, so that every member
reads them the same way. It is `no_std` with `alloc`, and depends on nothing unless the `graph`
feature is on.

- `Graph`: one job. Its parts, the smallest pieces mag places (a function with the weights it
  holds, the memory it needs, and where it can stop); the inputs it reads; the edges between
  them, with their sizes; the chains along which a model may be divided between devices; and
  what the job needs and how much it weighs against other jobs.
- `Graph::check`: what every graph must satisfy before it is placed, refused with a typed
  `Refusal` that names what is wrong.
- `Trust`, a level ordered `outside < site < owner`. The host trusts each member at a level, and
  each input and blob is kept at one: the least trust a machine must have to hold it.
  `Graph::keeps` carries the levels to everything computed from them, the highest among what a
  part reads, unless a part releases an output to a lower level; nothing is to be placed on a
  member trusted below its level. The host gives the levels, and mag only compares them.
- The pool's words: a member and its devices, the offer each device makes, where a job's parts are,
  the events the placement loop runs on and the record of each run, with every candidate listed and
  why any was removed, and each part kept off a device before listing with the first reason why
  (`Record::kept_off`, with its one reader, `kept_off`); a pool's `Description`, as an author reads
  it; and its `Ledger`, the changes a pool was told with the record of each, from which the pool is
  replayed, whose header names the version of `mag-mortar` that wrote it and the ledger it follows.
- The host's words: the `Stamp` the host puts on a submission (who submitted it, which mag never
  reads; the devices it may use; a ceiling on its priority), which a submission carries into the
  ledger; a `TakeBack`, by name (a device or a member) or by need (a `DeviceKind`: what a
  device must be, any of a backend, a least memory, its member's least trust, the tolerance
  classes it meets and the dtypes it computes in, and `DeviceKind::admits` saying whether a
  device is of it), each with a deadline. The host asks by need at the door, and the pool learns
  it as a device leaving; by name, the host sends the member's program SIGTERM, and the door
  refuses it. What the pool `Asks` of the host, the kind of device it most wants and the
  members it would give back; and the `Start` file each member's program begins from.

The `graph` feature, named for the first of them, now turns on all of the files, each read and
written as JSON with serde, each refusing a key repeated in one object (JSON would keep its last
value, and a schema cannot see it), an unknown field and a `null`, and each with its JSON Schema
kept in [`schemas`](schemas) and held to the types by a test. The graph file is at version 4, the
pool file at 2 and the ledger at 5. Trust became a level at version 2 of each, and each still reads
its version 1 to the same meaning (`local_only` and `remote` as levels, a `release` as a release to
`outside`), as the files kept in [`tests/v1`](tests/v1) show:

- `Graph::from_json` and `Graph::to_json`: the graph file, a graph in
  JSON, as an agent writes, reads back and edits it (`format` `"mag-graph"`, `version` 4).
  [`graphs/example.json`](graphs/example.json) is one. `graph_schema` is the file's JSON
  Schema, kept at [`schemas/mag-graph.schema.json`](schemas/mag-graph.schema.json), and
  `Graph::to_dot` writes a graph as Graphviz DOT for a person to look at
  ([`graphs/example.dot`](graphs/example.dot), drawn as
  [`graphs/example.svg`](graphs/example.svg)). The SVG is rendered again with Graphviz
  (`dot -Tsvg`) in the commit that changes `example.dot`.
- `Description::from_json` and `Description::to_json`: the pool file, a pool's description as
  `describe` gives it (`"mag-pool"`, version 2), so that a pool can be written to a file and
  planned against elsewhere. [`pools/example.json`](pools/example.json) is four devices, one
  of them on a member trusted only at `outside`.
  A member may say the units its program carries (`units`, optional): a pool file written by
  hand leaves it out, and the member is taken to carry every unit. A file of this version that
  gives it is refused by one before it.
- `Ledger::header_line`, `Ledger::line` and `Ledger::from_lines`: the ledger as JSON Lines
  (`"mag-ledger"`, version 5), a header and then an entry a line, for the host of a pool to append
  and read back. Where the lines are kept is the host's. A last line cut short was never
  acknowledged, and is dropped and reported; a line cut short before it is refused. Every float
  reads back to its bits. Version 3 only adds to version 2: a submission's data, each input's items
  by hash; the end of a member's lease on a certificate, by its serial; and a device given up for a
  need (`Change::GiveUp`: the kind, the deadline and the coordinator), its record weighing every
  device that met the need with its loss (`Event::GivenUp`); a member's report with no device, or of
  the rate it fetches at while joined (`Change::Report`); each step a part ran, by job, part, item,
  the device that ran it and the arrangement its runner ran under, with its seconds
  (`Change::Step`); each result counted, once for each part and item, with its hash and the tensor
  it is (`Change::Result`); a job that ended because every result was in (`Change::Done`); and a
  candidate that moves a running job on a join (`Move::Migrate`, `Candidate::moved`), with what the
  move costs and gains, each with its band (`Moved`), and the seconds of its trial where the bands
  overlap; a candidate removed for a trial too dear (`Removal::Trial`); and a record that ends a
  move's trial (`Record::trials`, `Trial`), each unit on each device predicted against measured
  (`Measured`), with going back weighed and the choice; what it adds is refused under an older
  header. Versions 4 and 5 only add to version 3, in the same way: what each adds is said where
  `LEDGER_VERSION` is defined. A ledger of version 1 or 2 is written again whole before it is
  appended to.
- `Start::from_json` and `Start::to_json`: the start file (`"mag-start"`, version 1), which the
  environment variable `MAG_START` names: this member's name, where it answers other members
  (left out for a member that only dials), the pool's description, the pool's authority
  certificate, the peers with an address where they have one, the coordinator, where
  the ledger goes, the door's local address, the idle time after which the pool offers a member
  back, the paths of this member's certificate and private key files, and, optional, the
  directory where it keeps the blobs it holds for the pool. The key itself is never in it. Each
  pool has its own certificate authority, held by the host, which signs every
  member's certificate and names the member in it; a link is taken only from a certificate the
  authority signed that names the member expected, so a member that joins later proves itself
  by its certificate. A coordinator that is a peer must have an address, and one that is this
  member a `listen` address, since every member dials it.
  [`starts/example.json`](starts/example.json) is one; `mag-mar`'s `certs` command makes an
  authority and its members' certificates.
- `is_member_name`: a member's name is a DNS name in lower case, the last label not all digits,
  since its certificate carries it as one. The pool file and the start file refuse any other.
- The words of a link between two members, at `WIRE_VERSION` 2: `Open`, which each end says
  once on a channel for one job, and `Tensor`, the value of one edge at one step, whose bytes
  follow it on the channel; it says the arrangement of its job it was made under, the number the
  coordinator tells with the job's work (`Work::arrangement`: the place in the ledger of the entry
  that last changed where the job's parts are), so that a receiver tells one made by a runner the
  coordinator replaced from one made by the runner now. A receiver that refuses one says how many
  tensors it took on the channel before it (`Refused::taken`). A member's control channel to the
  coordinator is opened for no job, `CONTROL`, the empty name, which no job may have; on it the
  member says `Control::Join`, with
  itself as its start file describes it, its devices' offers and the port it answers other
  members at (none for a member that only dials), when its lease begins, and
  `Control::Leave` when it ends. The coordinator says `Control::Joined` once the join is in its
  ledger, so that the member knows it is in; a join it refuses it ends by closing its way of the
  channel without it, and the member does not join again. The coordinator says
  `Control::GiveBack` on it, with a device and a deadline, when the host takes that device back
  by need, and the member answers `Control::GaveBack` once it offers the device no longer. The
  member says each step its parts ran, with its device and arrangement (`Control::Stepped`), and the coordinator says how many of
  those said on the channel are in its ledger (`Control::Recorded`), so that the member says again,
  when it joins again, what it was not told is recorded. The runner of one copy of a part whose
  copies share a job's items asks for a batch of them (`Control::Pull`), saying the items it
  holds, and the coordinator answers with the items, as runs (`Control::Given`). A member says
  the rate its fetches keep blobs at while joined (`Control::FetchRate`), after a round of
  fetches, when it is its first or has moved by more than a factor from the one it last said,
  and the coordinator writes it as the member's report, which weighs no move. Once a program,
  before its first join, a member opens a probe channel to the coordinator, for no job either,
  `PROBE`, `/probe`, which no job may have (`Refusal::ReservedName`); on it it asks for bytes the
  coordinator makes (`Fetch::Probe`), which the coordinator gives in the body (`Fetch::Probed`)
  or refuses (`Refused`), and its join states the rate it timed them at until its own fetches
  have kept as many bytes. The bytes are of no blob and no job; the ledger holds only the rate.
  It is the rate of the link to the coordinator, not to the member a weight will come from: one
  figure for every link, as the pool prices every fetch. And
  after each join, and whenever what is placed on a member changes, the coordinator says
  `Control::Placed`: every job with a part on its devices, as `Arrangement`s, and the members
  holding those jobs' other parts, each `Announced` with where it answers, the serial of the
  certificate it joined on and its trust; and, as `Holding`s, the blobs its parts read with the
  member holding each, and the blobs it holds with the member whose part reads each. Where a member
  answers is the address its control channel came from, with the port its join gave, since a
  `listen` on every interface names no address another member could dial; the coordinator is
  announced to each member where that member reached it. A member whose start file gives a peer an
  address dials that one, as the host wrote it. The version went to 2 with the join's port and
  `Placed`: a member and a coordinator of different versions close their channels as they open. With
  the `graph` feature they are JSON, as the files' words are.
- The words of the door, the coordinator's local socket, where a command run on its machine
  asks the pool: a `DoorRequest`, to submit a graph with its stamp and, as files on the
  coordinator's machine, the data it reads (each input's `Items` in order, and weights' files),
  end a job by its name, ask
  the pool's status, or take a device back (a `TakeBack`); and the coordinator's `DoorAnswer`:
  the record of the loop's run and where the job's parts are, each on a device or waiting, the
  record of an end, the pool's `Description` with what it `Asks` of the host, left out by a
  coordinator that does not say it, and each unit on each device that ran a step of it, predicted
  against measured (`Measured`), or the device taken back, with the record of its giving up and
  whether its member said it gave it back before the deadline; or a `DoorRefusal`: a request it
  does not read, a change the pool refuses, an end of a job it does not hold, a need nothing in
  the pool meets (`Unmet`, with the devices of the kind whose members take longer than the
  deadline), a take-back by name (`ByName`), data handed in to a coordinator that keeps none
  (`NoStore`), data that does not hold together with its graph (`Data`), a weight no member
  holds and the submission does not hand in (`NotHeld`), an input, weight or result kept above
  the coordinator's own trust (`AboveCoordinator`), or a blob given a level below one the pool
  kept it at before (`BelowKnown`). With the `graph` feature each is one line of JSON on the
  socket.

To print a graph file's DOT, or why the file is refused:

    cargo run -p mag-by --features graph --example dot -- crates/mag-by/graphs/example.json

To check files a pool's run wrote against the schemas in [`schemas/`](schemas): each by the format
it names, a ledger line by line, and read whole by `Ledger::from_lines`, a last line cut short
an error. The recipes' checks run it on the ledger, the start files and the graphs of each run;
it exits 0 when every file is valid, and 1 saying each error:

    cargo run -p mag-by --features graph --example validate -- ledger.jsonl workstation.json

The author decides what a part is and where the graph may be divided; mag never divides a part.
