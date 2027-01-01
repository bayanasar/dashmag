# mag-mar

The program every member of a mag pool runs. It reads `MAG_START`, joins the pool at the
coordinator, and gives its devices back on SIGTERM within its time; when its coordinator stops, it
runs on and joins again once one answers. On the member that coordinates, it takes the members'
joins and leaves into the pool and writes the pool's ledger, takes up the ledger of a coordinator
that stopped, and serves the door, where a command run on its machine submits a job, ends one, asks
the pool's status, writes a job's results out, or takes a device back by need, which the member
holding it is told to give back. It carries the units a part runs, by name and version: `split` and
`sum`, built in, and built for a backend, `linear`, `relu` and `add` over `dash-mag` besides. It
runs the parts placed on each member, one item at a time, what an edge carries crossing between
members on the job's channel, and the coordinator counts each result once; a job with every result
in ends by itself, and one a part of which fails ends as failed, saying why.

## The units it carries

A part's unit is a function built into the program, found by the name and version the graph
gives. `mag_mar::unit::Registry` maps each to a constructor, which takes the part's weights (each
a blob and the file holding it) and returns the unit; the unit runs one item at a time,
`Unit::step`, its inputs in the order of the part's edges in and its outputs in the order of its
edges out, on the thread that made it. A value is `mag_mar::unit::Value`: a tensor in host memory,
or in a build with a backend feature a tensor on the member's device (`Value::Device`), kept there
from one part to the next on the member. A unit is given device values only if it says it takes
them (`Unit::takes_device`, `false` unless it says otherwise): one that does not, as the built-in
ones and a unit written for host values, is given its inputs in host memory, as before. What goes
to another member, or is a result, is brought to host memory by the step that made it, inside its
seconds. The built-in ones hold no weights and no state between items:

- `split`, version 1: one `f32` tensor of `n` elements, `n` even, to one of shape `[2, n/2]`, the
  same bytes as two rows.
- `sum`, version 1: one `f32` tensor of any shape to its sum, of shape `[]`, the elements added
  in order in `f64` from `+0.0` and rounded to `f32` once.

A program built with one of the backend features, `flex`, `cuda`, `rocm` or `mlx`, each passed
through to `dash-mag` (`cuda` over `rocm` over `flex`, as `dash-mag` takes them; `mlx` on macOS,
and only it there), carries three units over tensors besides, each a few lines over
`dash_mag::Tensor` and so the same on every backend. Each takes its inputs on the device or in
host memory, moving the latter to the device, and gives its output on the device; it holds no
state between items:

- `linear`, version 1: `x·Wᵀ + b`. It holds two weights, `W` of shape `[out, in]` and `b` of
  shape `[out]`, each a safetensors file of one `f32` tensor, made tensors on the device once.
  `x` is an `f32` tensor of shape `[..., in]`, of rank 1 or more, and the output of shape
  `[..., out]`: the product as the device's matmul rounds it, then `b` added, rounded once more.
- `relu`, version 1: one `f32` tensor of any shape to its elements where above 0, else `+0`; NaN
  stays NaN.
- `add`, version 1: two `f32` tensors of one shape to their sum, element by element.

Such a program runs on one device, of its backend, and offers that one: its start file lists at
most one device for it, of the build's backend. A second device listed, or a device of another
backend, is refused as it starts, with exit 2 and why. `dash-mag` runs one process on one device,
so each other device of a machine is a member of its own: its CPU a program built with `flex`,
a second card a program that sees its own card by `CUDA_VISIBLE_DEVICES` or
`HIP_VISIBLE_DEVICES`; and a device of another backend would run its
parts on this one, while the pool placed them by that device's tolerances and memory. Before
anything touches the device, the program chooses it by the listed index (`dash_mag::use_device`),
so that the index is the card it runs on of those the process sees, and makes one tensor on it. A
device the backend refuses stops it there, with the backend's reason, and not the first part
placed on it. On CUDA that is a card that would run f32 products in TF32, and `CUBECL_CUDA_TF32`
decides: unset, such a card is refused; `0` keeps the products IEEE, as `dash-mag` asks; `1` runs
them in TF32, which `dash-mag` takes as wanted. On ROCm such a card is refused, no switch turning
TF32 off. On MLX `MLX_ENABLE_TF32=0` keeps the products IEEE; unset or `1`, MLX runs them in TF32
on a GPU that has the units for it (an Apple M6 does), and `dash-mag` answers as if this one does.
A device that runs f32 products in TF32 all the same (`dash_mag::f32_products_in_tf32`) is refused
as it starts if it is listed with `exact` or `f32`, which TF32 does not meet: the program exits 2,
saying both and the two ways out, to list neither or to start it with the switch at `0`. Listed
with neither, it starts, and says that it runs f32 products in TF32; what other tolerance such a
device meets is the host's to list, as every tolerance is. Its offer then gives no more memory than
the backend reports of the device, `dash_mag::device_memory`: on CUDA and ROCm the card's total
memory, as CubeCL reads it; on MLX the working set Metal recommends for the GPU; Flex reports none.
A listed figure that is lower stands, as a host that keeps part of a card for itself lists it. With
no device listed, it touches none and runs no unit over tensors. A program built without a backend
offers every device listed for it, and says it carries `split` and `sum` only, so the pool places no
other unit there.

A unit not carried, a number of weights or inputs it does not take, an input of another dtype,
with bytes its shape does not hold or of a shape the unit does not take, a weight it cannot read
or of another shape, or what the device refused, is a typed `UnitError` that says which.

### Units of your own

A unit of yours is built into a program of your own, which is `mag-mar`'s program carrying your
units besides its own: `mag_mar::program`, given a `Registry` made from `Registry::builtin()` with
yours registered in it. It is the same program in all else, the door's command included, so
members running it and members running `mag-mar` are one pool. Its `main` is a line:

    fn main() -> std::process::ExitCode {
        let mut units = mag_mar::unit::Registry::builtin();
        units.register("square", 1, Square::make);
        mag_mar::program(units)
    }

A unit implements `mag_mar::unit::Unit`, and is made by a `Make` from the part's weights;
`unit::no_weights`, `unit::one_f32` and `unit::f32_input` check what it is given as the built-in
units check it. [`examples/own_units.rs`](examples/own_units.rs) is such a program, with `square`,
version 1, each element of one `f32` tensor squared. Start it in place of `mag-mar` on each member
that is to run your parts, built with the backend feature of that member's device. Each member
says the units its program carries as it joins, and the pool places a part only on a member that
carries its unit: a job whose unit no member carries waits, each place removed for a unit its
member does not carry, and is placed once a member that does joins. So a new unit, or a new
version of one, is a new build on the machines that are to run it; a pool is not handed a unit's
code while it runs.

## The blobs it keeps

A job's inputs, a part's weights and its results are blobs, named by their content's hash as the
graph names them. `mag_mar::store::Store` keeps them in a directory, of mode 0700 when it makes
it, each a file named by its hash's digits. A hash is `sha256:` and the 64 lowercase hexadecimal
digits of the content's SHA-256. A blob is kept only once its bytes are checked: written to a
file of their own in the store and hashed as they are written, the file moved to its name only
when both their count and their hash are the blob's, so that no reader finds one half written
or wrong. Bytes that are not the blob's leave nothing behind, and a hash of another form, which
could not be checked, keeps nothing.

A member keeps its store in its start file's `state_directory`, under `blobs`. Each blob its parts
read that another member holds, as the coordinator says (`mag_by::Holding`), and that its store
lacks, it fetches on the job's channel to the holder: dialled at the address its own start file
gives the holder, if it gives one, and otherwise where the coordinator announced it. It fetches
in the order its runners need the blobs: first the weights of every part placed on it, then the
job's items as its runners will take them, the pending items in order for a part that runs
through every item, and for a copy of a part whose copies share the items the batches given to
its copies here, in the order given; an item no copy of the member was given is not fetched. It
asks for each by hash (`mag_by::Fetch`), 8 asks unanswered at once, so that the link does not
stand idle a round trip between two blobs, and keeps what it is given only once the count is the
one the coordinator said and the bytes hash to the blob's. A blob not given, or failing its
check, is said, and asked for again after a wait that doubles from 250 ms to 2 s, for as long as
what is placed on it names the blob. One that came and could not be written to the store, as on a
full disk, fails the part that needs it, and the job with it, saying why: left waiting, the job
would keep its devices for as long as the disk is full. A copy goes on under the version it has
while the next cannot be kept, and fails once a result made under its own would not be taken. With
nothing to fetch, the member waits until it is told more: what
is placed on it, or a batch given to a copy. The member times each round of asks from its first
ask to the last blob it kept, and says the bytes kept over those seconds, across every round, as
its fetch rate each time it joins (`mag_by::Member::fetch_bytes_per_second`). A program that has
fetched nothing yet times a probe instead: once a program, before its first join, its control
channel open, it opens a probe channel to the coordinator (`mag_by::PROBE`) and asks for
`member::PROBE_BYTES`, 8 MB, that the coordinator makes (`mag_by::Fetch::Probe`), and times them
from the ask to the last byte read; it keeps none of them, and its join states that rate. 8 MB as
agreed with the designer: an ask costs about 48 ms, so on a link of 15 MB/s the probe measures
13.8 MB/s, 8.3% low, and the first join waits 0.58 s more on a direct link, about 2.9 s more
through a relay of 2.8 MB/s. The probe's rate stands until the member's own rounds have kept at
least its bytes, and from then the rounds' rate, as below, never the two averaged. A probe that
fails, or takes longer than `member::PROBE_WITHIN`, 30 s, the member says in a line, and joins
stating no rate, until its rounds have kept blobs. A dial again probes no more, and states the
rate the program has by then; the coordinator probes nothing of its own. The probe measures the
link to the coordinator, not to the member a weight will come from: one figure for every link,
the one the pool already prices every fetch at, its source now named. A program started again is
a new program, and probes again: within its grace, its devices held still, its join stating
another rate than the pool holds, and nothing else new, is written as its report, its devices
held already, so that a rate weighs no move. While joined, after a round that kept blobs, it says
the rate again
(`Control::FetchRate`) when it is its first or has moved by more than a factor of 2 either way
from the one it last said (`member::RESTATE_FACTOR`: within it, the 100% band the pool gives a
fetch's seconds holds a stale rate's error), and it joins again stating the one it last said. The
coordinator writes that word as the member's report (`Change::Report`), the member as the pool
holds it with the new rate, which weighs no move of a running job onto another device as a join
does (a spread onto a device freed and not yet weighed it weighs, as any run does); so a member that
joins again as the pool holds it writes no join, and a coordinator started again is not followed
by a move for a rate. The pool prices a move that has it fetch at that rate. The holder gives
a blob only to the member the coordinator named its reader for that job, announced at the blob's
`keep` or above, and says why it does not. After each join the coordinator tells the member every
blob it knows kept above the member's trust (`Control::Drop`), but one a part placed on it reads
now, of a job live at a lower level from before the blob's was raised: a member that joins lower than
before, its start file or the coordinator's saying so, says which of them its store holds
(`Control::Dropped`) and removes them, and the ledger records that it held them
(`Change::Dropped`, with its trust now). Said before they are removed, the record is lost only if
the control channel fails then, which the member says on stderr with the blobs' hashes. A member with no state directory keeps no blobs, and
says so when its parts read some.

## Running parts

The coordinator tells each member running a part of a job the job's work (`mag_by::Work`): its
graph, each input's items by hash, and the items pending, those with a result still missing when
the job's arrangement last changed, and that arrangement's number (`Work::arrangement`): the place
in the ledger of the entry that last changed where the job's parts are, or that began its runners
again, so the same on every member told it, greater for each later arrangement of the submission,
and the same again from a coordinator that took up the ledger. Each part runs on the member of its
device, or of its first copy's, but a part whose copies share the items.

**A program started again** has lost what its runners held: what they counted, the item in flight
among it, and what the senders upstream dropped once it was counted, which nobody sends again
within one arrangement. So a member says, as it joins, what it runs (`Control::Join`'s `runs`):
for each job it holds a live runner of, the submission and arrangement it runs under and the parts
it runs, none for a program just started. The coordinator weighs that against where the ledger
places the jobs' parts on it as it joins, and the ledger wins on where parts are (mag.md 8.8):
- a member that runs a job under an earlier arrangement missed a word, and is told the ledger's,
  as after any join; one that runs a job the ledger does not place on it is told so, and stops it;
- a job the ledger places a part of on the member under an arrangement it runs no runner of
  begins its runners again: the coordinator writes an entry for it, the loop not running on it and
  no part moving, and the job's arrangement number becomes that entry's place. Every member's
  runner of the job is replaced, its pending items are worked out again, and each item without a
  result runs again from its first part, its result counted once; but a copy that shares the
  items, or a learner, on another member runs on, and the items it holds run once;
- a job with a part there that holds state has lost it, and ends as failed, though the member's own
  join, as with a device more, has placed its other parts otherwise since;
- every difference is written (`Change::Differs`, ledger version 3), and only the second changes a
  number (`Event::Differs` names the jobs it began again).

So a member's program killed while its parts run and started again within its grace, its devices
held already, has its jobs begin again under a new number, and they end. The coordinator does the
same at its own start for each job with a part on its own devices, as its own runners are all new
then; a job with no part there keeps its number, and no runner of it starts again. A control
channel cut and dialled again, the program alive, says its runners live, and nothing is written.

**Copies sharing a job's items** (mag.md 8.8, rule 3). A part placed as copies whose every edge
in is from an input of the job and every edge out is a result has its copies share the items:
each copy is one device, with a runner of its own on its member, which pulls a batch of items from
the coordinator on its control channel (`Control::Pull`) and is given them as runs
(`Control::Given`). It runs each batch in increasing order, its inputs read from its member's
store (each copy's member is a reader of the job's inputs) and each result sent to the
coordinator, and pulls the next batch as soon as it begins one: it holds two, so that the next is
given, and its items fetched, while it runs this one. The coordinator's queue gives a
pull the first `b` items without a result that no copy holds, `b = max(1, min(⌊2 s / t⌋, ⌈free /
(2 × copies)⌉))`, `t` the mean of the last 8 steps of the part by the copy's member, and 1 before
its first: a slower copy takes fewer, and the batches shrink as the queue empties. With none free,
a copy whose every item has a result is given items another copy holds, those given out first
first, one at a time, and the first result is counted, once; a pull with nothing to give is held
until there is. The queue is made from the items without a result when the job is placed, when
its arrangement changes, and when a coordinator takes up its ledger: a pull or a batch under
another arrangement is void, and nothing of the queue is in the ledger. A runner whose part, device
and copy number are the same in both arrangements runs on: the queue made at a change of arrangement
keeps the items out to it that were, the item it runs ends, its result counts, and what it says from
then on it says under the arrangement now, a pull not answered yet among it. So a member that leaves
or joins costs the others' copies nothing. Each pull says what its
copy holds: the items given it that it has not run, and those it ran whose results the coordinator
has not said taken, which its outbox still holds. So an item is not given again while its result is
on its way, however many pulls that takes; only an idle copy, with no item free, runs one again that
a slower copy has out, its result on its way or not. An item the queue gave the copy that the pull
does not name, and that has no result, comes free again, so a `Given` lost with a channel, or a batch
a member's program started again no longer has, is given again; an item it names that is free is
out to it, so a coordinator started again learns from each copy's first pull what is still out.
While the coordinator is down, or its control channel is, a copy finishes the batch it holds,
about 2 s of its own steps, then stands idle until its member has joined again, when it pulls
again (mag.md 8.8, rule 3): that idle time is what the batch's size costs. A part placed as copies
with an edge from or to another part runs on its first copy alone, through every item.
A device may hold more than one copy of such a part (`Arrangement::counts`, J11): each is a runner
of its own on the member, numbered from 0 on its device, and pulls, is given and says its steps as
that copy (`copy` in `Control::Pull`, `Control::Given`, `Control::Stepped` and the ledger's
`Change::Step`, left out for copy 0, so a word of one copy is the word before it). The queue holds
each copy's batches apart.

A result is counted to its sender (`Taken`) only once the ledger line that counts it is synced:
until then the sender's outbox holds it, so a coordinator killed before that sync is sent it
again once the member joins it again, the member's runner having gone past its item.

A member runs its parts of a job one item at a time, in the order of the job's edges: each part
after every part with an edge into it. A part's inputs, in the order of its edges in, are the item
of each input it reads, from the member's store once fetched, and what the parts before it made for
the same item; its outputs, in the order of its edges out, go to the part each enters, within the
member or on the job's channel to the member running it (`mag_by::Tensor`, its `step` the item and
its `arrangement` the number its runner runs under), and a result to the coordinator. An input's
item is a tensor of the edge's dtype with one dimension. A member sends what an edge carries only to
a member announced at the edge's level or above, by the same check as a holder giving a blob; it
waits while it may not, and tries again. It takes what is sent to it only from the member running
the part it comes from, for a part it runs, at an item of the job, of the edge's dtype and size. A
tensor for a part it judges first by its arrangement against the one it is told for the job: made
under an earlier one, it is counted at once and dropped, its sender's runner being one the
coordinator has replaced; made under a later one, this member is not told it yet, and refuses it
until it is told, as below. Anything else it refuses, once it has waited 2 s to be told what would
allow it, since the coordinator tells the members in turn: it says why on the channel before it
closes it (`mag_by::Refused`), with the submission it judged by, how many tensors it took on the
channel before the one it refuses (`taken`), and whether a word from the coordinator could lift it
(`until_told`), as one could for a job not placed here, a part not run here, a sender not running
the part it names, or a later arrangement. It says how many tensors it has counted on the channel
(`mag_by::Taken`), and the sender holds each tensor until a count covers it. A result, and a tensor
for the item the job's runner on the receiver is on or an earlier one, it counts as it takes it; a
tensor for a later item waits uncounted in the mailbox of the job's arrangement, and is counted once
the runner reaches that item. The counts are always of the first tensors sent on the channel. A
channel that ends first, refused until told, or lost, is opened again after a wait that doubles from
250 ms to 2 s, and what it held is sent again in its order, for as long as what is placed on the
sender sends that edge to that member; a tensor whose edge goes elsewhere now is dropped, and said,
and its item runs again when the job is placed again. A refusal no word lifts, judged by the
submission the sender runs, fails the part that made the tensor refused, the one sent after the
`taken` it names, at its item (`Control::Failed`, below). What the sender holds for that member is
dropped, rather than sent for ever; a refusal judged by another submission, by a receiver told of
the sender's later, is sent again. A sender holding 128 tensors, or 64 MiB of them, for one member
waits before its part makes more; a tensor larger than 64 MiB is held alone. So what a receiver
holds ahead of its runner is bounded by its senders' outboxes, 128 tensors or 64 MiB from each: a
channel on which more is sent uncounted than an outbox holds is refused for good. Nothing the item
at hand needs is held back, however large: two tensors of one item larger together than 64 MiB both
arrive, in whatever order they are sent. The bound holds across a change of the job's arrangement
too: a mailbox is one arrangement's, by job, submission and arrangement, and a member told a new
arrangement closes the old one's, which counts what it kept uncounted and drops it. A runner that
ends, done, replaced or stopped on its notice, gives what it holds up to 1 s to be taken first. A
count lost with its channel has a tensor sent again: a result is counted once, and, since within one
arrangement a runner only goes forward, a tensor for an item its runner passed or took, or one held
for it already, is counted at once (or with the one held) and dropped. A member told a change late
loses nothing: what its senders made under the new arrangement is refused until it is told, and sent
again, and its old runner takes none of it. A runner starts again at the first pending item,
whatever the one before it reached. Each step it says how long the part took
(`mag_by::Control::Stepped`). A step that gives a value on the device may return before the device
has done its work, which the next step to wait on it pays for: the sum of a member's steps is its
time an item, but one step's seconds are not its part's own. So a runner settles some items: its
first item makes the device's kernels and is settled in none; the next eight are settled
(`mag_mortar::TRIAL_STEPS`), and after them one in every 32. In a settled item it waits for the
device before the item's first step, outside the step's seconds, and at the end of each step that
keeps a value on the device, inside them: for the work its own thread gave the device, on which its
units step (`dash_mag::synchronize`). A step is said settled, its seconds its part's own, where
nothing of the runner's was queued on the device when it began and what it made was done when it
ended, whatever its unit: a step that brings a value back to host memory for a unit that takes host
values pays for what was queued, and is not settled outside a settled item. A job whose units take
and give host values alone has every step settled but its first item's. The pool measures a part by
its settled steps, and prices a device's parts of a job together at what their steps take an item
past the runner's settled window, the first item and the next eight (`mag-mortar`'s module doc).
Whole on one RTX 5070 Ti, the recipe's ResNet-18 in ten parts runs at 118 items a second with
nothing settled, 86 with every item settled, 114 with one in 16 and 115 with one in 32 (the recipe's
README, "The chain").

The coordinator keeps each result by hash in its store and counts it once, by the part that made it
and its item (`Change::Result`, ledger version 3): one sent again is said, and not counted. Each
step a member says it ran is written too (`Change::Step`), one entry for each step attempted, a step
run again included, with the device that ran it and the arrangement its runner ran under, so that
the pool measures a part's rate on the device that ran it; a step said of a device its member does
not hold is dropped; a member that leaves says every step its parts ran before it says it leaves.
Once the steps a member said on its control channel are written and synced, the coordinator tells it
how many (`Control::Recorded`). The member keeps each step until it is told so, and each it ran with
no joined channel to say it on, as while the coordinator is down, and says them all again when it
joins again, before any it runs after; the coordinator records a step said again, the same word of
the same device under the same arrangement, once (mag.md 8.8, rule 4). What a member keeps so is not bounded: some tens of
bytes a step, for as long as the coordinator is away. The coordinator holds the steps it recorded of
each job, to know one said again, for as long as it holds the job, as it holds its results. Steps
and results are the many lines of a running job, and nothing is answered on them, so they are not
synced one by one: the coordinator hands them to its ledger's writer once no event waits, which
syncs the results' blobs first (on Linux with one `syncfs`), so that no line on the disk names a
blob that is not. A crash loses only the steps and results since the last sync; such a result's
item runs again, and is counted once. A job is done only once its `Change::Done` is synced, with
every result before it.
When every result of every item is in, the job is done, and ends: `Change::Done`, its end with its
reason, and the members are told it is no longer placed. A part that fails, its unit not made or
refusing a step, its outputs not what its edges carry (a shape that does not fill its bytes among
them), or an item it reads unreadable, stops its runner, and its member says so (`Control::Failed`),
and again after each join, once told what is placed on it, while the job is placed as it was. Taken
only from the member the part runs on now, and of a runner started on the job's arrangement now, at
one of the pending items it was given (the word says its places and its arrangement's entry, so that
a runner a raise of copies stopped, on the same places, is not taken), the job ends as failed,
`Change::Failed` with the part, the item, the member and why, its devices free and its results
counted so far kept.
`status` names it failed with the reason, `door result` refuses it with the reason
(`DoorRefusal::Failed`), and nothing of it runs again unless it is submitted again. A coordinator
that takes up the ledger counts the results in it: a job running when its coordinator stopped runs
only the items without a result, and a job done before keeps its results for the door. When a job's
arrangement changes, its pending items are worked out again, and each member's parts of it stop at
their step boundary and run again on those. So a part placed again, after its member was taken back,
runs the items without a result again, and only the step in flight is run twice, and counted once.

The door refuses a submission whose job cannot run one item at a time: edges between parts that
make a cycle, two edges between the same two parts, a part with two results, no result, or inputs
with different numbers of items. What a loop's rollouts send its learner is their result, so a
learner need have none. It refuses a job whose loop is not built (see "Not built yet") with what is
not.

A loop (graph version 4, M-2) is a replicable part, the rollouts, whose results an atomic learner
takes K at a time, at most `stale` versions old, and gives a weight of the rollouts its next version
each step. The rollouts' copies run their items one at a time, and send their results to the
coordinator, which holds them. A copy is given an item only while the results held and those being
made are together fewer than K while the learner steps, and than `stale` times K while it waits for
results: more would only be older when they are taken. Those whose results are on their way count as
being made, so with a staleness stated none of several copies is given one while it has its share
out, (`stale` − 1) × K among the copies and 2 at least. So up to (`stale` − 1) × K / 2 copies whose
results are long on their way, or never come, leave the others enough to fill a batch: the loop goes
on at the others' pace, a batch the learner's step longer at most. With more of them the loop goes
at theirs, and stands still where their results never come, until they leave. Two copies of one
member are never both given the same item.

The learner pulls, and is given K results as one blob, the oldest version first, the
`Control::Given` naming the blob by its hash (`batch`). The blob holds the results' bytes, one after
another, and then the version each one's step ran under, 8 bytes each, little-endian. That version
is the coordinator's word: the one the ledger names for the step that made the result, and not for
another of its item's, which near a job's end may run on two members. By it the coordinator judges
how old the result is, and the learner's unit is told it before its step (`Unit::versions`), so that
what it computes again of a rollout it computes under the version that made it, whatever the result
says of itself. Each result's `Change::Result` is written as it is taken; one more than `stale`
versions old is written `Change::Stale`, and its item runs again under its own seed. A result whose
step named a version the ledger does not have is judged by none: it is not held, the log says so,
and its item runs again.

Each step the learner sends the next version, which the coordinator keeps and writes
(`Change::Weights`), and tells each member that runs a copy of (`Control::Weights`). The learner's
next batch waits until that version is written, as its next step runs under it. A member fetches the
latest, one at a time and none superseded meanwhile, keeps its copies running under the version it
holds, and changes at an item's boundary: the items' bytes and the learner's batches are fetched
beside a version's, and wait for none of them. Only a copy whose version is too old already for its
result to be taken, as one begun late in the loop on the weight the job was submitted with, waits
for a later one. Each step says the version it began under and its item's seed, and the learner's
step the items it took (`Change::Step`), one heard after the job's end too. Each time the
coordinator gives a member every byte of a version it writes `Change::WeightsGiven`: a version given
a member twice, as when a channel is cut under the first, is seen to be.

A copy's member that leaves loses the item it runs, which runs again on another copy, and the
learner runs on where it is. A learner whose member's channel is cut pulls again once it has joined
again, and is given the same batch if the one before was lost. If its member leaves, or its program
begins again, its state is gone with it, and the job ends as failed; and each pull says how many
steps the learner's runner has run, so that one begun again for any other cause is known for one,
and ends the job too. A copy whose items and version's lag, measured, break the device rule is taken
off, and the record says so (`Removal::Late`). `MAG_MAR_VERSION_LAG`, in seconds, makes a member
wait that long once it holds a version before its copies run under it, for a test to stand for a
fetch over a slower network.

## The member program

The host starts `mag-mar` on each member, with the environment variable `MAG_START` naming its
start file (`mag-by`'s `Start`):

    MAG_START=/etc/mag/server.json cargo run --release -p mag-mar

- **It loads its credentials** from the certificate and key files the start file names, and
  refuses a key file its group or others can reach.
- **It binds its `listen` address**, where the other members are to dial it. A start file with
  no `listen` gives a member that only dials, as one behind address translation does.
- **It joins.** Unless it is the coordinator, it dials the coordinator at the address its peer
  entry gives, and opens a control channel: a channel for no job, `mag_by::CONTROL`, the empty
  name, which no job may have. On it, it says `mag_by::Control::Join`, with itself as its start
  file describes it (its trust and its `give_back_seconds`, as the host wrote them) with the
  units this program carries (`Member::units`, ledger version 3), what its devices offer, and
  the port it answers at, if it answers; the pool places on its devices only parts whose unit it
  carries; the coordinator announces it at the
  address the channel came from, with that port. The offers are those the start file's pool
  gives for its devices, until the member measures its own. The coordinator answers
  `mag_by::Control::Joined` once the join is in its ledger. While the coordinator cannot be
  reached, it dials again, after 250 ms, then twice as long each time, up to 2 s.
- **It joins again.** When its control channel ends and it is not leaving, as when the
  coordinator stops or the network between them fails, it runs on, dials again the same way, and
  joins again, offering the devices it still holds. A coordinator that comes back, or one that
  takes up its ledger, takes it back in with them. A join the coordinator refuses for good, which
  it answers by closing the channel without `Joined`, it does not make again: it stays out of the
  pool until the host ends its lease. After SIGTERM it dials no more.
- **It is told what is placed on it, and takes a job's channel only as that says.** After each
  join, even if nothing is placed, and whenever it changes, the coordinator says
  `mag_by::Control::Placed`: every job with a part on this member's devices, where each part is,
  and the members holding those jobs' other parts, each with where it answers and the serial of
  the certificate it joined on, and its trust; and the blobs its parts read, each with the member
  holding it, which is the coordinator for the data handed in at the door. A job's items are said
  once on a channel, with the first word that holds its submission's work, and a whole input's
  items held for one reader as one `ItemsHeld`; the words after it give the pending items as runs
  (`WorkTold`), and the member reads them against the word before. So the word for a job of
  100 000 items read by one member is 7.4 MB the first time and about 1 KiB after it, where it was
  24.3 MB every time (`a_placed_word_after_the_first_does_not_grow_with_the_items`, 2026-12-03).
  The coordinator is told,
  for the blobs it holds, which member's part reads each, and takes that member's channel for the
  job though it holds no part of it. So a member that joins again keeps nothing of a job ended while
  it was away. A channel another member opens for a job is taken only if the job is placed here,
  that member holds a part of it, and it opened the channel on the certificate it joined on; any
  other is refused as it opens, told why as a refusal a word from the coordinator could lift, and
  closed. A control channel to a member that does not coordinate is cut short as it opens, and a
  probe channel refused and closed: only the coordinator serves a probe. On a
  channel taken the other member fetches blobs, or sends what an edge carries, each only as what
  this member was told allows; anything else is refused, said why, and the channel closed. What it
  was told stands while the coordinator cannot be reached.
- **On SIGTERM it gives back.** It stops its parts at their next step boundary, then says
  `mag_by::Control::Leave`, closes its way of the control
  channel, and waits for the coordinator to close the other way, the sign that the leaving is
  recorded. A close of its own way that fails, as when the coordinator has closed both ways
  already, does not change that. Then it exits 0. With no control channel open, before it joined
  or after the channel ended, it exits 0 at once.
- **Its `give_back_seconds` hold whatever any peer does.** The signal sets a deadline on a thread of
  its own, a tenth of the time before its end and never more than 1 s before it, and at that
  deadline the process exits 0, wherever the program is waiting: on a coordinator that stopped
  answering, on a dial that has not opened, or on a step that is longer, whose work it leaves on the
  device. The coordinator's deadline ends it the same way. No library's exit handlers run then: the
  HIP library's shuts its runtime down under a step that waits for the device, which crashed the
  process (on a Radeon 890M, 10 times of 10). Nor is the program's own standard output flushed: a
  unit that prints there without ending the line, or through a buffer of its own, loses what it has
  not flushed. A link's keepalive cannot promise the time, since TCP does not probe while data is
  unacknowledged.
- **What it does goes to standard error**, a line at a time. It exits 2 when it cannot start:
  `MAG_START` unset, a start file that cannot be read or is refused, credentials refused, an
  address it cannot bind, an argument it does not take, or, as coordinator, a door another
  coordinator serves or whose path is too long, or a ledger it cannot begin or take up. It
  exits 3 when, as coordinator, it could not write a line of its ledger.

The library entry is `mag_mar::program`, which `mag-mar`'s binary calls with the built-in units
and a program of your own with yours: it takes SIGTERM as its notice (`member::Notice::sigterm`,
on Unix), reads the start file and calls `mag_mar::member::run` with the units.

## The coordinator

The member a start file names as `coordinator` dials no one. It runs the coordinator, in the same
program (`mag_mar::coordinator`):

- **It begins a ledger, or takes one up**, at the start file's `ledger`. With nothing there, the
  pool (`mag_mortar::Pool`) begins with the coordinator's own member and devices, at the time it
  starts, in seconds since 1970, and the ledger's header is written and synced before any member
  is taken. A ledger already there is one a coordinator left when it stopped, killed or ended,
  and this one takes it up (`coordinator::take_up`):
  - **Written by this version of `mag-mortar`**, it is replayed (`Pool::replay`), each record
    checked against the one logged, and appended to. A record that differs, or a change the pool
    refuses, is a defect: the program says which entry and exits 2, and the ledger is left as it
    is.
  - **Written by another version**, or by one that did not say (a ledger of version 1), it is
    read for its facts alone: the members, the devices that joined and have not left, and the
    jobs submitted and not ended. It is copied beside its place, at the first free name with
    `.1`, `.2`, ... added, and a new ledger takes its place whose header names the copy as the
    ledger it follows (`Pool::follow`), with each job it held submitted again, placed afresh
    and waiting from 0. The new one is written beside its place, with `.new`, and renamed in, so
    that, stopped at any point, the old ledger is still at its place.
  - **A last line cut short**, the one a coordinator was writing as it died, was never
    acknowledged: it is dropped, the program says so, and the file is cut back to its whole
    lines before anything is appended.
  - Anything else at that place, a file that is no ledger, is refused and left as it is.

  Its own devices then join again as a member's do (below), its runners all new (a job with a
  part on its own devices begins its runners again, as under Running parts), and every other
  member the ledger holds a device of is awaited for its grace.
- **One coordinator on a ledger.** While it writes the ledger, the coordinator holds a lock on
  the ledger's path and `.lock`, a file beside it that is never removed. A second coordinator on
  the same ledger, even at another door, is refused, with exit status 2, and the ledger is left
  as it is.
- **It takes a control channel from any member of the pool.** `Link::accept_any` takes whoever
  holds a certificate the pool's authority signed naming exactly one member, and reports that
  member. A member that joins later than the coordinator began is named by nothing the
  coordinator was told, only by its certificate. A channel for a job is taken or refused as what
  is placed on the coordinator's own member says, as any member's is (below).
- **It checks a join.** The member a `Join` names, and the member of every device it offers, must be
  the member the certificate names. That member may hold no other live control channel, and may not
  be the coordinator itself, nor join on a certificate it left on: its lease ended there, and the
  host gives a new lease a new certificate. Each lease's end is in the ledger with the certificate's
  serial (`Change::Ended`, ledger version 3), written with the leave, so a coordinator started again
  on the ledger, or one that follows it, refuses them too. A join refused for good, as another
  member's name or device, the coordinator's, or an ended lease's, is answered by closing the
  coordinator's way of the channel without `Joined`, and the member dials no more. A join refused
  for now, of a member that holds another channel the coordinator has not yet found ended, or a
  second join on one channel, ends the channel cut short, unclosed, and the member dials again.
- **It tells each member what is placed on it.** After each event it takes, it works out, for
  each joined member, the jobs with a part on its devices and the members holding their other
  parts (`mag_mar::placed::Placed::of`), and says `Control::Placed` to each whose view changed:
  when a job is placed, moved or ended, and when a member it shares a job with joins or goes. A
  member gone within its grace is left out of the others' views until it joins again, and so is
  refused their channels. What is placed on the coordinator's own member decides the channels
  members open to it.
- **It records a join, then says `Joined`.** For each device offered that the pool does not hold
  as it is offered, a `Change::Join`; for each device of the member the pool holds and the join
  no longer offers, a `Change::Leave`; for a device the pool holds as offered, nothing. So a
  member that comes back is taken back in without a second `Join` for any of its devices. The
  changes are applied to the pool, the new lines written to the ledger and synced, and only then
  does the coordinator say `Control::Joined`. The member is recorded as the coordinator's start
  file lists it, at the lower of the two trusts and the shorter of the two times to give a device
  back, and with the units it says it carries; a member recorded lower than the pool holds it,
  or carrying other units, joins each device again, so that the pool lowers it, or takes its
  units as said, and places again any job a part of which it may no longer run. A member the
  coordinator's start file does not list is recorded at `outside`, whatever its join says
  (below). What the member says it runs is then weighed against where the ledger placed the jobs'
  parts on it as it joined, and any difference written and synced (`Change::Differs`) before
  `Joined`, as under Running parts.
- **A member with no offers is recorded by its report.** `Change::Join` carries one offer, so a
  member that offers none is written as `Change::Report` (ledger version 3), unless the pool
  already holds it as it reports: the pool holds the member, at the stricter of its reports. A
  joined member's fetch rate (`Control::FetchRate`) is written as a report too.
  Such a member holds its control channel, is told it joined, and its leave is answered at once.
- **It runs the loop on a timer while a job waits.** Once `TICK_SECONDS` (10 s) have passed since
  the last change that ran the loop, while a job waits and the pool holds a member, it writes
  `Change::Tick` (ledger version 4) and syncs it, as a report, before any member is told what it
  placed: a job's aging, or a tie with waiting, is weighed with nothing else happening. A step or
  a result runs no loop, so a job stepping without pause does not hold a tick off. A tick weighs
  no move of a running job onto another device; a spread onto a device freed and not yet weighed
  it weighs, as any run does.
- **It records a leave, then acknowledges it.** On `Leave`, one `Change::Leave` per device the
  member joined with is applied, the lines are written and synced, and only then does the
  coordinator close its way of the channel. That close is what the member waits for, within its
  `give_back_seconds`.
- **A member gone without leaving is awaited for its grace.** Its control channel ended without
  `Leave`: the member died, its machine went away, or the network between them failed. Its
  devices stay in the pool for its grace (`coordinator::grace`): its `give_back_seconds` as the
  pool holds them, and at least 5 s. A member that joins again within it keeps them, and nothing
  is written; at its end, the leave of each of its devices the pool still holds is recorded. The
  grace is what the host already gives the member to let a device go after its notice, so the
  pool holds a device it lost touch with no longer than the host would wait for it; and at least
  5 s, more than twice a member's longest wait between dials, so that a member waiting that long
  when the coordinator returns still comes back in time. A member the ledger holds when a
  coordinator takes it up is awaited the same way, from the moment it is taken up.
- **A member cut off stops its parts before the pool places them again.** Each end of a control
  channel says `Control::Alive` (wire version 3) on a thread of its own each half second it has
  said nothing else, so that a quiet channel is not a silent one. An end whose channel has
  received nothing for half the member's grace (`alive::silence`, at least 2.5 s) ends it both
  ways, a send waiting on it with it: the coordinator by the grace its start file gives the
  member, the member by the grace the pool holds it to, never longer, which the coordinator says
  as it joins (`Control::Joined`'s `give_back_seconds`, wire version 3). A word slow to come on
  a live channel is no silence: its bytes are coming. The member then raises the stop of each of
  its runners, which each heeds at its next step boundary, says so, and dials again; it joins
  saying it runs none of those jobs, and the coordinator begins them again. With no channel
  open, its last one ended some other way and its dials not answered, it does the same once it
  has heard nothing for as long; a runner started while it is cut off is stopped at once. The
  coordinator's grace counts from its own end of the channel, so the member has stopped a whole
  grace before its devices are given up, less only a step in flight at the stop: a step longer
  than that, ending after the pool placed its part elsewhere, is the one step that runs twice,
  and its result, made under the arrangement before, is counted nowhere. A member that heard
  nothing yet stops nothing. A
  member killed without warning is the same to the pool, its channel ended by its system at
  once: a grace after, a service's part on it goes to a device left, its items in flight run
  again there and each answered once; or, where none may take it, the service waits, each
  device it is kept off and why in the ledger (`Record::kept_off`), until one may.
- **It serves the door** (below), opened before the ledger is begun, so that a coordinator
  refused its door leaves no ledger behind.
- **On its own notice**, SIGTERM, it records its own devices' leave the same way, closes its
  door and exits 0. Its members' channels end without a close, and their leaves are not
  recorded: they run on and dial again, and a coordinator that takes up the ledger awaits them.
- **A ledger line that cannot be written stops it**, with exit status 3. Nothing after the last
  line written was acknowledged or answered, and the members find their channels cut short.
- **One thread keeps the pool.** Each member's channel and each connection at the door is heard on
  a thread of its own, and hands what it hears to the one thread that holds the `Pool` and the
  ledger, as an event; the door's connection waits for its answer. A member's probe
  (`mag_by::Fetch::Probe`) is the one word it does not hand on: the thread its probe channel is
  served on, as a job's channel the coordinator gives blobs on is, makes the bytes and sends them,
  so that 8 MB sent never stalls the thread that writes the ledger, and nothing of it reaches the
  pool. So the pool takes one change at a time, in the order the events come, and its lines are
  written in that order: a submission while members join is one more event between their joins.
  They are written on a thread of their own, the ledger's writer, which writes and syncs together
  whatever waits, and the coordinator goes on taking changes while a line syncs. What rests on a
  line waits for that line's sync, and nothing else does: each word to a member, its own runners'
  and the door's answers wait, in the order they were made, for the ledger's entries as they were
  when each was made (a member told it joined, what is placed on it, that its steps are recorded,
  a result counted, a submission or an end answered); a copy's pull is answered once the last
  decision is synced (a placement, an end, a join, a leave, a tick or a report, or a step or
  result that moved a job), not the steps and results since, since the items it gives are free
  items of an arrangement already told; and the pool's status, and a refusal, are answered at
  once. A word never goes before one made before it to the same place. The door's requests come on
  a queue of their own, taken before the events waiting, so the door is answered within an event
  however many results wait before it; and a submission's files are read and synced into the store
  on the door's thread, before its request reaches the pool, so that the pool takes results while
  they are. A step or a result that ends no job and moves none changes nothing placed, and the
  pool is not worked through again for it; one that ends a trial by going back moves its job, and
  its members are told at once. The coordinator already took its members' words this way, and a
  lock around the pool would add nothing.

**Not settled: the trust of a member that joins later.** A member the coordinator's start file
does not list is known only by its own join, and a machine holding a certificate the host meant
for `outside` could say `owner`. Either the host writes the trust into the certificate it signs,
and the coordinator believes nothing the member says, or such a member is trusted at `outside`.
Until that is settled, the coordinator takes the second, which cannot place data where it should
not go. `coordinator::recorded_member` is the one place either answer changes.

## The door

The coordinator serves the door, a Unix socket at its start file's `door`. A command run on its
machine, with the coordinator's start file, asks the pool there:

    MAG_START=workstation.json mag-mar door status
    MAG_START=workstation.json mag-mar door submit GRAPH.json [--stamp STAMP.json] \
        [--service] [--item INPUT FILE]... [--weight FILE]...
    MAG_START=workstation.json mag-mar door ask JOB --key KEY [--interactive] \
        [--item INPUT FILE]...
    MAG_START=workstation.json mag-mar door answer JOB ITEM DIRECTORY
    MAG_START=workstation.json mag-mar door end JOB
    MAG_START=workstation.json mag-mar door result JOB DIRECTORY
    MAG_START=workstation.json mag-mar door take-back KIND SECONDS

- **Only the coordinator's user can reach it.** The socket has mode 0600. It is bound in a new
  directory of mode 0700 beside the door's path (the path and `.new`), made 0600 there, and only
  then renamed to the door's path, so no one else can reach it at any moment. On its notice, the
  coordinator removes it.
- **One coordinator at a door.** While it serves the door, a coordinator holds a lock on the
  door's path and `.lock`, a file beside it that is never removed. A second coordinator is
  refused, with exit status 2 and before it begins a ledger, when that lock is held or a socket
  at the path answers. A socket there that no one answers, as a coordinator killed leaves it, is
  replaced. Anything else at the path is refused and left as it is: it is not a door.
- **The words are `mag-by`'s.** The command writes one `DoorRequest` as a line of JSON, and the
  coordinator answers with one `DoorAnswer` as a line of JSON, and closes.
  - **`submit`** sends the graph file's graph, with the stamp in the stamp file, a `Stamp` as
    JSON such as `{"by": "ops", "priority_ceiling": 2}`. With no stamp file, the stamp bounds
    nothing. The coordinator applies `Change::Submit` to the pool, writes its line to the ledger
    and syncs it, and only then answers, with the loop's record and where each part is, on a
    device or waiting.
  - **The data a job reads** goes with `submit` as files on the coordinator's machine, which the
    coordinator reads into its store of blobs (its start file's `state_directory`, under
    `blobs`): `--item INPUT FILE` once for each item of an input, in order, each a safetensors
    file of one tensor, of the dtype the input's edges carry and the input's `bytes`, every item
    of an input of one shape; the coordinator keeps the tensor's bytes by their hash, the items
    synced all together before the submission's line is written, and records the input's dtype
    and shape with them (`InputItems`), so that a part reads each item as a tensor of that shape.
    And `--weight FILE` for each weight the graph names that the pool does not hold, as its
    bytes alone, which the graph names by their hash. The command makes each path absolute, since the coordinator does not run in its
    directory. A submission that hands in anything must hand in all: items for every input, and
    every weight kept already or handed in. A result kept above the coordinator's own member's
    trust is refused, since the coordinator could not hand it back; so is an input or a weight
    handed in above it, before it is read. Each input's items, by hash, are in the ledger with the
    job's arrival (ledger version 3), so a coordinator started again on its ledger and its state
    directory knows them, and tells the members whose parts read them where they are. A
    submission that hands in nothing is placed as before, and runs nothing: its parts hold their
    devices with no item to read, until it is ended. It is kept so that placement can be tried
    without data; `status` names each such job. Handed no items, it has no end the pool knows, as
    a service has none, so it is, with a service, a job at the door that a squeeze or a stop
    acts on: the Slurm recipe's second scenario (`examples/slurm/contend.sh`) has one stopped
    for a job of twice its priority.
  - **`submit --service`** submits a service: a job with no end, kept with its graph whatever it
    hands in, which runs until it is ended and takes items while it runs (`Change::Submit`'s
    `service`, ledger version 4). It may hand in items, or none. It is never done: its results
    all in, it waits for more, and `status` says so (`progress`'s `service`).
  - **`ask`** asks a service the items given with `--item`, as `submit` gives them, under KEY, which
    the asker chooses: read into the store, checked against the graph and against the items it holds
    (one dtype and shape an input), written and synced (`Change::Ask`, ledger version 4), then
    answered with the number of the first item and how many (`asked`). An item's number is the count
    of the job's items before it. Asked again under the same key, the same items are answered with
    the same numbers and nothing is written, so a request whose answer was lost is asked again as it
    was; other items under a key held are refused (`key_reused`). An ask of a job that is not a
    service is refused (`not_service`). Each member holding the job's parts is told the items
    (`Control::Asked`, wire version 3) before the word that gives them pending; a part whose copies
    share the items gives them to its copies' pulls, one held for want of items answered at once.
    `--interactive` is written with the ask; its items, while pending, are told to members as such
    (`Work::interactive`), and are taken ahead of the rest: by a member whose parts read only the
    job's inputs, at its next item; by a copies' queue, in the next batch it gives. A member whose
    parts take from other members runs an item asked interactively first among those whose values
    have come, and a sender whose window is full sends it in the next slot a step frees, so between
    members it waits behind a step or two, not behind the window; its result then waits behind the
    results already on their way to the coordinator, at most an outbox's window (128). Interactive
    is absolute over the rest: a flood of interactive asks holds a batch back for as long as it
    lasts. Who may ask interactively is the job's stamp's to bound, and nothing else bounds it. The
    coordinator reads an ask's files on its own loop, not on the door's thread as a submission's.
  - **`answer`** writes the results of one item of a job, a service or any other, as `result`
    writes a job's: each `<part>-<item>.safetensors` in DIRECTORY, never over a file there. Until
    every result of the item is in and its line synced, it is refused with how many are
    (`not_answered`), so that no client is given what a crash could lose; an item the job does not
    have is refused with how many it has (`no_item`), and one of a job that failed whose results
    never came as the job is (`failed`). A job ended, or never submitted, has no items to answer
    (`no_job`).
  - **`end`** ends a job by its name: `Change::End`, written and synced before it is answered,
    with the loop's record. A job the pool does not hold is refused, rather than written as the
    end of nothing.
  - **`status`** answers `Pool::describe`: the pool as one virtual device, its members, each
    device's offer, and its jobs, where each is, its priority as held to its stamp's ceiling and
    how long each waiting one has waited; and what the pool asks of its host at that moment
    (`asks`, `Pool::asks`): `wants`, the kind of device it most wants while jobs wait, left out
    when it wants none, and `gives_back`, the members that have held no part for the start
    file's `idle_seconds`, never the coordinator's own. The host polls it and decides; the
    coordinator calls no one. With them, how far each job with data has run (`progress`): how
    many of its results are in, of how many, the jobs done among them; and each unit on each
    device that ran a step of it, its seconds a step predicted and measured over how many steps
    (`measured`, `Pool::measured`). The command's line for a person says which jobs are done, and
    ends with what the pool asks, then a line for each unit and device measured with how far the
    measured mean is from the prediction.
  - **`result`** writes the results of a job that is done as files in DIRECTORY, which the
    coordinator makes if it is not there: each `<part>-<item>.safetensors`, one tensor named by
    its part, of the dtype and shape and with the bytes the part made, never over a file there
    already. The answer lists each file with its part, item, hash, dtype
    and shape. A job not done yet is refused with how many of its results are in
    (`not_done`), one that failed with the part, item, member and reason (`failed`), and one the
    coordinator holds no results of as any job it does not hold.
  - **`take-back`** takes a device back by need: a device of KIND, a `DeviceKind` as JSON such
    as `{"backend": "cuda", "memory_bytes": 17179869184}`, or `{}` for any device, within
    SECONDS. The pool chooses it (`Pool::give_up`): of the devices of the kind whose members
    give a device back within the deadline, the one whose leave costs it least, its jobs placed
    again or left waiting, and the coordinator's own last. The coordinator applies its
    `Change::GiveUp`, with the kind, the deadline and its own name (ledger version 3): the
    device's leave, its record weighing every device that met the need with its loss. It writes
    and syncs the line, so that nothing is placed on it from then on,
    and tells its member on the control channel (`Control::GiveBack`). The member stops its parts
    on it at their next step boundary, offers it no longer, and says so (`Control::GaveBack`); the
    door then
    answers with the device, the record of its giving up, and `given_back`. If the deadline passes
    first, the door answers then, with `given_back` false: the device is the host's at the
    deadline whatever the member says. A device of the coordinator's own it stops offering
    itself. A member whose last device is taken stays a member with none, until the host ends
    its lease; a member that leaves instead gives the device back with the rest. A need nothing
    meets is refused (`unmet`, with the devices of the kind whose members take longer than the
    deadline), and nothing is written.
  - **Taking back by name is not the door's.** The host ends a member's lease with SIGTERM to
    its program, which gives every device back within its `give_back_seconds`, and works while
    the coordinator is unreachable; a take-back by name at the door is refused (`by_name`).
  - A change the pool refuses, such as a graph that fails its check, a stamp with a ceiling of
    0, or a second job of one name, is answered with why, and nothing is written.
- **The command prints the answer** as JSON on standard output, and a line for a person on
  standard error. Its exit status: 0 answered (the job placed, the job ended, the status given,
  a device taken back);
  2 it could not ask (its arguments, `MAG_START`, the start file, a graph or stamp file refused);
  3 the job is submitted, in the ledger, and waits; 4 the door refused the request, and nothing
  was written; 5 no coordinator answered.
- **With no coordinator at the door, the command fails at once**: nothing at the path, or a
  socket no one answers. A coordinator that stops before it answers, as on a ledger line it
  cannot write, closes the connection unanswered, and the command says to ask the status
  whether the request was taken. It waits at most 60 s for an answer, beyond a take-back's
  deadline.
- **A door's path is short.** A Unix socket's path holds at most 107 bytes on Linux and 103 on
  macOS, and the socket is first bound at the door's path with `.new/s` added: so at most 101
  bytes on Linux and 97 on macOS (`door::LONGEST_PATH`). It counts as written, a relative path
  by its own bytes, since the socket's address holds it so. A longer one is refused at start,
  before anything is made, and the coordinator exits 2. A relative path is taken from the
  directory the program runs in, the coordinator's and the command's alike.

## The link

- **One small interface**, `Link` and `Channel`, so that another transport can stand in for the
  first. A member opens a channel to another for one job, or accepts one the other opens. On it,
  each end sends and receives messages, each a header and a body. A channel reports the rate
  measured on it, and a link reports the rate to each member, for the placement loop's cost
  model. Then the channel is closed. Each job between two members has its own channel, so one
  job's words never reach another's.
- **Both ends send at once.** A channel splits into a sending half and a receiving half, each for
  a thread of its own. The two share the TLS session, locked only while records are made or
  read, never while either waits on the socket. So a send waits only for the other end to
  read, never for its own end, and two ends that each send a large body at the same moment both
  finish. A channel kept whole, on one thread, takes turns.
- **The first transport is TCP with TLS 1.3**, on rustls with ring, and both ends are
  authenticated. Each pool has its own certificate authority, which the host holds. The host
  issues every member a certificate signed by it, naming the member. A channel is taken only when
  the other end's certificate is signed by the pool's authority and names the member expected.
  Each refusal is typed: no certificate, another authority's certificate (or one signed by a
  member), a certificate of another member, a version of TLS below 1.3. Either end may dial, so a
  member behind address translation dials out.
- **The messages are `mag-by`'s words**, in JSON in the header. A channel opens with `Open`
  each way, naming the job and the wire version. A tensor is a `Tensor` word, with its bytes as
  the body. The body is written from the caller's buffer and read into the caller's buffer as the
  stream takes it, so a tensor of several gigabytes is never held twice.
- **Who the other end is**: the member its certificate names, and that certificate's serial.
  Every certificate has a new serial, so a certificate issued after a lease ended can be told
  from the one it ended on. Refusing the old one is the coordinator's: a member that left on a
  certificate does not join again on it, while that coordinator runs.
- **Any member of the pool**: `accept` takes only the members a caller expects; `accept_any`
  takes any member the pool's authority signed a certificate for, and refuses a certificate that
  names more than one member, which could stand for either.
- **Nothing waits for ever.** Dialling, the handshake and the opening words share one deadline,
  10 s unless set, and each address a name resolves to is tried in turn while time is left. An
  opening that runs out of it says so, with the time it had and whether this end was dialling or
  answering. The end that answers opens each connection on a thread of its own, so that a peer
  that connects and says nothing holds no other's opening: `accept` returns whichever opening
  finishes first. It holds at most 64 openings at once, unless set; a connection past them is
  closed at once, so that a flood cannot take every thread, and a member closed so dials again.
  On an open channel, TCP keepalive (probes after 10 s of quiet, every 5 s, three of them,
  unless set) finds a peer whose machine went away while the channel was quiet, and a receive
  waiting on it fails. While this end has sent bytes the peer has not acknowledged, TCP
  does not probe, and the system's limit on retransmitting decides, on Linux about 15 minutes. A
  peer whose machine is up but whose program has stopped still answers keepalive. So a link may
  also be given a limit on silence: nothing received for that long ends the channel both ways, a
  send waiting on the same peer with it. It is off unless set, since a job may wait, or take long
  over a step, while its channels are quiet. No bound is set on data left unacknowledged: on
  Linux that bound also cut a channel whose peer was alive but not reading. A control channel is
  never quiet that long while both programs run: each end says `Alive` on it (above).
- **A member's key is its own.** Read from a start file, a key file that its group or others may
  read, write or run is refused, on Unix.

A member's name must be a DNS name in lower case (`workstation`, `gpu-1`), since it is carried
in the certificate as one.

## Making the certificates

The host runs `certs` for its list of machines. It writes the authority's certificate and key,
and each member's certificate and key:

    cargo run -p mag-mar --features issue --example certs -- \
        new pool-certs workstation server laptop

`authority.pem` goes into every member's start file, as `authority`. `authority.key` stays
with the host. Each `MEMBER.pem` and `MEMBER.key` go to that machine, named by its start file's
`certificate_file` and `key_file`. Keys are written readable by their owner alone, and must stay
so. For a member that joins later, or comes back after its lease ended, the host issues from the
same authority:

    cargo run -p mag-mar --features issue --example certs -- add pool-certs rented

A member's certificate is valid for 365 days unless `--days` says otherwise, and the authority
for ten years. Once a member's certificate has ended, the member cannot start on it, and the
other members refuse any new channel to or from it; channels already open carry on, since a
certificate is checked when a channel opens. Before then, the host issues it a new one with
`add`, the same command, and the member starts again with the new files. No other member needs
anything new. `certs help` says the same.

## Measured

`cargo test -p mag-mar` runs two members over loopback, each refusal, two jobs' channels, a tensor
of 64 MiB byte for byte, and both ends of one channel sending 64 MiB at the same moment. Behind five
peers that connect and say nothing, a member's channel opens within a second, by `accept_any` and by
`accept`, and a member joins the coordinator within five, where taking one connection at a time held
each for 10 s; past a limit of two openings, a third connection is closed at once, and a member's
opens once one of the two has gone. The built-in units: `split` giving the same bytes as two rows
and refusing an odd count, `sum` adding `2^24 + 1 + 1` to `2^24 + 2` (in `f32` each 1 would be lost)
and an empty tensor to `+0.0` by its bits, each refusing no inputs, two, another dtype, too few
bytes and too many, and any weight; a unit not carried, by name or by version; and one registered
again replacing the one carried there. Built with `flex` (`cargo test -p mag-mar --features
flex`), the units over tensors on Flex: `linear` on a row, on rows and on rows of rank 3, each
element as worked out by hand, and on no rows, refusing an input that does not end in `W`'s
columns, another dtype and two inputs, and a `W` not of rank 2 or empty, a `b` not of `W`'s rows,
a weight not `f32`, of two tensors, no safetensors file or not there; `relu` keeping what is above
0 and making `-0`, a negative subnormal and `-inf` `+0` by their bits, and NaN NaN; `add` element
by element, refusing shapes that would broadcast, another dtype at either input and a count of
inputs other than two; neither of those two made with a weight; and an offer capped by what the
backend reports, a lower figure kept. And the program as it starts, built for a backend
(`tests/backend.rs`): on the one device listed for it, saying which, its offer in the coordinator's
ledger no more than the backend reports; a second device listed, a device of another backend, on
an index the backend has not (1 on Flex and MLX, 63 on CUDA and ROCm), on CUDA a card that would run
f32 products in TF32 with `CUBECL_CUDA_TF32` unset, and on CUDA and MLX a device in TF32 with the
switch at `1` listed with `f32` or with `exact`, each refused with exit 2 and its reason before it
binds an address or begins a ledger; a device in TF32 listed with `bf16` alone started, saying TF32,
and with the switch at `0` saying nothing of it; with no device listed, none touched, started with
`CUBECL_CUDA_TF32` unset so that on CUDA a card touched would be refused; and a job of units over
tensors handed in at the door, `split`, `linear`, `relu`, `linear` and `sum` over five items with
their weights, all small integers so that every product and sum is exact in `f32`, run on the
member's one device to its results, each the value worked out in integers, bit for bit, and in the
ledger once. The job fails with a part's weights given to its unit in another order, and with
`linear`'s output sent with its input's shape. Of 27 mutants planted by hand, 17 on the three
units' arithmetic and checks, `dash-mag`'s `relu` among them, and 10 on the cap and the start, all
27 failed one of these tests: 25 on Flex, and on CUDA the two Flex cannot see, the start making no
tensor and the offer left uncapped, since CUDA refuses a card that would run in TF32 with the
switch unset and reports the card's memory. Two more on the start pass every test on Flex: a
tensor made with no device listed, which Flex cannot refuse, and the start's tensor made before
the device is chosen, which only a machine with two cards can show. The store: the
SHA-256 of `abc` and of nothing as FIPS 180-2 gives them; a blob of three chunks and 17 bytes kept,
found by its hash and read back, kept again as it was, and kept from a file; too few bytes, too many
and other bytes refused, each leaving no file; and hashes of seven other forms (no prefix,
`sha512:`, upper case, a digit short or over, a letter past `f`, a path) neither kept nor found.
A program of one's own (`tests/own_units.rs`, with the example's units, `square` among them), in
a pool whose coordinator runs `mag-mar` itself: a job of `split`, `square` and `sum` waits, its
place for `square` on the coordinator's device removed for a unit its member does not carry, until
the program joins saying it carries `square`; then each item's result is the sum of its squares,
bit for bit, and `square` ran on that member alone, once an item. The same program as the
coordinator, alone, runs the job on its own device. A program of one's own whose unit, `slow`,
writes down each step it runs (`tests/restart.rs`), every part on its member and none on the
coordinator's device: the coordinator killed once 5 of 40 results are in, and started again on
its ledger at its address, the door answering no one meanwhile (exit 5), the member's parts run on
while it is down, and the job to its end once it is back. Each result is right bit for bit and
counted once across both coordinators; each item's step ran once, so no part was started again;
each step is in the ledger once, those run while the coordinator was down among them; and a job
that waited, its unit no member's, still waits, its time waited kept. A program of one's own whose
unit, `weighed`, holds a weight of 25 MB and writes down each step it runs (`tests/moves.rs`), its
job's three parts each free to move alone on the coordinator's device, and a member stated fifty
times as fast at it joining (J6), its probe dropped on its way so that the pool prices its fetch at
the estimate the cases are reckoned in: joining once one of 40 results is in, it takes the job, the
move's gain more than its cost in the ledger, the rest of the items run on it and the coordinator's
runner stops; joining with at most three items left and a step of 3 s in flight, the job stays,
the candidates that move it in the ledger and not chosen, each charged the step in flight, the one
that moves its first part alone charged the edge it makes cross, and the member runs no step; and
a member that estimates `weighed` (100% band) joining with 70 of 80 items left takes the job on
trial, the trial's seconds in the ledger, and, its steps taking 3 s, the trial ends and the job
goes back, the ledger's record of it holding the rate measured and the choice, the door's status
giving `weighed` on the coordinator's device predicted against measured, and a line said for it.
Each result is right bit for bit and counted once each time. The same program of one's own with
`slow`, a program started again while its parts run (`tests/restart.rs`): a member's, `slow` and
`sum` on it and `split` on the coordinator's device, killed once 5 of 40 results are in and started
again at once, within its grace, writes that it runs nothing of the job, which begins its runners
again on both members; and the coordinator's own, `slow` and `sum` on its device and `split` on the
member, killed the same way and started again on its ledger, writes the same of its own member as it
starts. Each job ends, each result right bit for bit and counted once. Against stand-in members, a
member's program killed and started again within its grace, two of three results in, is written as
running nothing of the job, which begins its runners again under that entry's place: the stand-in
upstream is told the new number and item 2 alone pending, the new program runs item 2 alone, and the
job ends, each result once; a member that joins again with its runner live writes nothing, one under
an earlier number, or running a job not placed on it, is written and told the ledger's, its number
unchanged, and one with no runner begins the job's runners again, both members told the new number,
every item pending, and one offering another device in place of the one its part is on, the join
placing the job anew, writes nothing; a coordinator started again with a part on its own device
writes that it runs nothing of the job, and a member joining after with its runner of the number
before is written and told the new one. Against stand-in members,
a member is told its steps are recorded once they are written, and a step it says again is
recorded once, and one run again, in another time, is recorded again.
These two programs are offered a device of the build's backend, so they run in a build for `flex`,
`cuda`, `rocm` or `mlx` as without one; their binaries read the arguments libtest reads that are in
use, `--skip`, `--exact`, `--list`, `--test-threads` and the rest, and end with 2 on any other, so
that a run never passes by running none of them (`tests/programs_args.rs`).
Built without a backend, it runs the member program as a process of its own against a stand-in
coordinator: the member joins with its offers and leaves on SIGTERM; it exits 0 within
its give-back time when the coordinator stops answering, and when it is still opening its channel to
one that never answers; a start file without `listen` dials only. And it runs the program as
coordinator, with members as processes of their own: two members' joins in its ledger, one entry per
device; a leave on SIGTERM in the ledger as the member exits, within its time, and the ledger
replayed by `mag_mortar::Pool::replay` to the same lines; joins refused for another member's name or
device, on a job's channel, as the coordinator, and for a member already joined; an unlisted member
at `outside`; a member with no offers recorded by its report and its lease's end; a member killed
recorded as left; a ledger already there left as it is; and, on Linux, a leave whose ledger line
cannot be written never acknowledged. What is placed: a job of two parts pinned to two members, each
told the job and the other, where it answers and its certificate's serial, and told nothing is
placed once the job ends; a coordinator and a member listening on every interface, each announced at
the address the other member reached or came from; a member that joins again told the job again, and
told nothing is placed once the job ended while it was away; a member whose part reads the items
handed in told each, with the coordinator as holder and among its peers at its trust; a member
program fetching those items from the coordinator and keeping them under their hashes; the probe: a
program's first join stating the rate of its probe, the ledger holding nothing else of it and
neither store a byte, the coordinator probing nothing of its own, and the probe's rate standing
through rounds far short of its bytes; a program whose probe a stand-in refused joining stating no
rate and saying its first round's; a probe a stand-in answers after a wait timed from the ask, and
a dial again stating its rate and probing no more; a probe its member does not read holding neither
the door nor another member's join; and a probe of more than the coordinator gives, of none, or
another word on its channel refused, as is a probe channel to a member that does not coordinate;
the
coordinator giving a blob to its named reader with its bytes in the body, saying why it does not
give one the reader is not named for and keeping the channel open, closing at once the channel of a
member that reads nothing it holds, and cutting short one on another certificate; and, against a
stand-in holder, a member asking only for its own blob and not another member's, not asking again
for one it holds, and keeping neither a blob given short of its count nor one whose bytes are not
the blob's; a member program taking a job's channel from the other member placed with it on the
certificate it joined on, and refusing a job not placed there, another certificate of the same
member, a member holding no part, and a control channel; a member that left refused on the same
certificate and taken on a new one. And it runs the door, the command as a process of its own
against the coordinator with members joined: the status before, a job submitted with its stamp,
placed, and in the ledger as the command has its answer, the status showing it, its end in the
ledger as it is answered, and the ledger replayed to the status the door gave last; a socket of mode
0600 only; a job that waits, with exit 3; a second job of one name, a stamp of ceiling 0 and the end
of a job the pool does not hold refused, with exit 4, and nothing written; a line that is no
request, and one longer than the door reads, answered as unreadable; six submissions at once while
two members join, every line whole and the ledger replayed to the same lines; the command with no
coordinator failing at once, with exit 5, at a path with nothing and at a socket no one answers; an
argument other than `door` refused, with exit 2; a second coordinator at the door refused, by its
lock with the socket moved away, and by the socket answering with the lock removed, its ledger not
begun; a door a killed coordinator left replaced; something other than a socket at the path refused
and left; a path one byte longer than a socket can be bound at refused before anything is made, and
one of exactly the longest served; on Linux, a submission whose ledger line cannot be written never
answered; and the status's asks, with an idle time of 0: before any job, no device wanted and both
members offered back, never the coordinator; a job pinned to CUDA, which no member offers, asking
for a CUDA device of its memory, of a member trusted at `owner` as its input is kept, meeting its
tolerance class and computing its edges' dtype; a job placed taking its member out of those offered
back; and the ledger replayed to the same asks. And taking a device back by need at the door: any
device, with a job placed, the laptop's, holding nothing and offering least memory, given up in the
ledger with the need, the deadline and the coordinator, its record, which the door answers with,
weighing the laptop's and the server's two devices at no loss and none of the coordinator's, whose
member is too slow, the laptop told and saying it gave it back before the deadline, and staying a
member with no device until SIGTERM, when no second leave is written; a device of 16 GiB, the
server's first, which holds the job, at no loss, the server's two weighed, the job placed again on
its second; the ledger replayed to the devices the door shows; a need of a backend no device has,
and one no member can meet in 1 s, refused with exit 4 and the devices too slow, and nothing
written; a take-back by name, of a device or a member, refused; a kind or a time the command cannot
read refused with exit 2; with no other member, the coordinator's own device given up, and not
recorded again on its notice; a member told that says nothing, given up in the ledger as it is told
and the door answered at the 2 s deadline, not given back, its late word only noted; a member told
that leaves instead, answered as given back at once, with its other device's leave and not the first
again; of two devices holding nothing, a member's larger one given up before the coordinator's
smaller one; and, against a stand-in coordinator, a member told to give back another member's device
giving back nothing for it, and only its own.

And a coordinator that stops and is started again. Killed (SIGKILL) with two members joined and a
job placed: the members run on and dial again, the door answers no one meanwhile (exit 5), and the
coordinator started again on the same ledger and address replays its four entries, the members join
again within their grace, nothing is written, and the door's status is the pool as it was before,
the job where it was; the ledger then goes on, and replays to the same lines. A last line cut short
is dropped and said, the file cut back to its whole lines, and the next line follows them. A ledger
whose header says another version wrote it is kept beside its place as `.1`, and a new ledger of
this version follows it, the members and devices as they were and the job held submitted again,
placed where it was, the ended one not, the members joining again with nothing written; started
again on that, it replays it. A ledger this version wrote under a header of version 2 is written
again whole in version 3, its old lines kept as `.1`, and goes on in version 3. Killed after a
member left, and started again, it refuses the certificate the member left on, and takes a new one.
Killed with a job whose items were handed in, and started again on its ledger and state directory,
it knows the job's data and tells a member joining again where the items its part reads are. A
ledger of this version that does not replay, a submission written twice, is refused with the entry,
and left as it is; so are a file that is no ledger, an empty one, a header cut short and lines that
are not text. A second coordinator on a ledger another one writes, at another door, is refused.
Started again with a device of its own offered otherwise and one new, it records both, and a member
that does not come back is recorded as left at the end of its grace, counted from when the ledger
was taken up. A member whose channel is cut joins again within its grace and keeps its device with
nothing written, even past the end of the grace it had; back with another device in place of its
first, the first leaves and the other joins; gone past its grace, its leave is recorded at its end,
5 s, and not before. A member killed is recorded as left only then. On Linux, with the coordinator's
files held by `prlimit` to its ledger's header, a join is never told `Joined`, and the coordinator
exits 3. Against a stand-in coordinator, a member whose channel is cut, before `Joined` or after it,
dials again within 2 s and joins again with the same offers, and one whose join is closed without
`Joined` dials no more, and exits 0 at once on SIGTERM. A member that cannot reach the coordinator
says it dials again in 0.25 s, 0.5 s and 1 s.

`loopback` sends one tensor of any size and reports the rate and the memory the link took beyond the
two buffers:

    cargo run --release -p mag-mar --features issue --example loopback -- 4

A tensor of 4 GiB arrived byte for byte at 1.25 to 1.42 GB/s, on one channel, on an x86-64
desktop CPU under WSL2 that was not idle. The process held at most 104 KiB more than before
sending (2026-11-25, three runs).

`tests/rollouts.rs` runs a loop on a pool of three over loopback, the learner's step 1.2 s, K = 2, a
staleness of 2 and a version's lag of 0.4 s, stood for by `MAG_MAR_VERSION_LAG`: a copy of 0.2 s and
one near the device rule's bound. It holds to what the rules give, however loaded the machine. No
result taken is more than `stale` versions old by its own bytes; an older one is written stale, and
its item runs again. Each result is in the first batch given after it came. A copy a period past the
bound is taken off once its figure settles, recorded as late; one a quarter of a period inside it is
not taken off for its true speed. A copy's member that leaves loses the item it runs, which runs
again on the other copy, and no result it made before.

How long a result waited in the coordinator's queue, from its step's line to the line that took it
or wrote it stale, is printed in mean periods, not held to: the device rule's premise is that the
first batch given after it came takes it (`mag-mortar`'s doc). At its longest it was 0.84 to 1.11
mean periods in 20 runs on a machine at other work. On two CPUs with eight busy loops it was 0.81 to
1.13 in 34 runs of 40, and 2.69 to 2.89 in the six in which no line came into the ledger for 4 s. Of
the copy inside the bound no result came stale in any of the 60 (2026-12-22, the ROCm machine's CPU
under WSL2). Before the copies were held as the learner waits too, not only as it steps, a result
made just after K others waited for a second step, up to 1.49 periods with nothing standing still,
and came stale. That pacing is tested on the coordinator's own code on a virtual clock
(`coordinator/tests/paced.rs`), for its waits and for what it costs a loop of its rate.

## Not built yet

- A measured cost standing in place of a stated one in the loop (step 4c): measured costs decide
  a move's trial alone. The memory a part peaks at, which nothing measures.
- Moving a part with its state, or giving a device back with it: a part that keeps state sends it
  once, after its last item, so a job with one ends as failed when a place of it is taken. A part
  that keeps none, stopped, runs again from the first item without a result.
- The door's own take-back by name of a single device, which SIGTERM cannot say, since it ends
  the whole lease.
- A member cut off from the coordinator writing its parts' state as it stops them: a job with state
  ends, and a part with none, placed again, runs from its first item without a result.
  On the machines (ResNet-18 in ten pieces as a service over the CUDA card, the CUDA machine's CPU
  and the Mac, grace 10 s, so a silence of 5 s), the Mac's member paused with SIGSTOP: for 2 s,
  nothing was cut and nothing stopped, the longest ask 2.8 s as the client timed it; for 30 s, the
  coordinator let the Mac go 15.6 s after the pause began (its silence and its grace, 15 s), the
  service ran on the other two from 15.5 s, and the asks in flight waited up to 15.2 s. Resumed, the
  Mac's member took the words delivered late as heard now and joined again in 0.9 s, its parts
  stopped by what it was then told was placed on it, not by its own silence: a word delivered d
  seconds late moves its stop by d, which a pause longer than half its grace outruns. No step ran
  twice of 2330, and no result was counted twice.
- A coordinator of another version holding each job where the members say it runs, with its time
  waited, rather than placing it afresh: the ledger's words do not carry that, and a pool begun
  so could not be replayed from its own ledger.
- Fetching a blob in pieces, or into a file as it arrives: a blob is held in memory whole while
  it is given and while it is fetched, so a weight larger than a member's memory cannot be.
- A member other than the coordinator holding blobs for others: the coordinator holds all the
  data handed in, and is the only holder.
- Copies sharing the items of a part with an edge from or to another part: its first copy
  works through them all. A part after copies that share the items would wait on the slowest
  copy's batch.
- Of a loop, what the door refuses: two loops in a job, or two learners of one part's results; an
  edge out of the rollouts but their `take`, or into the learner but that one; a learner that sends
  to a part, that gives versions of two weights, or whose result is of `bytes`; and beside
  the loop, a part whose copies do not share the items, a `with` pair among them.
- Batches sized on the three machines: 2 s and 8 steps are constants, which M-1's throughput
  run is to check.
- A second transport over RDMA, which is to wait until a run under Slurm shows the link limiting.
- Interactive items on more than two machines: an item asked interactively during a batch of
  3000 on the pool test had 128 to 141 of the batch's results written ahead of it in three runs,
  of about 2950 left, under the bound the test holds it to, 258: those are results already on
  their way to the coordinator. On two machines (ResNet-18 in ten pieces, seven on the CUDA machine,
  three on an AMD integrated GPU), 100 items asked one at a time took a median of 96 ms by the
  ledger (p95 113, at most 138) with nothing else running, and 87 ms (p95 107, at most 228) each
  asked during a batch of 2000; the batch ran at 44.4 items a second with them and 45.0 without,
  and no step ran twice of 122,100. A copy holding two batches runs both before an item asked
  interactively since. A part that takes from
  two members each running in an order of its own could wait on one for an item the other's
  window holds back: a service's members run in the first member's order, which keeps them
  together, and two first members could part.
- A stopped or squeezed service measured: what it loses (its steps in flight, its runners
  started again) is priced in `mag-mortar` and not yet measured against a service that runs on
  the machines. On the pool test, a service stopped whole for a job of twice its priority keeps
  each item asked, before the stop and while it is stopped, and answers each once when it is
  placed again; the step in flight at the stop is the one that may run twice. A service whose
  chain is divided over three devices is squeezed off the one the score frees for a job of twice
  its priority, onto its other two (`mag-mortar`'s loop 15), the other way it had in the record;
  it answers on two while the job runs, and spreads back over three when the job ends, each item
  answered once. Its coordinator killed with the squeeze's entry handed to the ledger and not
  synced, it starts again with the service over three devices and the job never taken; killed
  with it synced and told, it starts again with the service on two beside the job, where the
  ledger has them, and spreads it back when the job ends. Each item asked is answered once
  either way. On the machines (the service above, and a job of one piece stated at 19 MiB, the
  offers capped so that the chain is over three and fits on two), the loop squeezed the service off
  the Mac when the job arrived, the one squeeze in the record beside waiting, and spread it back
  when the job ended, 228 s later. The job's first step came 1.0 s after it arrived, and the longest
  between two of the service's results was 2.0 s, while the door took in the job's 2000 items; no
  step ran twice of 11,790, and each of the 2979 items asked was answered once. Asks took a median
  of 44 ms by the ledger while the service ran on the two local devices, and 423 ms before and 142
  ms after on all three: the Mac, 111 ms away and fetching at 2.6 MB a second, costs more in latency
  than it gives, and the score, which weighs rate, spread the service back onto it.
- A runner of a service waiting for items asked looks for them every 50 ms (`work::LOOK`): the
  most an ask waits beyond its steps. An item asked with nothing running took 9 ms more at the
  median than one asked during a batch, which this may account for; not measured on its own.
