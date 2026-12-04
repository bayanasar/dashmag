# mag-mortar

The placement library of a mag pool. A host (a person with a list of machines, Slurm, or a home
system) gives the pool its machines and takes them back; it never reads a graph. One of the pool's
machines, which the host names, coordinates: it runs a `Pool`, which places every job submitted to
the pool against the others. mag keeps no server of its own, and this crate does no I/O.

On every change the pool is told (a job arrives or ends, a device joins or leaves) the loop lists
the ways to place the jobs waiting, removes those that break a constraint (memory, a part's
tolerance and dtypes, a pin, a job's need, the devices its host's stamp allows, a unit the
member's program does not carry, and the guard, which keeps data kept at a level of trust off
every member trusted below it), scores the rest
from the costs the devices offer, commits the best, and records every candidate and why any was
removed. A job arrives with the host's stamp, and its priority is held to the stamp's ceiling.
A member's report that lowers its trust or changes its units, or an offer that changes, takes
every job a part of which is no longer eligible where it is off its devices, to be placed again
in the same run: a part never stays where it may no longer be.

An author asks the pool two things before submitting: `describe`, the pool as one virtual device,
and `plan`, the record a graph's arrival would make, with the pool left as it is. The pool keeps
what it was told, with each record, as a ledger: the coordinator is to append each entry, and a pool
comes back from them by `Pool::replay`, which checks every record against the one logged. The ledger
names the version of this crate that began it; a ledger of version 1 replays to the records it
logged. With the `files` feature the ledger is written as JSON Lines, and the `mag` example plans a
graph on a pool described in a file:

    cargo run -p mag-mortar --features files --example mag -- plan \
        crates/mag-by/pools/example.json crates/mag-by/graphs/example.json

What mag covers and what it leaves to the host, on a list of machines, under Slurm and in a home
system, is set out in the workspace README: [What mag covers, and what it leaves to the
host](../../README.md#what-mag-covers-and-what-it-leaves-to-the-host). In short: you write each
part's function and the graph; the placement, the queue of jobs and the priority between them are
this crate's; which machines are in the pool is the host's.

The pool asks its host two things, which the host polls at the coordinator's door; the pool never
calls it. `Pool::wants` is the kind of device it most wants while jobs wait: a `DeviceKind` that
names what a device must be to take a waiting job's parts (their memory, the backend a part is
pinned to, the trust the guard asks of its member, their tolerance classes and dtypes). Each kind
the waiting jobs' parts make, for each group, each replicable part's copy and the whole job, is
tried as one device joining the pool, once for each place its id could sort at among the pool's
devices, and the one the loop would place parts on at every place, for the greatest gain in score
at the least of them, is asked for; of equal gains, the smallest: less memory, then a lower trust,
then no backend before one named. A kind the loop would place nothing on is tried again with twice
the memory, up to the memory of every waiting part: past 500 candidates the loop places part by
part, and may give a device other parts before those the kind is for, and a device last in order
may be given more than one first. The memory asked for places parts, but is not always the least
that would: a larger device may be given a part a smaller one has no room for. `Pool::gives_back`
is the members that have held no part for the host's idle time, longest idle first, never the
coordinator's own. When each member last held a part is kept from the changes the pool is told, so a
replayed pool asks the same, and the ledger is unchanged.

When the host takes a device back by need, at the coordinator's door, `Pool::give_up` says which
device the pool gives up: of the devices the `DeviceKind` admits whose members give a device back
within the deadline, the one whose leave costs the pool least. Each is tried as leaving: the loop
runs as on a leave, placing its jobs again where they fit or leaving them waiting, and the loss is
the score before less the score after, both scored as the loop scores, with every job's rate over
its best rate on the pool as it is, so that losing the fastest device is not made cheap by the
slower best rate the pool would have without it. The coordinator's own devices come last; of
equal losses, the device with the least memory, then by id. Nothing meeting the need is `Unmet`,
with the devices of the kind whose members are too slow. It too is a pure function of the pool's
state and the time of asking, so a replayed pool chooses the same; the leave itself is a change
the pool is then told, `Change::GiveUp` (ledger version 3): the device's leave, with the kind, the
deadline and the coordinator, its record weighing the devices again as they were when the host
asked (`Event::GivenUp`). A replay compares that weighing too; a pool that follows the ledger holds
no device given up.

When a coordinator stops, the one that takes up its ledger begins the pool again from it. Of
the same version, it replays it. A ledger replays only on the version that wrote it, since
another version's loop may decide otherwise, so a coordinator of another version begins a pool
that follows it, `Pool::follow`: from what the old ledger was told, and none of its decisions.
The members, each at the lowest trust and shortest time to give back it was reported with, and
the devices that joined and have not left begin it; each job submitted and not ended is
submitted again, with its graph and stamp, in the order it arrived. The new ledger's header names
the old one, and its entries are those submissions, so it replays by itself. A job this version
refuses is left out and returned with why.

This step runs on offers given as data: no member, network or device yet. It does not probe
candidates, count the time of edges between machines, divide a chain across devices or move a
running job; those come with the steps that measure them. A pool that follows an old ledger
places its jobs afresh, each waiting from 0, rather than holding each where its members say it
runs, with its time waited: no part runs on a member yet, and the ledger's words carry neither,
so a pool begun that way could not be replayed from its own ledger.
