# mag-mortar

The placement library of a mag pool. A host (a person with a list of machines, Slurm, or a home
system) gives the pool its machines and takes them back; it never reads a graph. One of the pool's
machines, which the host names, coordinates: it runs a `Pool`, which places every job submitted to
the pool against the others. mag keeps no server of its own, and this crate does no I/O.

On every change the pool is told (a job arrives or ends, a device joins or leaves) the loop lists
the ways to place the jobs waiting, each part only on the devices it may go on: a constraint (a
part's tolerance and dtypes, a pin, the devices its host's stamp allows, a unit the member's program
does not carry, the guard, which keeps data kept at a level of trust off every member trusted below
it, and the device's memory for the part's group alone) keeps it off the rest. It removes the ways
that break the memory of every part on a device together or a job's need, scores the rest from the
costs the devices offer, commits the best, and records every candidate listed and why any was
removed, and each part kept off a device with the first reason why, for a job only where that
differs from its last record that says. A job arrives with the host's stamp, and its priority is
held to the stamp's ceiling. A member's report that lowers its trust or changes its units, or an
offer that changes, takes every job a part of which is no longer eligible where it is off its
devices, to be placed again in the same run: a part never stays where it may no longer be.

A device that joins may also take a running job (J6). On a join, and only then, each running job
whose end the pool knows (its submission handed in its items) may move one or more of its parts onto
the device that joined, its other parts where they are, or add a copy of a replicable part there. A
move begins the job's runners again, but the copies that stay, of a part whose copies share the
items: a runner whose part, device and copy number are the same in both arrangements runs on. So a
candidate that makes a move scores the job at its rate
over what it has left: its items without a result, over the seconds its progress stops plus the
seconds those items take at its rate there. The seconds stopped are the fetch, to the member it
moves to, of the weights that member does not hold, at the rate that member said it fetched at when
it joined or last reported it (`Member::fetch_bytes_per_second`; a report weighs no move itself), or
at 125 MB a second, proposed, where it said none; an estimate either way, with a band of 100%,
since a member's rate is one figure for every link it fetches on. The rate each member was priced
at is in the record (`Moved::fetch_rates`). The seconds stopped are also the steps already run on
the items without a result by the runners that begin again, as the ledger's steps give their
seconds; they run again; and the steps those have in flight, which run again too: for each member
that runs parts of the job, half a step of the costliest of them there (not of a learner that stays,
which runs on), and for each copy of a part whose copies share the items that does not stay, which
runs on its own, half a step on its device, with a band of the same half. The fetch is charged as a
stop of the whole job, though the copies that stay run on through it, so such a move is priced above
what it costs. The job's rate there
counts the edges between its parts that the move changes, each timed on the side where it crosses
from one member to another: its bytes at the slowest rate of
the members that take its tensors, as a fetch's, and 1 ms (proposed, standing in for a link's
measured latency, which no member states), an estimate. The rate is the model's rate now times the
seconds an item now, with the edges that would stop crossing, over the model's seconds there, with
the edges that would begin to: `rate_now × (1 / rate_now + stops) / (1 / modelled + begins)`. With
no edge changed it is the model's, and the rate now stays the model's, so no other rate changes; a
part moved alone off a device that holds the rest pays for the edges it adds, and two parts brought
onto one member gain the edge they crossed, timed where it crossed. So the move is charged once, and
for the job alone it wins only where the seconds it saves on its items left are more than the
seconds it stops: a job near its end stays where it is. The record gives both figures with their
bands (`mag_by::Moved`); a rate on a device the job never ran on is taken from an estimated cost,
with a wide band. A job submitted with no items has no end the pool knows, as a service has none,
and is not moved onto a device that joins; it gives up copies for a waiting job and spreads back
(below). Its divided chain is squeezed and spread back the same way (loop 15); one that comes to be
on a single device, which holds it whole, is no longer divided and is not spread back, since a
chain is divided only where no device holds it whole. A member is taken to hold a part's weights
once it has run a step of that part, and not once it says it dropped them.

A move onto a device that joins that its fetch alone keeps from paying has its fetch asked ahead
(D, loop 17). Where the candidate the join's run would commit with every fetch priced at no
seconds, scoring above leaving things as they are, is not the one it commits, the record asks the
device's member for the weights it does not hold of each job with an end that candidate moves onto
it and the committed one does not (`Record::fetch_ahead`), while the job runs where it is. The
member fetches them and says so (`Change::Fetched`); the pool counts them held, each fetch of the
device is answered once the member holds every blob of it, and not before, and the loop weighs
the moves onto that device again, as at its join, now at no fetch; it asks nothing then. A job has
one fetch ahead at a time, until it is answered, the job ends, the device leaves or no part of the
job may go there any more, as when the member's trust falls below the weights' keep. What a member
fetched for a move no run then chooses stays held, as anything it holds. The fetches not yet
answered are kept from the ledger alone (`Pool::fetching_ahead`), so a coordinator begun again from
its ledger asks each again of its member when it joins.

Where a move's gain and stop overlap in their bands, the prediction cannot say that it pays, and the
move is made on trial (`Moved::trial_seconds`). The trial may take 5% of the job's remaining time at
the rate measured where it runs (the rate model on its runners' steps, a part's cost on a device the
mean of its steps there once it has 8); where two stops, there and back, are more, the candidate is
removed (`Removal::Trial`) and the job stays. The trial ends with the step that gives each part
moved 8 steps on its new device; past its time, with the job's own step or result once each part
moved has told one step there; or with any change past twice its time; the record of the change that
ends it holds what was measured, each unit on each device predicted against measured, and the choice
(`mag_by::Trial`): going back, weighed as any move from the rates measured on both sides, its own
stop charged and the first not counted again, is made where it pays. A job on trial is moved by no
other join. `Pool::measured` gives each unit on each device that ran a step of it, predicted against
measured.

A device runs a step of each part placed on it in turn, so each part there runs one step in the
sum of their costs. A replicable part's copies that share the job's items (each reads the job's
inputs and gives its results, `mag_by::Graph::shares`) each run so on their device, and the part
runs at the sum of their rates; copies that do not share run on the first alone, as the members
run them, the others holding the part's memory. A job runs at its slowest part's rate. So a job
that arrives may share a device a running job holds: the score weighs the running job's slowing
at its priority against what the new job gains.

That sum is not what a shared device does: two whole ResNet-18 jobs on one CUDA card overlap their
steps, each at about 0.7 of its rate alone where the sum gives each 0.5. So the pool keeps each
part's steps by the other jobs' parts that stepped on its device since its step before
(`Pool::shared`), and where a job's parts on a device share it with the same parts of other jobs as
it was measured beside, 32 steps each past their windows (`SHARE_STEPS`; eight were 10% to 18%
off what the share then ran at), the rate model takes the mean of all of them in place of the
device's summed load, their spread as the band (loop 16). The mean is of every step kept, so a
drift is averaged in, not followed. It counts every step told past the window, settled or not: a
job placed beside the others with 41 items left or fewer (its first step, its window and 32 past
it) is priced by the sum to its end. A record
says, for each job on a shared device in each candidate, which figure it took
(`Candidate::shares`).

A device's time summed over more than one job's parts is an estimate, with `ESTIMATE_BAND`.
Where no candidate scores above leaving things as they are, the best one that places a waiting job
beside a running one at a summed figure, and moves no running job, is made if it is within that
band: its score, each job rated at a summed figure on a device it would try taken at the top of
its band, above leaving things as they are. A job placed from waiting beside running jobs where
any is rated at a summed figure is placed on trial, unless the candidate also moves, stops or
squeezes a running job, when the rates alone of the jobs beside it are not what they then are.
The trial waits for every job there to have its window and 32 steps past it beside the others on
every device shared, at the slowest the sum predicts of a step there or of an item of any job
there, and at most `TRIAL_DEADLINE` times that;
it is judged on what it has then by the score:
each job at its rate measured, at the top of the band of its mean (its steps' spread over the
root of their count), at its priority over its best alone (the job placed at its priority as it
was placed), against every running job it was placed beside at their rates alone before it. Where
that is less, or a need breaks, the job goes back to waiting, and the record of the trial's end
says so with each job it slowed (`Trial::slowed`). A trial with a job there measured beside the
others in fewer than two steps by its deadline, or whose slowed job ended or moved meanwhile, is
not judged, and the job stays.
The figures measured are kept by the pool, and a share judged is priced at what it measured,
however few its steps: a job gone back is placed again, as only its aging can do then, at that
figure, and not on trial. A job on a share's trial may be stopped or squeezed as any running job,
which ends the trial.

A replicable part's copies go on every device that may take it and has room for it. For a job
whose end the pool knows, the loop also lists copies that leave out a device another job holds or
wants, each alone and all of them at once, so the job may take the devices no one else contends
for rather than share a busy one or wait; a job with no end the pool knows leaves no device out.
Where those ways would pass the 500 candidates listed one by one, and one way a job would not,
each job has one way, copies on every device. Once such a device is freed (the job holding it
ends, a leave or a lowered trust takes its part off, a trial goes back, or a move the loop chose
takes a group off it), each running job with items left and a replicable part is weighed, as on a
join, for adding a copy of its replicable parts there (`Move::Spread`): at most `2^r − 1` ways a
device, and one onto all of them for two or more, priced and tried as any move; a job whose sets
pass the 500 has one way a device, a copy of every part that may take one. A device freed, or one
that joined, while the loop is past the bound stays to be weighed on the next run under it, and one
a job on trial may take a copy on, until the trial is over, however it ends: a step or a result that
ends it runs no loop, so `Pool::freed_due` says that a tick is due. Where a learner's rollouts have
lost a device since the loop last ran, the idle devices that may take a copy of them are weighed as
freed too: while the learner was the slower, one more was of no use. A job with no end the pool
knows spreads too, but only onto a freed device that no job holds and no waiting job may use, so
that a device freed goes to a waiting job first; it runs on no trial, since a copy has no edge to or
from another part and can only add to the job's rate there.

A running job with no end the pool knows gives up copies for a waiting job that has nowhere else to
go: every placement of it alone removed or leaving it waiting (`Move::Squeeze`, ledger version 4,
with the copies taken). The loop takes the sets of devices from such a waiting job's own placements:
of each of its placements alone, the devices where what it puts there does not fit beside what is
held there now; each of its parts in copies given one device a copy of it may take, every choice of
one device a part, and past 500 choices each device alone. For each holder not on trial and each
set, its copies on the devices of the set that hold no part's last copy are taken off, each part
keeping one at least; a squeeze is listed only where a waiting job is placed on every device it
takes. So a job that needs two of a holder's devices at once is served as one that needs one, a part
in copies is given one device whatever its priority, and two waiting jobs that want different
devices of one holder are served one a run. Only a part whose copies share the items gives copies
up, or spreads for a job with no end. A job whose end the pool knows is never squeezed. A squeeze,
and a spread of a job with no end, is scored as any move of one: its rate under the candidate, less
its stop as a share of the 60 s of aging, with no trial and nothing to undo it; so a waiting job of
the same priority takes the devices once its aging pays the stop, and the squeezed job gets a device
back only when one is freed.

Where no squeeze, and no other candidate without a stop, places such a waiting job, a running job
with no end the pool knows may be stopped for it whole (`Move::Stop`, ledger version 4): every part
of it waits, its wait counted from 0, and it is not placed in that run. A stop needs the waiting
job's aged priority to be at least twice the holder's (`STOP_BAR`), and a candidate that places the
waiting job whole on a device the holder held; the score then chooses among the candidates, the
stopped job's whole share leaving it. A job placed on a device a stop freed is not stopped itself
for its floor: the longer of 60 s and 20 times what the stop cost (`STOP_FLOOR_TIMES`), the stopped
job's steps in flight at their stated cost, since its weights stay in its members' stores and the
pool keeps no steps without a result for a job with no end. A job a squeeze placed has no floor. So
two jobs of equal priority on one card take turns of 60 s, of priorities 2 and 1 run 180 s to 60,
and a job of priority p behind one of priority q with no end is placed within `60 × max(0, 2q / p −
1)` s, plus what is left of the holder's floor, a run of the coordinator's timer and the step in
flight.

More than one copy of a part on one device (J11): a running job with an end, alone on a device with
copies there of one part that share its items, has their count raised on a tick where nothing else
is chosen, to 2 and then 4 (`Arrangement::counts`, ledger version 4). Its figure at the count it has
must be measured there, alone, 32 steps of each copy past its window; the count raised must not have
been tried there, and the device's memory must hold the copies. A raise predicts no gain, k copies
taking k turns of the device a round, with `ESTIMATE_BAND`, so it is tried as a share is, each copy
for its window and 32 steps past it, and judged on each device by what the copies ran alone there: k
over their mean step, at the top of its band. The 32 steps are each copy's: on the CUDA card, with
four copies of ResNet-18 judged on 32 steps of all four, the trial sent back a count that then ran
22% faster in three runs of five; on 32 of each, in one of five; with the rules below too, in none
of five, four copies running 204 to 220 items a second against 172 to 177 at two. A raise that runs
no faster goes back to the count before and is not tried again; one not judged by its deadline keeps
its count. Its trial goes on where another device of the job's leaves, or loses its copy, and the
copies raised run on, as a learner's rollouts do: it is judged with the copies then left. A count
of a learner's source goes back as well, a count at a time, where an item there
and its version's lag are past the staleness bound (`Removal::Late`), judged once its raise is or
each copy has run 32 steps past its window. Every raise listed is tried, the best by score first,
with no bar against leaving things as they are, even to a count measured there before and not
judged: one copy is priced at its stated cost (one of a learner's source, once measured there alone,
at that) and a count that ran before at what it measured, so the raise is judged on what its trial
measures of both, never on a figure measured beside one stated. A raise begins the copies it adds,
and those already there run on; a part on a device is raised to 2 and then 4, each count tried until
it is judged. The copies of a part on a device are
kept beside each other as another job's parts are (`Pool::shared`), and a part beside k copies of
another's is named with its count (`f×2`), so that a figure beside one copy is not taken for one
beside two. Each copy has a window of its own, and a step is kept once every copy there is past its
window, so that the steps of k copies are k copies running. A step said under an arrangement before,
by a runner its change stopped or a copy that stays and was not told of it yet, is measured nowhere,
as a raise or its going back leaves the part where it was. A copy that stays keeps its trace through
a change that leaves as many copies on its device, and settles a window again under it. From the
trace, each of k copies' steps costs the device a k-th of its time, and the pool's own tally of a
unit takes the steps of one copy alone. Four copies are priced at what two measured until they are
measured. Since only a tick weighs a raise, the pool asks for ticks while one may be weighed
(`Pool::raise_due`), and a coordinator's timer runs the loop for them with no job waiting.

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

Of the same version, the ledger wins on where parts are. A member that joins says what its
runners run, and where that differs from what the ledger places on it the host tells the pool so,
`Change::Differs` (ledger version 3): the loop does not run on it, and no part moves. A tick,
`Change::Tick` (ledger version 4), is a run on the coordinator's timer while a job waits, taken as
a report with no member: the time advanced, a trial past its deadline ended, and a run that weighs
no move of a running job onto another device; a spread onto a device freed and not yet weighed it
weighs, as any run does. A job the
ledger places a part of on the member under an arrangement the member runs no runner of, as after
its program was started again, begins its runners again: `Pool::arranged` is the place of the
entry that last changed where the job's parts are, or that began its runners again, so its number
becomes this entry's, and the steps run since its runners last began, lost now, are no longer what
a move would run again, but for those of a copy that shares the items on another member, which runs
on. Its parts are where they were, so their measured trace and a trial go on.
The record names the jobs begun again (`Event::Differs`), and the number is kept from the changes
alone, so a replay gives the same. Any other difference changes nothing: a member that missed a
word is told the ledger's arrangement again by its host.

This step runs on offers given as data; `mag-mar`'s coordinator runs it on its members' joins and
leaves, and on the steps and results they report. A measured cost stands in place of a stated
one only in deciding a trial (step 4c brings it to the loop), and placements of waiting jobs
against each other are not tried. A step says the device that ran it and the arrangement it ran
under, and is measured on that device only where its part is placed there. Nor does it count the
time of edges between machines but in weighing a move, divide a chain across devices, or move a
running job on any change but a join, or onto any device but the one that joined; those come with
the steps that measure them. A pool that follows an old ledger places its jobs afresh, each waiting
from 0, rather than holding each where its members say it runs, with its time waited: no part runs
on a member yet, and the ledger's words carry neither, so a pool begun that way could not be
replayed from its own ledger.
