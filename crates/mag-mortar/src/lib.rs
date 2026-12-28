//! The placement library of a mag pool: the loop that decides where each part of each job runs.
//!
//! A host gives the pool its machines and takes them back, and never reads a graph. One of the
//! pool's machines, which the host names, coordinates: it runs a [`Pool`], which places every job
//! submitted to the pool against the others. mag keeps no server of its own, and this crate does
//! no I/O.
//!
//! On every event (a job arrives or ends, a device joins or leaves) [`Pool`] runs the same steps
//! over the jobs the event touches, which here are the jobs waiting, the running jobs that might
//! spread onto a device freed since they were last weighed and, on a device's join, the running
//! jobs that might move onto it:
//!
//! 1. **Generate** candidate arrangements: each touched job either waits or is placed. A chain's
//!    parts go together on one device, and each other atomic part on one device, as does a
//!    replicable part whose copies could not share the items ([`mag_by::Graph::shares_items`]),
//!    each a group of its own. A chain no device holds whole, its memory or a part's eligibility,
//!    is divided (M-6): the devices every part of it may go on are filled fastest first, each
//!    with the chain's next parts while their memory fits what it offers, and each run of parts
//!    a device took is a group; a chain they cannot hold between them is not divided, and waits.
//!    A waiting job's chains are divided afresh at each run of the loop, from the pool as it is;
//!    a running job keeps its division. Its groups are then placed as any are, a group on any
//!    device that holds it, so the score chooses among the ways, with the edges between the
//!    chain's parts that cross between members timed (3, below). A group is listed only on the
//!    devices it may go on: every part of it eligible there (2, below) and the device's memory
//!    holding the group alone. For every other device the record's `kept_off` says why, each
//!    part with its first reason, or the group's memory alone ([`Removal::Alone`]); it is written
//!    for a job only where it differs from the job's last ([`mag_by::Record::kept_off`]). A
//!    replicable part that shares them then
//!    gets a copy on every device that may take it and has room for it beside what is placed there
//!    (running jobs' parts and the candidate's own); a device left out is recorded with why.
//!    Beside that candidate, for a job
//!    whose end the pool knows, where a device the part's copies would take is one another job's
//!    part is placed on, or one another job placed in the same candidate wants for its groups, the
//!    copies also leave out each such device alone, and, for two or more, all of them at once: so a
//!    replicable job may take the devices no one else contends for rather than share a busy one or
//!    wait, and spread back onto one once it is freed (below). Those that would leave a part no
//!    copy, or repeat another's arrangement, are not listed. A job with no end the pool knows
//!    leaves no device out, as before loop 11; since it may now spread back onto a device freed
//!    (below), that is a choice not yet revisited, not a need. When the candidates number at most
//!    [`EXHAUSTIVE`] every one is listed, each job's ways to leave devices out counted at most
//!    (`1 + c + [c >= 2]` for `c` devices it may contend for: those another job holds, or every
//!    device when another job is placed with it), its placements the product over its groups of
//!    the devices each may go on; where those ways pass the bound and one way a job does not, each
//!    job has one way, copies on every device, as before the ways; past that,
//!    counted without being built, the jobs are placed one at a time, highest priority first, each
//!    group of a job on the device that adds least to the busiest device's time, copies on every
//!    device, and the record says so.
//!
//!    On a device's join, and only then (J6), each running job whose end the pool knows, with
//!    items left, either stays where it is or moves one or more of its groups onto the device
//!    that joined, or adds a copy of one or more of its replicable parts there, its other parts
//!    where they are, of the groups and parts that may go there as a waiting job's may, the rest
//!    kept off it with why: every such way is listed with the waiting jobs' choices, as long as the
//!    candidates then number at most [`EXHAUSTIVE`]. Past that no running job moves on that join,
//!    and the waiting jobs' candidates are generated as on any event. A job submitted with no
//!    items has no end the pool knows, as a service has none, and is not moved.
//!
//!    On every run, a device freed since the loop last ran (a job holding it ended, was done or
//!    failed; a leave or a lowered trust took a part off it; a trial went back from it), and one
//!    freed by a move the loop chose on an earlier run, is weighed as a join is, for spreads alone:
//!    each running job with an end the pool knows, items left, a replicable part, and no move on
//!    trial, either stays or adds a copy there of a nonempty set of its replicable parts, at most
//!    `2^r − 1` ways a device, and, onto two or more, a copy of each on all of them, its other
//!    parts where they are; priced and tried as any J6 move ([`Move::Spread`]). A job whose sets
//!    so counted pass [`EXHAUSTIVE`] has one way a device, a copy of every part that may take
//!    one, and the one onto all of them. Its ways count with any join's toward [`EXHAUSTIVE`];
//!    past it no spread is weighed on that run, and the devices freed stay to be weighed on the
//!    next run under it, and with them one that joined. A device freed, or one that joined, that
//!    a job on trial may take a copy on stays to be weighed once the trial is over, however it
//!    ends ([`Pool::freed_due`]): for a copy, not for a group. Where a learner's rollouts (M-2)
//!    have lost a device since the loop last ran, the idle devices that may take a copy of them
//!    are weighed with those freed: while the learner was the slower, one more was of no use.
//!    Since loop 11 a running job with no end the pool knows
//!    spreads too, but only onto a device no job holds and no waiting job may use (a group of it
//!    allowed there, as `kept_off` answers, memory alone included, or a copy of one of its parts):
//!    a device freed goes to a waiting job first, so that a spread does not take it only for a
//!    squeeze to take it back. It is scored as a move of a job with no end (3, below), and runs
//!    on no trial: a part in copies has no edge to or from another part (loop 9), so its copy
//!    begins no crossing, and on a device no job held before the run it only adds to the job's
//!    rate, since no copy the job had moves: less than predicted where its cost is higher than
//!    stated, never below the rate before. Two jobs with no end may spread onto one such device
//!    in a candidate; each then runs its steps in turn there, as the rate model has it, and each
//!    still gains.
//!
//!    On every run, a waiting job that may go somewhere but has no placement that touches no
//!    running job (every candidate of it alone, the running jobs where they are, is removed) may
//!    have a running job with no end the pool knows squeezed for it (loop 11, [`Move::Squeeze`]):
//!    its copies of its parts whose copies share the items ([`Graph::shares`]) taken off a set of
//!    devices where the waiting job's parts do not fit beside what is held now, each part keeping
//!    one copy at least, its other parts where they are. A part in copies that do not share,
//!    which runs on its first copy alone, is never taken from;
//!    since loop 9 none is placed so, and a ledger an earlier loop wrote is followed, its jobs
//!    placed again. A job with an end, or on trial, is never squeezed.
//!    A squeeze buys memory, so a set is where a starved job's parts do not fit beside what is
//!    held now (loop 12), for each of its placements: its groups as one of its candidates alone
//!    puts them, each placement once, and each of its parts in copies on one device a copy of it
//!    may take, every choice of one device a part (a candidate alone places a copy only where
//!    memory is free, so it never names a holder's device), past [`EXHAUSTIVE`] choices each
//!    device alone. Of each set, a
//!    holder gives up the devices that hold its copies of a part that shares and no such part's
//!    last copy; each such set of devices once is a way of the running job, listed with its other
//!    ways. So a holder has at most one way a set, and none where the starved job's placements
//!    pass [`EXHAUSTIVE`], where the run is greedy and nothing is squeezed. A part in copies is
//!    given one device: one copy places it, and a squeeze takes for nothing more, whatever the
//!    waiting job's priority; more devices come to it only as a spread, onto a device freed. A
//!    squeeze is made before the waiting jobs are placed, so that they may take the devices it
//!    frees, and a candidate is listed only where a squeezed-for job is placed on every device it
//!    takes, so one set serves one job: two starved jobs that want different devices of one
//!    holder are served one a run.
//!    Since loop 15 a running job with no end whose chain is divided (M-6) has, besides its
//!    copies, one way for each device a group of the chain is on that a starved job's placement
//!    wants and that holds no other part of the job: the chain divided again over its other
//!    devices by the rule that divides a waiting chain, each group on a device of its own
//!    ([`Move::Squeeze`], its `taken` the parts that were on the device given up). Onto a
//!    device freed and free for it, as loop 11 spreads copies, the chain is divided again over
//!    its devices and that one ([`Move::Spread`]): the spread back. A running job's cuts are
//!    then those its places say, where its device changes along the chain, set from the places a
//!    record commits, so that a replay finds them again. Either is scored as a move of a job with
//!    no end (3, below), and only an arrival or an end moves it: a squeeze is for a starved job,
//!    a spread back onto a device freed. A chain whose places come to put it all on one device,
//!    which can then hold it whole, is no longer divided, and nothing spreads it back: loop 14
//!    divides a chain only where no device holds it whole, and a chain that came to fit whole
//!    stays whole.
//!    A squeeze is priced and scored as a move of a job with no end (3, below), with no bar, no
//!    floor and no trial: nothing undoes it, since the squeezed job still runs and gets a device
//!    back only when one is freed. Each running job takes one of its ways in a candidate, so two
//!    holders may be squeezed in one.
//!    Since loop 13, a starved job that no candidate without a stop places, listed and not removed
//!    (those with a stop are weighed after the rest), may have a running job with no end the pool
//!    knows, not on trial, stopped for it whole ([`Move::Stop`]): every part of it waits, its wait
//!    counted from 0, and it is not placed in that run. A stop is listed only where the starved
//!    job's aged priority is at least [`STOP_BAR`] times the holder's, and kept only in a candidate
//!    that places that job whole with a part on a device the holder held. The stopped job's figures
//!    are a move's to nowhere, rate 0 and gain 0 by rule, and the candidate is scored as any other:
//!    the stopped job's whole share leaves the score, so the bar decides whether, and the score
//!    which. A job of priority 3 stops two of priority 1 in one candidate; one of priority 2, which
//!    clears the bar against each, does not until its aging outweighs both. A job placed on a
//!    device a stop freed has a floor: it is not stopped until the longer of [`AGING_SECONDS`] and
//!    [`STOP_FLOOR_TIMES`] times the summed `stop_seconds` of the jobs that stop stopped has passed
//!    since, an end taken from the chosen candidate, which is the entry's record, so a replay
//!    reaches the same. A job a squeeze placed, or any other, has none, and a job that waits again
//!    loses its own. A stopped job loses its steps in flight alone, priced at half a step at the
//!    stated cost on each member: the pool keeps no steps without a result for a job with no end,
//!    whose items it does not know, and its weights stay in its members' stores, which drop a blob
//!    only when told it is above their trust. So the floor is `AGING_SECONDS` unless that half step
//!    passes 3 s. Each copy's unit made again is not priced: under 0.02 ms for the recipe's units,
//!    102 ms on the CPU and 125 ms on CUDA for a `linear` of 64 MiB. Two jobs of equal priority
//!    that want one card take turns of 60 s; of priorities 2 and 1, 180 s to 60.
//! 2. **Remove** a candidate that breaks a constraint, with a typed reason: first any part's
//!    eligibility over every part (no such device, the guard, the job's stamp, a pin, its
//!    tolerance class, its edges' dtypes, a unit its member does not carry), which also keeps a
//!    group off a device before listing (1, above), then the memory each device offers for every
//!    part on it together, then a job's need, a rate it must sustain, for every placed job. The
//!    guard compares levels: a part kept at a level goes only on a device of a member trusted at
//!    least as far, and a member the pool does not know is trusted at `outside`. The stamp keeps
//!    a job to the devices it names.
//! 3. **Predict** each remaining candidate's score: the sum over jobs of their priority times
//!    their rate, each rate divided by the job's best rate alone on the pool as it now is, found
//!    as its candidates would be: exhaustively where its placements on the devices its groups may
//!    go on are within [`EXHAUSTIVE`], greedily past it. A
//!    job's priority is its graph's, held to its stamp's ceiling. A waiting job's priority is
//!    that times `1 + waited / AGING_SECONDS`: 2 at 60 s, 3 at 120 s. Once placed, its waiting
//!    time starts again from 0. So of two jobs that want the same devices, of priorities p and
//!    q that have waited w and v seconds, the first goes first exactly when `p × (60 + w) > q ×
//!    (60 + v)` (J14): a job passes one of twice its priority that has just arrived once it has
//!    waited 60 s. Aging only orders the jobs that wait when devices come free: nothing takes a
//!    device from a running job with an end for one that waits; one with no end may give up copies
//!    (the squeeze, 1, above), or be stopped (the stop, 1, above), weighed by the same score. Nor
//!    does a lower job's lead grow as both wait: the higher's grows q / p times as fast. J14's
//!    bound is this: of the jobs waiting for the same devices, the first in that order at the run
//!    of the loop that takes the end of the job holding them, its done, its end or its failure, is
//!    placed in that run, so its wait is at most that job's remaining run; the next then waits on
//!    the job placed. The order is taken at that run, so a job that arrives before it may come
//!    first: no job waiting is promised its place in advance. Where the holder was handed its
//!    items, the pool has an estimate of that run, its items left over its rate, not a bound in
//!    seconds; where it was not, it has none.
//!    A job waiting on devices a job with no end the pool knows holds, with no other device it may
//!    go on (a pin, a stamp, the guard, memory), is placed by a squeeze where the holder can give
//!    copies up, and otherwise by a stop: a job of priority p behind one of priority q is placed
//!    within `60 × max(0, 2q / p − 1)` s, plus what is left of the holder's floor, plus one run of
//!    the coordinator's timer, plus the step in flight. It has no bound where the holder's devices
//!    cannot place it at all, or where its placements pass [`EXHAUSTIVE`], where the run is greedy
//!    and nothing is squeezed or stopped. A waiting job that clears the bar but is not starved, a
//!    candidate placing it beside what runs scoring below leaving it waiting, is served by no stop,
//!    and has no bound either.
//!
//!    A running job a candidate moves is scored at its rate over what it has left: `items_left
//!    / (stop + items_left / rate)`, its rate under the candidate. A move is a new arrangement,
//!    so the job's runners begin again, but for one: a runner whose part, device and copy number
//!    are the same in both arrangements runs on, where the part's copies share the job's items
//!    ([`Graph::shares`]), and what it ran and runs is not run again (M-2.3). The job's progress
//!    stops for the time to fetch to the members it moves to the weights they do not hold, at the
//!    rate each states, or [`FETCH_BYTES_PER_SECOND`] where it states none (`Moved::fetch_rates`);
//!    for the steps already run on its items without a result, by the runners that begin again:
//!    the seconds the ledger's steps say they took; and for the steps those have in flight, which
//!    run again too: for each member that runs parts of the job, half a step of the costliest of
//!    them there (not of a learner that stays, which runs on), and for each copy of a part whose
//!    copies share the items that does not stay, which runs on its own, half a step on its device,
//!    with a band of the same half. The fetch is charged as a stop of the whole job though the
//!    copies that stay run on through it: such a move is priced above what it costs. The rate under
//!    the candidate counts the edges
//!    between the job's parts that change: each edge is timed on the side where it crosses, its
//!    bytes at the slowest rate of the members that take them, as a fetch's, and
//!    [`CROSSING_SECONDS`], estimates both, and the rate is the model's rate now times the
//!    seconds an item now, with the edges that would stop crossing,
//!    over the model's seconds under the candidate, with the edges that would begin to:
//!    `rate_now × (1 / rate_now + stops) / (1 / modelled + begins)`. With no edge changed it is
//!    the model's; the rate now stays the model's, so no rate outside such a comparison changes.
//!    An edge between two parts of one chain is not among those: where it crosses between
//!    members, which only a division makes, the model itself adds its seconds, timed the same
//!    way, to each item's, its rate `1 / (1 / rate + crossing)` (M-6); a move's record still
//!    lists the rates of the members that take them, and counts their estimate in the gain's
//!    band as it counts the edges that change.
//!    So the move is charged once, the score stays a rate that sums with the other jobs', and
//!    for the job alone the move wins only where the seconds it saves on its items left are
//!    more than the seconds it stops. The record gives both figures, each with its band
//!    ([`mag_by::Moved`]). A job with no end saves no seconds: a move of it, a squeeze or a
//!    spread, is scored at its rate under the candidate times `1 − stop / AGING_SECONDS`, its
//!    stop charged as a share of the aging time, which only orders candidates; its record's
//!    `items_left` is 0, and it runs on no trial. The stop is the same for every move since J6;
//!    what it does not charge is a result made and not yet sent, and each copy's unit made again,
//!    which are lost too (small beside a step for the recipe's units, about 0.1 s for 64 MiB of
//!    weights).
//!
//!    Where the two figures' bands overlap, the prediction cannot say that the move pays, and the
//!    move is tried: the move itself, on trial, one arrangement a job as ever. Its trial may take
//!    [`TRIAL_SHARE`] of the job's remaining time at the rate measured where it runs: the rate
//!    model on its runners' live trace, a part's cost on a device the mean of its settled steps
//!    there once it has [`TRIAL_STEPS`] of them and every part of the job there has told a step
//!    past its runner's settled window, its stated cost before. A settled step's seconds are its
//!    part's own (`mag_by::Control::Stepped`); the steps between leave their work queued for the
//!    next part, and the member's time an item is all of them. So the parts of a job on a device
//!    are priced together at that time, as the steps past their windows give it, each at a share of
//!    it in proportion to its settled seconds. A runner's first item makes the device's kernels and
//!    is settled in none; its next [`TRIAL_STEPS`] are all settled, so the member's time is not
//!    read from them (`Traced`). A candidate whose two stops, there and back, are more than that is
//!    removed ([`mag_by::Removal::Trial`]): the job stays. A job on trial is moved by no other
//!    join. The trial ends with the step that gives each part moved [`TRIAL_STEPS`] settled ones on
//!    its new device and as many past its settled window, so that the rate on trial is measured as
//!    the rate before it was; past its seconds, with the job's own step or result once each part
//!    moved has told one settled step there (a step of a part that did not move, or from a device a
//!    part left, ends nothing before then); and past [`TRIAL_DEADLINE`] times its seconds, with any
//!    change. Another job's change or a member's report before the deadline ends nothing, so a
//!    trial is not judged on no step because a change happened to come. A change that moves the job
//!    ends its trial too, judged by nothing. The change that ends it otherwise holds in its record
//!    what it measured and the
//!    choice ([`mag_by::Trial`]). Going back is weighed as any J6 move: its rate the one measured
//!    before the move, against the rate measured on trial (each part's settled steps since the
//!    move, however few, scaled as before a move; unscaled where a part on its device has told no
//!    step past its window, as a trial ended past its seconds may; a part moved that has told no
//!    settled step taken at the trial's seconds so far a step at least), its own stop charged, the
//!    first one spent and not counted again. It goes back where that pays. The steps are real work,
//!    and their results count once. No clock but the changes' times: a replay sees the same steps
//!    at the same times and decides the same.
//!    The steps past a window are kept by what shared the device with each, too: the other jobs'
//!    parts that told a step on it since the step before ([`Sharing`], [`Pool::shared`]). Where a
//!    job's parts on a device share it with the same parts of other jobs as they were measured
//!    beside, [`SHARE_STEPS`] steps each past their windows, the rate model takes the mean of all
//!    of them in place of the device's load, and the record says which figure it took
//!    ([`Candidate::shares`]). The mean is of every step kept, so a drift is averaged in, not
//!    followed. It counts every step told past the window, settled or not: a job placed beside
//!    the others with 41 items left or fewer, its first step, its window and 32 past it, is
//!    priced by the sum to its end. A device's time summed over more than one job's parts is an
//!    estimate, with [`ESTIMATE_BAND`].
//!    Where no candidate scores above leaving things as they are, the best that places a waiting
//!    job beside a running one at a summed figure, and moves no running job, is made if it is
//!    within that band of it: its score, each job rated at a summed figure on a device it would
//!    try taken at the top of its band, above leaving things as they are. A job placed from
//!    waiting beside running jobs where any is rated at a summed figure is placed on trial,
//!    unless the candidate also moves, stops or squeezes a running job, when the rates alone of
//!    the jobs beside it are not what they then are. The trial waits for every job there to have
//!    its window and [`SHARE_STEPS`] past it
//!    beside the others on every device shared, at the slowest the sum predicts of a step there
//!    or of an item of any job there, and at most [`TRIAL_DEADLINE`] times that. It is judged on
//!    what it has then by the score, each job at its rate measured at the top of the band of its
//!    mean (its steps' spread over the root of their count), the job placed at its priority as it
//!    was placed, against every running job it was placed beside at their rates alone before it;
//!    the job goes back to waiting where that is less or a need breaks
//!    ([`mag_by::Trial::slowed`]). With a job there measured beside the others in fewer than two
//!    steps by its deadline, or a job it slowed ended or moved meanwhile, it is not judged and the
//!    job stays. A share judged is priced at what it measured, however few its steps, and is no
//!    trial again: placed again, as only its aging can do after it went back, it is weighed at
//!    that figure. A job on a share's trial may be stopped or squeezed as any running job, which
//!    ends the trial.
//!    A part's copies may share one device too (J11, [`mag_by::Arrangement::counts`]): k copies of
//!    a part there take k turns of it a round, so the sum predicts no gain from them, with
//!    [`ESTIMATE_BAND`], and their memory is k times the part's. Measured, each copy's steps there
//!    are kept as a share's, by the other jobs' parts beside them, under the count, and price the
//!    copies at a copy's item in their mean each. On a tick where nothing else is chosen, a job
//!    with an end, not on trial, holding a device alone with copies there of one part that share
//!    its items, its figure there measured, has its count there weighed raised to the next of 2 and
//!    4, where the memory holds it and that count was not tried there. It is tried, the best by
//!    score and whatever its score, as a share is, the part beside its own copies, for a share's
//!    seconds, so that both its counts are measured where it is judged: one copy is priced at its
//!    stated cost and a count raised that ran before at what it measured, which no bar between the
//!    two scores could weigh. A raise begins the copies it adds, and those already there run on; a
//!    part on a device is raised to 2 and then 4, each count tried until it is judged. It is
//!    judged by a share's rule, on what the copies raised run there alone: their items a second at
//!    the top of their mean's band against what they ran at the count before, measured. It goes
//!    back to the count before where that is less, or the job's need breaks, and its steps at the
//!    count raised go with it. Where another job's part comes beside
//!    them, or they tell fewer than two steps each by its deadline, it is not judged and the count
//!    stays. Its trial goes on where another device of the job's leaves it and the copies raised
//!    run on, and is judged with the copies then left. A count judged is not raised to again, until
//!    its device joins with another offer, as another card. A count's figure, as its trial, takes
//!    [`SHARE_STEPS`] of each copy: on one CUDA card, four copies judged on 32 steps of all four
//!    went back in three runs of five from a count that ran 22% faster; on 32 of each, in one; with
//!    the rules after, in none of five. A copy's step is measured only under the arrangement that
//!    runs it, once every copy there is past its window, and beside the others' count (`f×2`); from
//!    the trace, each of k copies' steps costs the device a k-th of its time. A count not measured
//!    is priced from a count of more than one measured there, at no gain over it; from one copy, at
//!    the part's cost, or, for copies a learner takes results from (M-2), at what one of them was
//!    measured to take there alone. A job that leaves its devices leaves its counts, and a squeeze
//!    takes a device with all its copies there. Copies a learner takes results from are raised only
//!    where their loop could run faster so, an item taking each the seconds it takes now, and are
//!    judged by the rate their loop runs at with what they ran, not by their own: the more copies,
//!    the more the pacing below holds back, so they may run more items there and the loop fewer.
//! 4. **Commit** the best candidate if it scores above leaving things as they are, and **record**
//!    the run. Of equal scores, the candidate built first is kept.
//! 5. **Fetch ahead** (D): on a device's join, where the candidate the run would commit with every
//!    fetch priced at no seconds, scoring above leaving things as they are, is not the one it
//!    committed, the run asks the device's member for the weights it does not hold of each job
//!    with an end that candidate moves onto the device, and that the committed one does not move
//!    ([`mag_by::FetchAhead`], [`Record::fetch_ahead`]). The job stays where it is meanwhile. The
//!    member says what it fetched ([`Change::Fetched`]), which answers each fetch asked of the
//!    device once the member holds every blob of it, and not before, and the loop weighs the
//!    moves onto its device again, as at its join, with those held; it asks nothing then. A job
//!    has one fetch ahead at a time, until its member answers it, the job ends, the device leaves
//!    or no part of the job may go there any more, as when the member's trust falls below the
//!    weights' keep. What a member fetched for a move no run chooses stays held, as anything it
//!    holds ([`Pool::fetching_ahead`]).
//!
//! The rate model is this step's, and simple. A device runs a step of each part placed on it in
//! turn: its time is the sum of what every part on it, of any job, takes per step, and each part
//! there runs one step in that time. A replicable part whose copies share the job's items
//! ([`mag_by::Graph::shares`]) runs at the sum of its copies' rates, each copy a part on its
//! device; one whose copies do not share runs on its first copy alone, as the members run it,
//! the others holding its memory. A job runs at its slowest part's rate. Edges are not timed,
//! so a part others wait on is placed for its own time, not for theirs.
//!
//! A learner that takes K results of a replicable part's copies a step ([`mag_by::Edge::take`],
//! M-2) is rated in the items it takes: K times its steps a second, its step its own cost's share
//! of its device's time, since it steps once a version and not on every turn of the device. The
//! copies run at their summed rate R as any copies do, less the E items a version period P they
//! stand still for in the learner's step of L seconds, so P is the greater of L and (K + E) / R,
//! and the job runs at the lesser of the copies' rate and the learner's, K / P. The copy beside the
//! learner stands still for the whole step, L over its item's seconds. The others stand still for
//! the pacing: a coordinator gives a copy no item while the learner steps once the items out and
//! the results not taken are K, so that a result is not old before it is taken. While the learner
//! waits it gives none once they are s × K, s the edge's staleness: of (s − 1) × K copies or fewer
//! that stops none. Of copies that bound the loop the device rule below may count more, though
//! fewer than s × (K + E), and what they then stand idle for as the learner waits is not in the
//! rate. So each of the C copies has an item as the step begins; the first K − C to end theirs in
//! it are given another, and in the step's last w = L − (K − C) / R' seconds, R' the rate of the
//! copies not beside the learner, a copy that ends its item stands idle to the step's end: on
//! average w² / 2T seconds a period, T its item's seconds, or w − T / 2 where T is less. One of
//! them, each in its share r / R of the rate, made the batch whole and began its item with the
//! step, so each loses 1 − r / R of that. Where the copies, none beside the learner, each beginning
//! an item with the step, make K in it, no item of theirs longer than L, P is L.
//!
//! So a loop loses nothing to the pacing where K is at least its copies and the items they end in
//! one step, C + R' × L. K at least the copies is not enough: copies of 2, 3 and 4 s under K = 4
//! lose 2.4% to a step of 1.8 s. Nor do the copies past K stand idle for the step, each running
//! its item on through it: twelve of 26.4 s under K = 4 lose 1.2% to a step of 2.5 s, where two
//! thirds of them idle in it would lose 16%.
//!
//! The rule knows little of when one copy's item ends against another's. Against that pacing run
//! in virtual time (K of 2, 4 and 8, 1 to 16 copies alike and not, one a device and several,
//! their items spread by 5% to 30%, a copy's pull heard before its result), its period is within
//! 1% in 95 runs of 100 and 6% in all where the step is at most 0.3 of the period with nothing
//! held, and within 5% in 98 of 100 to 0.5 of it. Past that it is a guide and no more: up to 41%
//! short with more copies than K, as the learner comes back to a batch already waiting, and so
//! never waits and gives no idle copy an item; and up to 33% long with K copies alike, whose
//! items come to end together between two of the learner's steps.
//!
//! Nor does it know a copy's share: a coordinator lets one copy of several have (s − 1) × K items
//! out over the copies, and two at least, an item being out until its result is there. A copy so
//! held, as where its results are long on their way, is rated as if it never waited, by its steps'
//! seconds alone, so a loop with one may run slower than it is rated; and it is neither late nor
//! raised for its wait, which no figure here is of.
//!
//! Where the edge states a staleness s ([`mag_by::Edge::stale`]), a copy on device d is counted and
//! placed only while its item's seconds T_d, its version's lag F_d and the learner's step L are
//! within s version periods, the period worked with d counted: T_d + F_d + L ≤ s × P_d.
//!
//! It follows from how a result ages. An item begins under version m, at the latest, as its copy
//! changes to m + 1: F after the end of the learner's step that made m + 1. That step's own batch
//! was given as it began, and the s-th batch after that one is s periods later, when the version is
//! m + s. Of those s periods the step takes L, the way of its version F and the item T, and a
//! result there by then is taken, s versions old and no more. So L is the learner's step in
//! progress as the copy began its item, and not a wait of the result's after it came.
//!
//! The premise is that a result is in the first batch given after it came. The pacing makes it so
//! at a staleness of 2, however many copies there are and in whatever order their words come: with
//! s × K items out or held at most, a batch leaves (s − 1) × K, which the next one takes. Above 2
//! it does not: a result may be passed over by s − 2 batches, each a step of the learner's more to
//! wait. Of 750 loops drawn at random, each at the least staleness that keeps the rule, 50 batches
//! run by the coordinator's own code on a virtual clock, 239 of 96,439 results came too old where
//! that is over 2, and 14 of 50,414 where it is 2.
//!
//! And it compares means, where items spread and an interval between two batches may be longer than
//! the mean one. So results do come too old near the bound; each is written
//! `mag_by::Change::Stale`, not taken, and its item runs again. Of a copy's results in 400 random
//! loops in virtual time 0.2 to 0.3% were too old where T + F + L was 0.8 to 0.9 of s × P, and 3 to
//! 4% where it was 0.9 to 1.0 of it, their items spread by 5% and 10%; with items spread by 30% it
//! was 6% and 13%. That is what to expect of a copy near its bound, and no defect: nothing is kept
//! back from the bound for it, as a result too old costs its copy one item's time, and a copy left
//! out costs all that it would make. Of copies alike the rule may leave out some and count the
//! others: of three of 3.41 s with K = 2, a staleness of 2 and a step of 1.35 s it counts two, 0.8
//! of the rate the three run at.
//!
//! The copy beside the learner has the s periods less the learner's steps in them, its own seconds
//! held to T_d + F_d ≤ s × (P_d − L): it runs in no other part of a period, and its result waits
//! for no batch. The copies breaking the rule are left out slowest first, the period worked again
//! each time, so that one device has one answer however the others go; the last is counted whatever
//! its figure, as a loop with one copy waits for it and passes no version by.
//!
//! A copy is judged late against settled figures alone, its own, the learner's and those of the
//! other copies that have one ([`Pool::late_due`]): one without is placed, at the rate model's
//! figure, to be measured, and puts no other out. Where that figure is an estimate, no offer
//! stating the device's own, the copy is counted until it has one, whatever the estimate, so that
//! a device that joins a running loop is tried. A copy whose own figure breaks the rule is taken
//! off at the loop's next run and not placed again while it would, the figure kept by the pool
//! until its device joins with another offer. Once the rule would count it, the copies faster than
//! it having left or a figure having moved, the next run weighs its device as one freed. The same
//! rule at the same figures places a copy and takes it off, and one placed is not taken off before
//! its runner has told [`TRIAL_STEPS`] settled steps, so a copy at the edge does not go on and off
//! with the loop's runs.
//!
//! Where a device holds more than one copy (J11), each takes its turn of it, so an item may be
//! within the rule at one copy and past it at two, though the device runs no fewer items. The
//! figure is then what a copy measured at that count, and past the rule there the device goes back
//! to the count before at the loop's next run, the last device counted too, and is not raised to
//! that count again. A device is taken off for its one copy, past the rule alone.
//!
//! A job every part of which is in a `with` pair, a back part ([`mag_by::Part::with`]) or the
//! forward part one names (M-6.4), runs one item at a time, forward through every pair and back,
//! so that its stages overlap nothing: its seconds an item are the sum of each device's time an
//! item of it, and every edge of its chain that crosses between members crosses twice, its
//! tensor forward and its gradient back, of the same bytes. Such a job holds each of its devices
//! for only part of each item, so a job beside it is priced by the devices' summed time as if it
//! took turns with a part that is mostly idle; what a share measures corrects that, and nothing
//! else does.
//!
//! State is a part's, not a job's ([`mag_by::Graph::holds_state`]): both parts of a `with` pair
//! hold it, and so does a learner, an atomic part that takes the results of a replicable part's
//! copies ([`mag_by::Edge::take`], M-2) with a state edge of its own. A part that holds state
//! holds it on its device, and the pool does not move a state: such a part is never moved, nor
//! its job stopped while it runs (each such candidate removed, [`mag_by::Removal::Stateful`]), and
//! it is never placed from waiting where another job's part runs. A job with state has items, an
//! end, where its state is written, and is never on a share's trial, which could send it back to
//! waiting. A change that takes a place of a part that holds state anyway (its device leaves or
//! is given back, it is no longer eligible where it is, its device holds more than it offers, or
//! its member begins its runners again) ends the job as failed in that change
//! ([`mag_by::Record::lost`]), and the coordinator ends it as it ends one a part of which failed.
//! A device such a part is on is given up for a need after every other but the coordinator's.
//! Below its need, its costs risen since it was placed, a job with such a part placed is not
//! taken off: it was weighed against its need when it was placed, and candidates still keep it at
//! its need. The job's parts that hold no state, such as a learner's rollout copies, are placed,
//! spread, raised and squeezed as any job's are, and a place of one that a change takes is taken
//! off alone, the part placed again by the run that follows around the parts that hold state,
//! where they are. In a job every part of which is in a pair, as M-6.4's
//! are, the rules for its parts are those M-6.4 gave the job.
//!
//! An author asks the pool two things before submitting: [`Pool::describe`], the pool as one
//! virtual device, and [`Pool::plan`], the record a graph's arrival would make, with the pool
//! left as it is.
//!
//! The pool asks its host two things, [`Pool::asks`], which the host polls; the pool never calls
//! it. Both are pure functions of the pool's state and the time of asking, and leave it as it is:
//! - [`Pool::wants`], the kind of device it most wants while jobs wait: of the kinds that would
//!   take a waiting job's parts (their memory, a pinned backend, the trust the guard asks for,
//!   their tolerance classes and dtypes), the one whose device, joining, the loop would place
//!   parts on for the greatest gain in score, wherever its id sorts among the pool's devices,
//!   and of equal gains the smallest. A kind's memory is doubled until the loop would place parts
//!   on it, since past [`EXHAUSTIVE`] candidates the loop may give the device other parts first;
//! - [`Pool::gives_back`], the members that have held no part for the host's idle time, never
//!   the coordinator's own. When each member last held a part is kept from the changes the pool
//!   was told, so a replay keeps it, and the ledger is unchanged.
//!
//! When the host takes a device back by need, a kind of device within a deadline, the pool
//! chooses which device to give up, [`Pool::give_up`]: of the devices of that kind whose members
//! give a device back within the deadline, the one whose leave, the loop placing its jobs again
//! or leaving them waiting, costs the pool's score least, the coordinator's own devices last. It
//! too is a pure function of the pool's state and the time of asking; the leave itself is a
//! change the pool is then told, [`Change::GiveUp`], which it takes as the device's leave and
//! records with the devices weighed again, as they were when the host asked.
//!
//! A member that joins says what its runners run; where that differs from the ledger, the host
//! tells the pool so, [`Change::Differs`], and the ledger wins on where parts are: the loop does
//! not run on it, and no part moves. A job the ledger places a part of on the member under an
//! arrangement the member runs no runner of begins its runners again where they are, its number
//! ([`Pool::arranged`]) that entry's place.
//!
//! The pool does no I/O. Every change reaches it through [`Pool::apply`], which adds the change
//! and the record of the loop's run to its [`Ledger`]. The pool is deterministic, so the ledger
//! is all its host need keep: [`Pool::replay`] applies the changes again to a pool begun the same
//! way, and compares each record with the one logged. With the `files` feature the ledger is
//! written and read as lines (`mag_by::Ledger::line`, `mag_by::Ledger::from_lines`).
//!
//! What this step leaves out, and where it comes:
//! - a measured cost standing in the loop in place of an offer's once a unit has
//!   [`TRIAL_STEPS`] on a device (step 4c): measured costs decide a trial alone; placing waiting
//!   jobs against each other on measured scores; and a part's memory peak, which nothing
//!   measures;
//! - the time of edges, within a device and across a link, but for the change a J6 move makes to
//!   the edges that cross between members, at a link's rate and latency both stood in for by
//!   constants, as no member states or measures them;
//! - dividing a device's time between the jobs on it by priority, as the design has it, rather
//!   than a step of each in turn (M-6);
//! - dividing a chain by what each device has free beside other jobs, rather than by what it
//!   offers whole, or more than one way; squeezing a running job (M-6). Sharing a device with a
//!   running job is chosen by score, as any placement is: the running job's slowing weighed at its
//!   priority, with nothing to give the device back to it after. A running job moves its groups
//!   only on a join (J6), and only onto the device that joined, and spreads otherwise only onto a
//!   device freed; a member is taken to hold a part's weights once it has run a step of that part,
//!   and the blobs its store held before are not reported, so a fetch may be counted that a move
//!   would not need;
//! - memory over time: a device's parts are summed as if all resident at once;
//! - a deadline: a job states no length yet;
//! - beginning a pool from the arrangement its members hold, after its coordinator stops. A
//!   coordinator of the same version replays the ledger; one of another version begins a pool
//!   that follows it ([`Pool::follow`]), from the members, devices and jobs it was told of, and
//!   places the jobs afresh, since no part runs on a member yet for it to ask where it is.
//!
//! The same members, offers and events give the same records: devices are taken in the order of
//! their [`DeviceId`], and the first of equal scores wins.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use mag_by::{
    Arrangement, Asks, Backend, Candidate, Change, CopyCount, Cost, Description, DeviceId,
    DeviceKind, Dtype, Entry, Event, FetchAhead, FetchRate, Figure, Format, GRAPH_FORMAT,
    GRAPH_VERSION, Graph, Held, InputItems, Keeps, LEDGER_FORMAT, LEDGER_VERSION, Ledger, Mark,
    Measured, Member, Move, Moved, Offer, POOL_FORMAT, POOL_VERSION, Pin, Place, Record, Refusal,
    Removal, Share, Slowed, Stamp, Trial, Trust, Unit, Weighed,
};

/// Which loop wrote a ledger, as a ledger it begins records it in `written_by`: this crate's
/// version and, after `+loop.`, the number of the loop's decisions.
///
/// A coordinator replays a ledger of its own `written_by`, a record that differs from the one
/// logged being a defect that stops it, and follows a ledger of another. The workspace's version
/// does not change with what the loop decides, so the loop's number does: raise it with any change
/// that alters a record the loop makes for the same changes. `tests/kept_ledger.rs` replays a
/// ledger the current loop wrote, and fails when that was forgotten.
///
/// Loop 1 is the loop before parts ran; loop 2 takes off its devices a job the pool may no longer
/// hold where it runs (`unplace_unsound`), and removes a device for a unit its member does not
/// carry; loop 3 moves a running job onto a device that joins when the move pays (J6); loop 4
/// tries a move whose gain and stop overlap in their bands, and goes back if it loses; loop 5
/// prices a move's fetches and crossings at the rate each member states, and records the rates;
/// loop 6 adds the candidates whose copies leave out a device another job holds or wants, for a
/// job with an end the pool knows, and weighs a spread onto a device once it is freed; loop 7
/// ends a trial past its seconds with the job's own step or result alone, and with any change
/// only past [`TRIAL_DEADLINE`] times its seconds; loop 8 rates a device's parts a step each in
/// turn, copies that share the items at the sum of their rates and those that do not on their
/// first copy alone; loop 9 places a replicable part whose copies could not share the items as an
/// atomic part is, on one device, a group of its own; loop 10 counts and lists a group only on
/// the devices it may go on, every part of it eligible there and the device holding the group
/// alone, records why the rest were kept off before listing (`Record::kept_off`, written for a job
/// only where it differs), finds a job's best alone exhaustively wherever those placements are
/// within the bound, which changes its scores where it was greedy before, and weighs a running
/// job's move onto a device that joins only for the groups and copies that may go there; loop 11
/// squeezes a running job with no end, taking its copies off the devices a waiting job with no
/// other placement is placed on; loop 12 takes a squeeze's sets of devices from the waiting job's
/// placements, and gives a part in copies one device, where loop 11 counted every set of the
/// devices it may use; loop 13 stops a running job with no end whole for a starved job no
/// candidate without a stop places, past a bar of [`STOP_BAR`] and the floor of a job a stop
/// placed; loop 14 divides a chain no device holds whole, fastest filled first, and times the
/// edges between a chain's parts that cross between members in the rate model, J6's comparison
/// leaving them out (M-6); loop 15 squeezes a divided chain of a running job with no end off one
/// of its devices, divided again over its others, and spreads it back onto a device freed (M-6);
/// loop 16 rates a job's parts on a device shared with other jobs' parts at the seconds measured
/// beside those same parts, where it has them, records the figure each such job took
/// (`Candidate::shares`), and places a job from waiting beside running jobs at the summed figure,
/// an estimate, on trial, within that estimate's band of leaving things as they are, sending it
/// back to waiting where the share, measured, scores less by more than the error of its mean or
/// breaks a need (`Trial::slowed`, M-6); loop 17 asks the member of a device that joins ahead
/// for the weights of a move onto it its fetch alone keeps from paying, and weighs the move again
/// once the member says it holds them (`Record::fetch_ahead`, `Change::Fetched`; D, M-6); loop
/// 18 weighs on a tick a count of a part's copies raised on a device the job holds alone, and
/// tries it as a share is, the part beside its own copies, going back to the count before where
/// it measures less (`Arrangement::counts`; J11, M-6); loop 19 measures copies only under the
/// arrangement that runs them, once every copy is past its window, beside the others' count
/// (`f×2`), and tries every raise, so that both its counts are measured (J11, M-6); loop 20
/// places a job with state, each back part with its forward part, prices it as serial, never
/// moves it and ends it where a change takes a place of it (`Record::lost`), and records on the
/// chosen candidate the rates it promised (`Candidate::rates`; M-6.4); loop 21 holds those rules
/// for the parts that hold state, a learner's among them, places, spreads, raises and places
/// again a job's parts with no state as any job's, rates a learner and the copies it takes from
/// in the items it takes, the copy beside it losing its share of the device and the others what
/// the pacing holds back while it steps, raises those copies only where, and as long as, their
/// loop runs faster so, and counts, places and keeps a copy only while its results are young
/// enough to take (M-2.3). It keeps the trace of a copy that stays through an arrangement, and
/// charges a move nothing for it.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+loop.21");

/// The most candidates listed one by one before generation turns greedy (proposed).
pub const EXHAUSTIVE: usize = 500;

/// A waiting job's priority grows by its own value every this many seconds (proposed).
pub const AGING_SECONDS: f64 = 60.0;

/// A starved job stops a running job with no end only where its aged priority is at least this
/// many times the running job's priority (loop 13, proposed).
pub const STOP_BAR: f64 = 2.0;

/// A job a stop placed is not stopped itself until it has held its devices for the longer of
/// [`AGING_SECONDS`] and this many times the `stop_seconds` of the jobs that stop stopped (loop
/// 13, proposed): a stop is then at most a twentieth of a turn.
pub const STOP_FLOOR_TIMES: f64 = 20.0;

/// The band given to an estimated cost, relative: wide, so that it is probed and not trusted.
pub const ESTIMATE_BAND: f64 = 1.0;

/// The rate a member fetches a weight at, in bytes a second, for the seconds a move stops a job,
/// where the member states none ([`mag_by::Member::fetch_bytes_per_second`]): gigabit Ethernet's,
/// proposed. A fetch's time is an estimate, with [`ESTIMATE_BAND`], at a rate stated too: a
/// member's rate is one figure for every link it fetches on, and the links measured differ by
/// more than five times.
pub const FETCH_BYTES_PER_SECOND: f64 = 125_000_000.0;

/// The least rate a member's fetches are priced at, in bytes a second, however low the rate it
/// states ([`rate_taken`]).
///
/// It and [`MOST_SECONDS`] bound the figures a member says, so that every figure the loop works
/// from them is finite: one that is not is written to the ledger as `null`, which its reader
/// refuses, and the whole ledger with it. Both are far past what any member measures.
pub const LEAST_FETCH_BYTES_PER_SECOND: f64 = 1.0;

/// The most seconds a step is taken to last, said by a member that ran it ([`seconds_taken`]) or
/// stated by its offer: over thirty years ([`LEAST_FETCH_BYTES_PER_SECOND`] says why).
pub const MOST_SECONDS: f64 = 1e9;

/// The rate a member's fetches are priced at where it states `said`: none, as if it stated none,
/// where that is not above 0 or not finite, and else at least [`LEAST_FETCH_BYTES_PER_SECOND`].
pub fn rate_taken(said: f64) -> Option<f64> {
    (said.is_finite() && said > 0.0).then(|| said.max(LEAST_FETCH_BYTES_PER_SECOND))
}

/// The seconds a step is taken to have lasted where a member says `said`: from 0 to
/// [`MOST_SECONDS`].
pub fn seconds_taken(said: f64) -> f64 {
    said.clamp(0.0, MOST_SECONDS)
}

/// The seconds an item of a running job spends on an edge between two of its parts that a move
/// makes cross from one member to another, beside its bytes at the rate of the member that takes
/// them (proposed: 1 ms). It stands in for a link's measured latency, which no member states yet,
/// and is an estimate, with [`ESTIMATE_BAND`].
pub const CROSSING_SECONDS: f64 = 0.001;

/// The settled steps of a part on a device from which their mean, scaled to what the device's
/// steps of the job take an item, is its measured cost: before a move, the cost of a part where
/// it runs, and a trial's end, once each part moved has as many on its new device, and as many
/// steps past them. A member settles a part's first steps under each arrangement, as many as
/// this after its first item: the steps past them are the member's as it runs.
pub const TRIAL_STEPS: u64 = 8;

/// The steps of a part on a device beside the same parts of other jobs, past its runner's settled
/// window, before the rate model takes their mean for its time there (M-6): eight were 10%
/// to 18% off what the share then ran at, 32 within 4%.
pub const SHARE_STEPS: u64 = 32;

/// The share of a job's remaining time, at the rate measured where it runs, that a trial of a
/// move may take, and that two stops, there and back, may not pass for the move to be tried.
pub const TRIAL_SHARE: f64 = 0.05;

/// A trial's deadline, in its seconds: past this many times them, any change ends it. By then a
/// part moved that has told no step has taken at least four times the stop the move was priced
/// at to begin, and is judged at a rate of at most `1 / (2 × seconds)`, under the rate before
/// whenever more than 10 items are left: it goes back wherever going back pays its own stop.
pub const TRIAL_DEADLINE: f64 = 2.0;

/// The member of the device a trial of a wanted kind adds: no member's name, since a member is
/// named in lower case. Where the device falls among the pool's is where the trial puts its offer,
/// each place in turn, not where this name sorts.
const WANTED: &str = "~";

/// Why the pool refuses a change. A refused change leaves the pool as it was, and is not in its
/// ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChangeError {
    /// The graph fails [`Graph::check`].
    Graph(Refusal),
    /// The stamp's priority ceiling is 0, which no job's priority may be.
    ZeroCeiling,
    /// The stamp names no device, so the job could never run.
    NoDevices,
    /// The pool already holds a job of this name.
    Duplicate { job: String },
    /// The pool holds no job of this name, so it has nothing to end.
    NoJob { job: String },
    /// Items asked of a job that is not a service ([`Change::Ask`]).
    NotService { job: String },
    /// Items asked under a key the job holds an ask of already: the door answers such an ask
    /// with the one held, and writes nothing.
    KeyHeld { job: String, key: String },
    /// Items asked that are not one item or more of each of the job's inputs, as many of each.
    Asked { reason: String },
    /// The time is not finite.
    Time,
    /// A job with state submitted as a service or with no items: a part of it holds state
    /// ([`mag_by::Graph::holds_state`]), a `with` pair's (M-6.4) or a learner's (M-2), which is
    /// written at the job's end, so the job has one.
    StatefulWithoutEnd { job: String },
    /// A loop's versions of a weight ([`mag_by::Edge::version_of`]) are kept at `keep`, the
    /// highest level among what their learner reads, and the part `part` they are versions of is
    /// kept at least as high ([`mag_by::Graph::keeps`]). The devices of the pool not trusted that
    /// far are cut from those the part may go on, and this job left it none, where it had some
    /// at the level of what it reads itself.
    VersionsUntrusted {
        job: String,
        part: String,
        keep: Trust,
    },
}

impl fmt::Display for ChangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChangeError::Graph(r) => write!(f, "the graph is refused: {r}"),
            ChangeError::ZeroCeiling => {
                write!(
                    f,
                    "the stamp's priority ceiling is 0; it must be at least 1"
                )
            }
            ChangeError::NoDevices => write!(f, "the stamp names no device the job may use"),
            ChangeError::Duplicate { job } => {
                write!(f, "the pool already holds a job named `{job}`")
            }
            ChangeError::NoJob { job } => write!(f, "the pool holds no job named `{job}`"),
            ChangeError::NotService { job } => {
                write!(
                    f,
                    "the job `{job}` is not a service: nothing is asked of it"
                )
            }
            ChangeError::KeyHeld { job, key } => {
                write!(f, "the job `{job}` holds an ask of the key `{key}` already")
            }
            ChangeError::Asked { reason } => write!(f, "the items asked are refused: {reason}"),
            ChangeError::Time => write!(f, "the time is not finite"),
            ChangeError::StatefulWithoutEnd { job } => write!(
                f,
                "the job `{job}` has state and no end: a job with a part that holds state is \
                 submitted with its items, not as a service"
            ),
            ChangeError::VersionsUntrusted { job, part, keep } => write!(
                f,
                "the job `{job}`'s versions of `{part}`'s weight are kept at `{keep}`, and no \
                 device of the pool that `{part}` may go on is trusted that far"
            ),
        }
    }
}

impl std::error::Error for ChangeError {}

/// The device a pool gives up for a need, and every device it weighed: see [`Pool::give_up`].
#[derive(Clone, Debug, PartialEq)]
pub struct GiveUp {
    /// The device given up: the first of `ranked`.
    pub device: DeviceId,
    /// The score the pool loses by it, as the loop scores: 0 for a device that holds no part,
    /// and the more the more its jobs lose, by priority, after the loop places them again.
    pub loss: f64,
    /// Every device that meets the need, with its loss, in the order they were ranked: the
    /// coordinator's own last, then the least loss, the least memory and the device's id.
    pub ranked: Vec<(DeviceId, f64)>,
}

/// Why a pool gives up no device for a need: nothing it holds meets it. See [`Pool::give_up`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unmet {
    /// The devices of the kind asked for, each of a member that takes longer than the deadline
    /// to give a device back, or that the pool was never told of; empty when no device in the
    /// pool is of the kind.
    pub slow: Vec<DeviceId>,
}

impl fmt::Display for Unmet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.slow.is_empty() {
            return write!(f, "no device in the pool is of the kind asked for");
        }
        let slow: Vec<String> = self.slow.iter().map(ToString::to_string).collect();
        write!(
            f,
            "the devices of the kind asked for ({}) are each of a member that takes longer than \
             the deadline to give a device back",
            slow.join(", ")
        )
    }
}

impl std::error::Error for Unmet {}

/// Why a ledger was not replayed. Entries are counted from 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayError {
    /// The pool refuses this entry's change.
    Refused { entry: usize, error: ChangeError },
    /// This entry's change made a record other than the one logged: the ledger is not this
    /// pool's, or not this version's.
    Differs { entry: usize },
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::Refused { entry, error } => {
                write!(f, "entry {entry} is refused on replay: {error}")
            }
            ReplayError::Differs { entry } => write!(
                f,
                "entry {entry} made another record on replay than the one logged"
            ),
        }
    }
}

impl std::error::Error for ReplayError {}

/// Why a pool is not begun from a description: it holds jobs, and a description has their places
/// but not their graphs. Such a pool comes back from its ledger instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldsJobs {
    pub jobs: Vec<String>,
}

impl fmt::Display for HoldsJobs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the pool holds jobs ({}), whose graphs a description does not carry; replay its \
             ledger instead",
            self.jobs.join(", ")
        )
    }
}

impl std::error::Error for HoldsJobs {}

/// The record of a change the loop does not run on: its event alone.
fn quiet(event: Event) -> Record {
    Record {
        event,
        candidates: vec![],
        chosen: None,
        greedy: false,
        lowered: vec![],
        trials: vec![],
        kept_off: Default::default(),
        fetch_ahead: Vec::new(),
        lost: Vec::new(),
    }
}

/// An ask a service holds ([`Change::Ask`]).
#[derive(Clone, Debug)]
struct Ask {
    first: u64,
    items: Vec<InputItems>,
    interactive: bool,
    /// The place of its `Ask` entry in the ledger.
    entry: usize,
}

/// How many items `items` asks of a job of `graph`: one or more of each of its inputs, by name,
/// each input once and as many items of each.
fn asked_count(graph: &Graph, items: &[InputItems]) -> Result<u64, String> {
    for i in &graph.inputs {
        if !items.iter().any(|a| a.input == i.name) {
            return Err(format!("no items of the input `{}`", i.name));
        }
    }
    let mut count = None;
    for (k, a) in items.iter().enumerate() {
        if !graph.inputs.iter().any(|i| i.name == a.input) {
            return Err(format!("the job has no input `{}`", a.input));
        }
        if items[..k].iter().any(|b| b.input == a.input) {
            return Err(format!("the input `{}` is named twice", a.input));
        }
        match count {
            None => count = Some(a.items.len()),
            Some(n) if n != a.items.len() => {
                return Err(format!(
                    "the input `{}` has {} items, another {n}",
                    a.input,
                    a.items.len()
                ));
            }
            Some(_) => {}
        }
    }
    match count {
        Some(n) if n > 0 => Ok(n as u64),
        _ => Err("no item".into()),
    }
}

/// A job the pool holds: its graph and stamp, the level each part is kept at, where its parts
/// are, and how long it has waited.
#[derive(Clone, Debug)]
struct Live {
    graph: Graph,
    stamp: Stamp,
    keeps: Keeps,
    /// Which of its parts hold state, by index ([`Graph::holds_state`]): both parts of each `with`
    /// pair, and an atomic part that takes the results of a replicable part's copies with a state
    /// edge of its own, such as a learner. The rules of a job with state hold for these parts'
    /// places alone.
    state: Vec<bool>,
    arrangement: Arrangement,
    /// The place in the ledger of the entry that last changed `arrangement`'s places, or that
    /// began its runners again: see [`Pool::arranged`].
    arranged: u64,
    /// The place in the ledger of its submission's entry ([`mag_by::Work::submission`]): it tells
    /// the job from one of its name before it.
    submission: u64,
    waited: f64,
    best_alone: f64,
    /// How many items it has: those its submission handed in, and for a service those asked of
    /// it since; `None` for a job submitted with none that is not a service.
    items: Option<u64>,
    /// Whether it is a service: it has no end of its own, items are asked of it while it runs.
    service: bool,
    /// A service's asks, by key: the first item's number, the items, and whether interactive.
    /// They grow as it runs, as its results do: every copy of the job has the same, so that a
    /// candidate, or a question asked of the job with another copy placed
    /// ([`Pool::late_there`]), costs no more the longer the job has run.
    asks: Arc<BTreeMap<String, Ask>>,
    /// The results counted, by part and item; shared as `asks` is.
    results: Arc<BTreeSet<(String, u64)>>,
    /// The items every part with an edge out of the job has a result for.
    done: u64,
    /// For each item without a result, the seconds the steps run on it took, by the runner that
    /// ran them, since that runner began: what a move that begins the runner again would run again
    /// ([`copy_stays`]). A learner's steps are not among them ([`Live::step`]).
    steps: BTreeMap<u64, BTreeMap<Runner, f64>>,
    /// The steps of each part on each device since the job's parts were last placed where they
    /// are: its runners' live trace, kept when they begin again in place, and that of copies that
    /// stay, as many there as before, through any arrangement.
    trace: BTreeMap<(usize, DeviceId), Traced>,
    /// The learner's steps told on a device since the copy beside it there last told one, by that
    /// copy's part (M-2), each from when to when: the copy's next step may hold them
    /// ([`Live::own_seconds`]).
    learnt: BTreeMap<(usize, DeviceId), Vec<(f64, f64)>>,
    /// The devices where a copy of a loop's part would have been late as the loop last ran, each
    /// with the part ([`Pool::ruled_out`]): weighed again once it would not be.
    ruled_out: BTreeSet<(usize, DeviceId)>,
    /// The trial of the move that placed it, while it lasts.
    trial: Option<OnTrial>,
    /// When the floor of a stop that placed it ends: set each time it is placed from waiting,
    /// from the record of that entry, its time and the figures of the jobs its choice stopped
    /// ([`floor_ends`]), and none where no stop freed a device it is placed on. Kept from the
    /// changes alone, so [`Pool::replay`], which compares each record with the one logged, reaches
    /// the same.
    floor_end: Option<f64>,
    /// Where each chain no device holds whole is divided, by the chain's index in its graph: the
    /// positions in the chain where a group after the first begins ([`Pool::division`]). Worked
    /// out each time the loop runs while the job waits, from the pool as it is, so the same
    /// changes give the same; kept while it runs, as its places hold it.
    cuts: BTreeMap<usize, Vec<usize>>,
}

/// A runner of a job: its part, by its index in the graph, its device, and which copy of the part
/// there it runs, 0 where the part is not in copies.
type Runner = (usize, DeviceId, u32);

/// Whether the runner of copy `copy` of `graph`'s part `p` on `d` runs on as its job's arrangement
/// `was` becomes `now`. A runner whose part, device and copy number are the same in both
/// arrangements runs on, where the part's copies share the job's items ([`Graph::shares`]): its
/// member does not begin it again (`mag-mar`), so what it ran is not run again, and what it runs
/// is said under `now`. A part with an edge from or to another begins again wherever it is, but
/// for one that holds state, such as a learner.
fn copy_stays(
    graph: &Graph,
    (was, now): (&Arrangement, &Arrangement),
    (p, d, copy): (usize, &DeviceId, u32),
) -> bool {
    [was, now].iter().all(|a| {
        let shares = (a.places.get(p)).is_some_and(|place| graph.shares(p, place));
        shares && copy < a.copies(p, d)
    })
}

/// Whether the copies trial `t` raised run on as their job's arrangement `was` becomes `now`, as
/// they do where another device of the job's leaves, or a copy on one is taken off: their count
/// stands, and the trial goes on. What it measures is the items those copies run on their own
/// device, and it is judged with the job's other copies as they are at its end
/// ([`Pool::loop_rate`]), so nothing it was told is lost. Ended there it would leave a count that
/// nothing judges and nothing sets back; gone back, the count would be raised again, its trial
/// begun afresh each time a device leaves. A device that left, and a job placed again whole, hold
/// no count, and the trial is over. A move's trial (J6) compares where the whole job was with where
/// it is, and a share's what it runs beside: any other change ends either.
fn raised_stay(was: &Arrangement, now: &Arrangement, t: &OnTrial) -> bool {
    t.raise && (t.moved.iter()).all(|(p, d)| was.copies(*p, d) == now.copies(*p, d))
}

/// Whether part `p` of `graph` holds state and runs on as its job's arrangement `was` becomes
/// `now`: it is left where it was, as a learner is by what moves only its job's copies.
fn state_stays(graph: &Graph, (was, now): (&Arrangement, &Arrangement), p: usize) -> bool {
    graph.holds_state(p)
        && was
            .places
            .get(p)
            .is_some_and(|at| now.places.get(p) == Some(at))
}

/// The steps told of a part or a unit on a device: how many, and their seconds summed and
/// squared.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    count: u64,
    sum: f64,
    squares: f64,
}

impl Tally {
    fn add(&mut self, seconds: f64) {
        self.count += 1;
        self.sum += seconds;
        self.squares += seconds * seconds;
    }

    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }

    /// The steps' spread relative to their mean: their standard deviation over the mean, 0 for
    /// fewer than two.
    fn band(&self) -> f64 {
        if self.count < 2 || self.sum <= 0.0 {
            return 0.0;
        }
        let n = self.count as f64;
        let mean = self.sum / n;
        let variance = ((self.squares - n * mean * mean) / (n - 1.0)).max(0.0);
        variance.sqrt() / mean
    }

    /// A cost in place of `stated`, measured by these steps.
    fn cost(&self, stated: Cost) -> Cost {
        Cost {
            seconds_per_step: self.mean(),
            band: self.band(),
            estimate: false,
            ..stated
        }
    }
}

/// The steps told of one part of a job on one device ([`Live::trace`]): its settled steps
/// (`mag_by::Control::Stepped`), and every step told past its runner's settled window, settled
/// or not.
///
/// A runner's first item makes the device's kernels for its parts' shapes, which no step after
/// it pays again, and is not settled; its next [`TRIAL_STEPS`] are all settled, and after them
/// one in 32. The steps of that window wait for the device at every part, which the member's
/// steps after it do not: so the member's time as it runs is taken from the steps after the
/// window alone (`after`), and the window, begun again with the runner
/// ([`Traced::begin_again`]), is never in it. The pool keeps the steps past the window by what
/// shared the device with each, too, beyond the trace ([`Beside`]).
///
/// A part with more than one copy on the device (J11) has a runner a copy, each with its window
/// (`mag_by::Change::Step::copy`): a step is past the window once every copy there is past its
/// own, so that the steps of k copies are those of k copies running. The copies' steps are
/// tallied together, each a step of the part there.
#[derive(Clone, Debug, Default)]
struct Traced {
    settled: Tally,
    after: Tally,
    /// The settled steps of each copy since its runner last began, or, one that stays, was last
    /// told a new arrangement: its window is past at [`TRIAL_STEPS`].
    since: BTreeMap<u32, u64>,
}

impl Traced {
    /// Whether the settled windows of the runners of all `copies` copies are past: a step told now
    /// is the member's as it runs.
    fn past(&self, copies: u32) -> bool {
        (0..copies.max(1)).all(|c| self.since.get(&c).is_some_and(|&n| n >= TRIAL_STEPS))
    }

    /// Tells a step of copy `copy`, of `copies` there: whether it is counted as settled.
    fn add(&mut self, seconds: f64, settled: bool, (copy, copies): (u32, u32)) -> bool {
        if self.past(copies) {
            self.after.add(seconds);
        }
        if settled {
            self.settled.add(seconds);
            *self.since.entry(copy).or_default() += 1;
        }
        settled
    }

    /// The part's runners begin again on the device, kept: each one's first item makes the
    /// kernels again, and its settled window is again before its steps are told as the member
    /// runs. A copy that runs on through a new arrangement makes no kernels, and settles a window
    /// again all the same: it is told the arrangement, not whether the figures of it were kept.
    fn begin_again(&mut self) {
        self.since.clear();
    }
}

/// The parts of other jobs that shared a device with a part's step: each a job's name and the
/// part's, that told a step on the device after the part's step before and before this one. A
/// part placed beside it that told no step in that time, whether it waited for its input or had
/// none left, is not in it: the set is of those stepping, not of those placed.
pub type Sharing = BTreeSet<(String, String)>;

/// The steps on a device past their runner's settled window of one part of a job, told while the
/// same parts of other jobs shared the device ([`Pool::shared`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Shared {
    /// The parts of other jobs that stepped between each of these steps and the one before it:
    /// empty, the part ran alone.
    pub sharing: Sharing,
    /// How many steps.
    pub count: u64,
    /// Their mean seconds.
    pub mean_seconds: f64,
    /// Their standard deviation over their mean, 0 for fewer than two.
    pub band: f64,
}

/// The steps of a job's part on a device past its runner's settled window, by the other jobs'
/// parts that shared the device with each ([`Sharing`]): keyed by the device, the job's name, the
/// part's, and the names of the job's parts on the device, the part's own among them, as it was
/// placed when it stepped. A copy's beside its learner are its own seconds
/// ([`Live::own_seconds`]). The pool keeps them for as long as it holds the job, wherever the job
/// goes meanwhile: a job placed beside the same parts again, with its own parts on the device as
/// they were, is priced at what it was measured at there.
type Beside = BTreeMap<(DeviceId, String, String, BTreeSet<String>), BTreeMap<Sharing, Tally>>;

/// The sets of [`Beside`] a share's trial was judged on, by the same keys: their figures stand
/// however few their steps.
type Tried = BTreeMap<(DeviceId, String, String, BTreeSet<String>), BTreeSet<Sharing>>;

/// Part `p` of `j` as [`Sharing`] and the names of a job's own parts name it on `d`: its name,
/// and `×k` after it where `j` holds k copies of it there, more than one (J11), so that a part
/// beside one copy and beside two are told apart.
fn shown(j: &Live, p: usize, d: &DeviceId) -> String {
    match copies_on(j, p, d) {
        0 | 1 => j.graph.parts[p].name.clone(),
        k => format!("{}×{k}", j.graph.parts[p].name),
    }
}

/// The parts of other jobs that run on device `d` under `jobs`, beside job `jobs[k]`'s, and each
/// part of its own of which it holds more than one copy there: the copies share the device with
/// each other as with another job's parts (J11). Each is named with its count there ([`shown`]).
fn sharing_on(jobs: &[Live], k: usize, d: &DeviceId) -> Sharing {
    let j = &jobs[k];
    let own = (j.arrangement.places.iter().enumerate())
        .filter(|&(i, place)| devices_of(place).contains(&d) && copies_on(j, i, d) > 1)
        .map(|(i, _)| (j.graph.job.name.clone(), shown(j, i, d)));
    jobs.iter()
        .enumerate()
        .filter(|&(o, _)| o != k)
        .flat_map(|(_, o)| {
            (o.arrangement.places.iter().enumerate())
                .filter(|(i, place)| runs_on(o, *i, place).contains(&d))
                .map(|(i, _)| (o.graph.job.name.clone(), shown(o, i, d)))
        })
        .chain(own)
        .collect()
}

/// Whether a part of a job other than `jobs[k]` runs on device `d` under `jobs`.
fn others_on(jobs: &[Live], k: usize, d: &DeviceId) -> bool {
    (jobs.iter().enumerate()).any(|(o, j)| {
        o != k
            && (j.arrangement.places.iter().enumerate())
                .any(|(i, place)| runs_on(j, i, place).contains(&d))
    })
}

/// The names of the parts of `j` that run on `d` as `j` is placed.
fn own_on(j: &Live, d: &DeviceId) -> BTreeSet<String> {
    (j.arrangement.places.iter().enumerate())
        .filter(|(i, place)| runs_on(j, *i, place).contains(&d))
        .map(|(i, _)| shown(j, i, d))
        .collect()
}

/// The names of the parts of `j` that run on `d` as `j` is placed, each once, whatever its count.
fn parts_on<'j>(j: &'j Live, d: &DeviceId) -> Vec<&'j String> {
    (j.arrangement.places.iter().enumerate())
        .filter(|(i, place)| runs_on(j, *i, place).contains(&d))
        .map(|(i, _)| &j.graph.parts[i].name)
        .collect()
}

/// The counts a part's copies on a device are raised to, in turn, from one (J11): each raise is
/// tried as a share is, so the counts double, each trial a step the sum predicts no gain from.
const RAISED: [u32; 2] = [2, 4];

/// The order of the steps told on a device, of any job, for [`Sharing`]: how many were told, and
/// for each copy of a job's part that told one, the place of its last among them.
#[derive(Clone, Debug, Default)]
struct Turns {
    told: u64,
    last: BTreeMap<(String, String, u32), u64>,
}

impl Turns {
    /// Tells a step of copy `copy` of part `part` of job `job`: the other jobs' parts, and the
    /// part's other copies on the device, that told one since its step before; none for its
    /// first.
    fn step(&mut self, job: &str, part: &str, copy: u32) -> Sharing {
        self.told += 1;
        let key = (job.to_owned(), part.to_owned(), copy);
        let Some(before) = self.last.insert(key, self.told) else {
            return Sharing::new();
        };
        self.last
            .iter()
            .filter(|((other, p, c), at)| {
                **at > before && (other != job || (p == part && *c != copy))
            })
            .map(|((other, p, _), _)| (other.clone(), p.clone()))
            .collect()
    }
}

/// Part `p`'s cost on device `d`, measured by job `j`'s trace once its settled steps there are at
/// least `at_least`: their mean, scaled so that the parts of the job on the device cost together
/// what the device's steps take an item as the member runs, past their settled windows. A
/// settled step waits for the device at both its ends, which steps that leave their work queued
/// for the next part do not; the settled seconds are each part's own, and their sum above the
/// member's time an item. So the parts are priced at their share of what they take together,
/// in proportion to their own seconds.
///
/// Where any part of the job placed on the device has told no step past its window there yet,
/// the trace cannot say what the member's steps take: with `past` the cost is not measured
/// (`None`), and otherwise it is the part's settled seconds, unscaled, above what the part costs
/// as the member runs.
fn traced_cost(
    j: &Live,
    p: usize,
    d: &DeviceId,
    stated: Cost,
    (at_least, past): (u64, bool),
) -> Option<Cost> {
    let t = j.trace.get(&(p, d.clone()))?;
    if t.settled.count < at_least.max(1) {
        return None;
    }
    // Every part of the job placed on the device, whether it has told a step or not.
    let (mut after, mut settled, mut whole) = (0.0, 0.0, true);
    for (q, place) in j.arrangement.places.iter().enumerate() {
        if !devices_of(place).contains(&d) {
            continue;
        }
        match j.trace.get(&(q, d.clone())) {
            Some(q) if q.settled.count > 0 && q.after.count > 0 => {
                after += q.after.mean();
                settled += q.settled.mean();
            }
            _ => {
                whole = false;
                break;
            }
        }
    }
    let scale = match whole && settled > 0.0 {
        true => after / settled,
        false if past => return None,
        false => 1.0,
    };
    // k copies there step at once, each a step in the time traced: the device's time a turn of
    // each is a k-th of it (J11), so that the k turns the load sums take what one step does.
    let copies = f64::from(copies_on(j, p, d).max(1));
    let cost = t.settled.cost(stated);
    Some(Cost {
        seconds_per_step: cost.seconds_per_step * scale / copies,
        ..cost
    })
}

/// A learner's take of a replicable part's results, as the job is placed, as the rate model weighs
/// it (M-2, [`Pool::takings`]): the part `source` whose copies' results the atomic part `learner`
/// takes, `k` a step ([`mag_by::Edge::take`]), at most `stale` versions old where the edge says
/// ([`mag_by::Edge::stale`]); the learner's device and the seconds of its step, its share of that
/// device's time; and each device a copy of `source` is on, in its place's order.
#[derive(Clone, Debug)]
struct Taking {
    source: usize,
    learner: usize,
    k: f64,
    stale: Option<f64>,
    device: DeviceId,
    learner_seconds: f64,
    /// Whether `learner_seconds` is a settled figure.
    learner_settled: bool,
    copies: Vec<CopyOn>,
}

/// The copies of a learner's source part on one device ([`Taking`]).
#[derive(Clone, Debug)]
struct CopyOn {
    device: DeviceId,
    /// How many copies there (J11).
    count: f64,
    /// The seconds of an item of one copy, the learner's share of the device not among them: the
    /// part's settled figure there where the device holds one copy, no part of another job, and
    /// the pool has one ([`Pool::settled`]), else the rate model's.
    seconds: f64,
    /// Whether `seconds` is a settled figure: the pool's of one copy alone; and beside another
    /// job's part, or of more copies than one, what was measured there so
    /// ([`Pool::shared_seconds`]), not a sum.
    settled: bool,
    /// Whether `seconds` is from an estimate, its device's offer stating no cost of the part and
    /// no figure of it settled there: a guess, which leaves no copy out ([`Taking::counted`]).
    guessed: bool,
    /// The version's lag to the device's member, in seconds: the blob's bytes the learner gives
    /// on its `version_of` edge over the member's fetch rate, and the same bytes over the
    /// learner's member's from it to the coordinator, which holds and gives each version. 0
    /// where no edge gives the part versions.
    lag: f64,
}

/// The seconds a copy stands idle, on average, to the end of a learner's step in whose last `held`
/// seconds it is given no item, its own of `item` seconds begun at a moment the step knows nothing
/// of: it ends in them with a chance of `held / item` and then idles half of them, or, where the
/// item is the shorter, ends in them always, half an item in.
fn idle(held: f64, item: f64) -> f64 {
    match held < item {
        true => held * held / (2.0 * item),
        false => held - item / 2.0,
    }
}

impl Taking {
    /// The summed rate of the copies `counted` says counted, in items a second, were each to run
    /// throughout, and the items a version period they make fewer than that, for the seconds each
    /// stands still in a learner's step of L seconds.
    ///
    /// The copy beside the learner on its device stands still for all of it. The others lose to
    /// the pacing, a coordinator's hold on what it gives out: while the learner steps, an idle
    /// copy is given an item only while the items out and the results made and not taken are
    /// fewer than K, the learner's take. Every copy has an item as the step begins, for each idle
    /// one was given one while the learner waited: the hold then, the edge's staleness times K,
    /// is more than the copies the device rule counts come to, but for a few that the items lost
    /// here may add. So in the step only K less the copies are begun, by the first copies to end
    /// theirs. The rest of the step, L less those items over the copies' rate, is held: a copy
    /// that ends its item in it stands idle to the step's end ([`idle`]). None does where K is at
    /// least the copies and the items they end in a step.
    ///
    /// The copy whose item makes a batch whole begins its next with the step and not at any
    /// moment, and is taken to end none in it: each is that copy in its share of their rate, and
    /// loses that much less, so that one copy alone loses nothing. And copies that make K in the
    /// step, each beginning an item with it and every item ended in it, have the next batch whole
    /// as it ends and begin the next step together again: they make K in L, the learner's step
    /// the period. None beside the learner does, standing still for the step.
    fn made(&self, counted: &dyn Fn(&DeviceId) -> bool) -> (f64, f64) {
        let l = self.learner_seconds;
        let copies: Vec<&CopyOn> = (self.copies.iter())
            .filter(|c| counted(&c.device) && c.seconds > 0.0)
            .collect();
        let (mut others, mut beside, mut count) = (0.0, 0.0, 0.0);
        for c in &copies {
            count += c.count;
            match c.device == self.device {
                true => beside += c.count / c.seconds,
                false => others += c.count / c.seconds,
            }
        }
        let rate = others + beside;
        let held = match others > 0.0 {
            true => (l - (self.k - count).max(0.0) / others).max(0.0),
            false => 0.0,
        };
        let in_step = |c: &&CopyOn| c.count * (l / c.seconds).floor();
        if beside == 0.0
            && copies.iter().all(|c| c.seconds <= l)
            && copies.iter().map(in_step).sum::<f64>() >= self.k
        {
            return (rate, rate * l - self.k);
        }
        let idled: f64 = (copies.iter())
            .filter(|c| c.device != self.device)
            .map(|c| {
                let of = 1.0 / c.seconds;
                c.count * of * idle(held, c.seconds) * (1.0 - of / rate)
            })
            .sum();
        (rate, beside * l + idled)
    }

    /// The version period P, in seconds, with the copies `counted` says counted: the time between
    /// the learner's steps, the greater of a step's seconds L and what the copies take to make K
    /// results. At their summed rate R less the items a period E they stand still for
    /// ([`Taking::made`]), P × R − E = K gives P = (K + E) / R. With no copy counted it is never
    /// over: infinite.
    fn period(&self, counted: &dyn Fn(&DeviceId) -> bool) -> f64 {
        let (rate, fewer) = self.made(counted);
        if rate <= 0.0 {
            return f64::INFINITY;
        }
        ((self.k + fewer) / rate).max(self.learner_seconds)
    }

    /// The rate of the copies `counted` says counted, in items a second, less what they stand
    /// still for in each period: K over the period, where the copies and not the learner bound it.
    fn copies_rate(&self, counted: &dyn Fn(&DeviceId) -> bool) -> f64 {
        let (rate, fewer) = self.made(counted);
        match rate > 0.0 {
            true => rate - fewer / self.period(counted),
            false => 0.0,
        }
    }

    /// The rate the loop runs at, in items a second: K over the period of the copies the device
    /// rule counts, which is the lesser of theirs and the learner's.
    fn rate(&self) -> f64 {
        let counted = self.counted();
        self.k / self.period(&|d| counted.contains(d))
    }

    /// The take with `count` copies on `device`, each an item in `seconds`, or in the seconds it
    /// takes now where that is none, and every other copy as it is.
    fn with(&self, device: &DeviceId, count: u32, seconds: Option<f64>) -> Taking {
        let mut with = self.clone();
        for c in with.copies.iter_mut().filter(|c| &c.device == device) {
            c.count = f64::from(count);
            c.seconds = seconds.unwrap_or(c.seconds);
        }
        with
    }

    /// The learner's rate in the items it takes: K times its steps a second.
    fn learner_rate(&self) -> f64 {
        match self.learner_seconds > 0.0 {
            true => self.k / self.learner_seconds,
            false => f64::INFINITY,
        }
    }

    /// The devices whose copies are counted, by the device rule (M-2): a copy on device d is
    /// counted only while T_d + F_d + L ≤ s × P_d, its item's seconds T_d, its version's lag F_d
    /// and the learner's step L within the staleness s, in periods P_d. A result begun under a
    /// version is taken stale once more than s versions are given after it, and what its age when
    /// taken is made of is the three: the learner's step in progress as its item began, the way of
    /// that step's version to its copy, and the item (the crate's doc derives it).
    ///
    /// P_d is the period with d's copy counted ([`Taking::period`]): one device has one answer, for
    /// placing and for taking off alike, and a copy taken off does not raise its own bound. Of
    /// several that break it, the one furthest past its own bound is left out first, the period
    /// worked again without it, until every copy counted keeps the rule: what a slow copy left out
    /// takes from the sum is not held against one that keeps the rule without it, and beside the
    /// learner, where the bound is the lesser, the slow one may be the shorter. Every copy counts where the edge states
    /// no staleness.
    ///
    /// The copy beside the learner has another s periods to be learnt from in: it stands still for
    /// the learner's step in each, and its result, which comes only while the learner waits, is
    /// in the next batch and waits for none. So its item's own seconds and its lag are held to
    /// s × (P_d − L). With the others' bound in its place a copy that has little of each period
    /// left to run in would be counted, and its results come too old.
    ///
    /// The last device is counted whatever its figure. Its copy's results alone make each batch,
    /// so from the beginning of an item to its result's being taken the learner ends no step but
    /// the one it was in: the result is one version older than its item's, and too old only by a
    /// lag of whole periods, which ends as the learner then waits and gives no version.
    ///
    /// A copy whose figure is an estimate is counted, and puts no other out: the rest are judged
    /// among themselves. What stands for a cost no offer states is the slowest any other states,
    /// and held to the rule it would keep the device idle for that one's sake. Counted until it has
    /// a figure of its own, a copy there is weighed as any job's is, and measured.
    fn counted(&self) -> BTreeSet<&DeviceId> {
        let (mut counted, _) = self.judged(|c| !c.guessed);
        counted.extend(
            (self.copies.iter())
                .filter(|c| c.guessed)
                .map(|c| &c.device),
        );
        counted
    }

    /// The devices the rule counts were the loop's copies those of `among` alone, and each copy
    /// left out, in the order the rule leaves them out: its item and lag, and its bound, worked
    /// with it counted.
    fn judged(
        &self,
        among: impl Fn(&CopyOn) -> bool,
    ) -> (BTreeSet<&DeviceId>, Vec<(&CopyOn, f64)>) {
        let mut counted: BTreeSet<&DeviceId> = (self.copies.iter())
            .filter(|c| among(c))
            .map(|c| &c.device)
            .collect();
        let mut left = Vec::new();
        let Some(stale) = self.stale else {
            return (counted, left);
        };
        let bound = |c: &CopyOn, period: f64| match c.device == self.device {
            true => stale * (period - self.learner_seconds),
            false => stale * period - self.learner_seconds,
        };
        let past = |c: &CopyOn, period: f64| c.seconds + c.lag - bound(c, period);
        while counted.len() > 1 {
            let period = self.period(&|d| counted.contains(d));
            let worst = (self.copies.iter())
                .filter(|c| counted.contains(&c.device) && past(c, period) > 0.0)
                .max_by(|a, b| past(a, period).total_cmp(&past(b, period)));
            match worst {
                Some(c) => {
                    counted.remove(&c.device);
                    left.push((c, bound(c, period)));
                }
                None => break,
            };
        }
        // The last device is counted, and more than one copy on it past the rule are late all the
        // same: they go back to the count before.
        let last = |c: &&CopyOn| counted.contains(&c.device) && c.count > 1.0;
        if counted.len() == 1
            && let Some(c) = self.copies.iter().find(last)
        {
            let bound = bound(c, self.period(&|d| counted.contains(d)));
            if c.seconds + c.lag > bound {
                left.push((c, bound));
            }
        }
        (counted, left)
    }

    /// The devices whose copies are late: not counted ([`Taking::counted`]) among the copies with
    /// a settled figure, each with why, of the part `part` ([`Removal::Late`]). A copy with none is
    /// placed to be measured, as any copy is, though not counted where the cost its offer states
    /// breaks the rule; once its own figure breaks it, it is taken off and no longer placed. More
    /// than one copy on a device (J11) go back to the count before ([`Pool::take_off_late`]).
    ///
    /// A figure no step has settled, which may be a guess of a second an item where the offers
    /// state no cost, puts no other copy out: a copy without one is not in the period, which is
    /// the longer for it, and none is late before the learner's step has settled. That holds
    /// nothing up: the learner steps, and a faster copy ends its items, more often than a copy
    /// ends one that is longer than the bound.
    fn late(&self, part: &str) -> Vec<(DeviceId, Removal)> {
        if !self.learner_settled {
            return Vec::new();
        }
        (self.judged(|c| c.settled).1.into_iter())
            .map(|(c, bound)| {
                let removal = Removal::Late {
                    part: part.to_string(),
                    device: c.device.clone(),
                    seconds: c.seconds + c.lag,
                    bound,
                };
                (c.device.clone(), removal)
            })
            .collect()
    }

    /// The figures [`Taking::late`] judges by, of each device whose own is settled.
    fn aged(&self, part: &str) -> Vec<Aged> {
        let Some(stale) = self.stale.filter(|_| self.learner_settled) else {
            return Vec::new();
        };
        let (counted, _) = self.judged(|c| c.settled);
        (self.copies.iter().filter(|c| c.settled))
            .map(|c| Aged {
                part: part.to_string(),
                device: c.device.clone(),
                item: c.seconds,
                lag: c.lag,
                learner: self.learner_seconds,
                period: self.period(&|d| *d == c.device || counted.contains(d)),
                stale,
                beside: c.device == self.device,
            })
            .collect()
    }
}

/// What the device rule weighs of the copies on one device whose figures are settled
/// ([`Pool::aged`]), in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Aged {
    /// The part whose copies they are, a learner's source.
    pub part: String,
    pub device: DeviceId,
    /// An item of a copy there, T: its own seconds, none of the learner's among them.
    pub item: f64,
    /// Its version's lag, F: the way from the learner's member to the coordinator and on.
    pub lag: f64,
    /// The learner's step, L.
    pub learner: f64,
    /// The version period, P, with this device's copies counted beside those the rule counts.
    pub period: f64,
    /// The edge's staleness, s.
    pub stale: f64,
    /// Whether the learner is on this device.
    pub beside: bool,
}

impl Aged {
    /// How much of its bound the copy takes, over 1 where it is late: T + F + L over s × P; and
    /// beside the learner, T + F over s × (P − L). Infinite where the bound leaves it no time, as
    /// beside a learner whose steps are the whole period.
    pub fn share(&self) -> f64 {
        let own = self.item + self.lag;
        let (takes, bound) = match self.beside {
            true => (own, self.stale * (self.period - self.learner)),
            false => (own + self.learner, self.stale * self.period),
        };
        match bound > 0.0 {
            true => takes / bound,
            false => f64::INFINITY,
        }
    }
}

/// A running job a share's trial slowed: its name, its rate alone there before and its band,
/// and its arrangement then, its counts of copies with its places.
type SlowedBy = (String, (f64, f64), Arrangement);

/// A job a share's trial slowed, at its end: its name, the job if the pool still holds it, its
/// rate alone before the trial and its band, and whether it is still where it was.
type SlowedNow<'a> = (&'a str, Option<&'a Live>, (f64, f64), bool);

/// A share's trial to begin: the job placed from waiting, its priority aged by its wait, the
/// running jobs it slowed, and the devices it shares with them, each with its part there.
struct ShareToTry {
    job: usize,
    priority: f64,
    slowed: Vec<SlowedBy>,
    shared: Vec<(usize, DeviceId)>,
}

/// A move on trial (J6): made where its gain and stop overlap in their bands.
#[derive(Clone, Debug)]
struct OnTrial {
    /// The place in the ledger of the entry that made the move.
    entry: u64,
    /// The pool's time then.
    began: f64,
    /// The seconds it may take: [`TRIAL_SHARE`] of the job's remaining time at `rate_before`; for a
    /// share's trial, its window and [`SHARE_STEPS`] past it at the slowest the sum predicts of a
    /// step on a device shared or of an item of a job there.
    seconds: f64,
    /// Where the job's parts were.
    back: Vec<Place>,
    /// The counts of its parts' copies then ([`Arrangement::counts`]).
    counts: Vec<CopyCount>,
    /// Whether it is a raise's trial: a count of a part's copies on a device raised, measured as
    /// a share's trial of the part beside its own copies ([`Pool::raises`]).
    raise: bool,
    /// The job's rate there, measured, and its band.
    rate_before: (f64, f64),
    /// The rate the move predicted, and its band.
    rate_predicted: (f64, f64),
    /// Each part moved, with the device it moved to: for a share's trial, each part of the job
    /// placed from waiting on a device it shares, with that device.
    moved: Vec<(usize, DeviceId)>,
    /// For a share's trial, each running job on a device the job was placed on beside it, with its
    /// rate alone there before, measured, and its band, and its places then; empty for a move's
    /// trial (J6).
    slowed: Vec<SlowedBy>,
    /// For a share's trial, the job's priority when it was placed, aged by its wait: the share is
    /// judged at it, as it was chosen at it, and not at the wait of 0 its placing begins.
    priority: f64,
}

impl Live {
    /// The seconds of a step of part `p` on `d`, told at `at` as `seconds`, that were the part's
    /// own. A copy beside its learner stands still while that steps, and its step is told from its
    /// beginning to its end: what of the learner's steps lies between the two is taken off. There
    /// is one such copy at most, so that its step takes them all: a device's copies are raised
    /// only where it holds no other part ([`Pool::raisable`]), and a learner is not moved.
    fn own_seconds(&mut self, p: usize, d: &DeviceId, seconds: f64, at: f64) -> f64 {
        for e in self.graph.edges.iter().filter(|e| e.take.is_some()) {
            if e.to.as_ref() == Some(&self.graph.parts[p].name)
                && let Some(q) = self.graph.parts.iter().position(|q| q.name == e.from)
                && devices_of(&self.arrangement.places[q]).contains(&d)
            {
                let learnt = self.learnt.entry((q, d.clone())).or_default();
                learnt.push((at - seconds, at));
            }
        }
        // What was told before this step ended is no part of the copy's next.
        let learnt = self.learnt.remove(&(p, d.clone())).unwrap_or_default();
        let within = |(from, to): (f64, f64)| (to.min(at) - from.max(at - seconds)).max(0.0);
        seconds - learnt.into_iter().map(within).sum::<f64>()
    }

    /// Whether it is on a move's trial (J6), which nothing but going back moves it from. A job on
    /// a share's trial may be stopped or squeezed as any running job: the move ends its trial,
    /// not judged.
    fn moving_trial(&self) -> bool {
        self.trial.as_ref().is_some_and(|t| t.slowed.is_empty())
    }

    /// Its items without a result, if it has an end the pool knows: a service has none.
    fn items_left(&self) -> Option<u64> {
        match self.service {
            true => None,
            false => self.items.map(|n| n.saturating_sub(self.done)),
        }
    }

    /// The parts with an edge out of the job, and those whose results a part takes: an item is done
    /// once each has its result.
    fn result_parts(&self) -> Vec<&str> {
        // A state edge carries no item's result: its state comes once, at the end. Nor does an
        // edge that gives a weight's next version ([`mag_by::Edge::version_of`]). A replicable
        // part whose results a learner takes ([`mag_by::Edge::take`]) has its result counted when
        // they are taken, once, so an item is not done before.
        (0..self.graph.edges.len())
            .filter(|&k| {
                let e = &self.graph.edges[k];
                (e.to.is_none() && !self.graph.is_state(k) && e.version_of.is_none())
                    || e.take.is_some()
            })
            .map(|k| self.graph.edges[k].from.as_str())
            .collect()
    }

    /// Takes a step `ran` ran on `item` in `seconds`: counted for an item without a result. A
    /// learner's step (M-2, [`mag_by::Edge::take`]) is numbered by its step, not by an item, and
    /// takes K items' results at once: its step k is no item k's, and is not counted. No move
    /// runs it again, as its place, which holds its state, is kept.
    fn step(&mut self, ran: Runner, item: u64, seconds: f64) {
        let part = Some(self.graph.parts[ran.0].name.as_str());
        let learner =
            (self.graph.edges.iter()).any(|e| e.take.is_some() && e.to.as_deref() == part);
        if !learner && self.items.is_some_and(|n| item < n) && !self.has_results(item) {
            let by = self.steps.entry(item).or_default();
            *by.entry(ran).or_insert(0.0) += seconds;
        }
    }

    /// Keeps of the steps on items without a result those of the runners `stays` says run on: the
    /// others' are lost, and run again.
    fn keep_steps(&mut self, stays: impl Fn(&Graph, &Runner) -> bool) {
        let graph = &self.graph;
        self.steps.retain(|_, by| {
            by.retain(|ran, _| stays(graph, ran));
            !by.is_empty()
        });
    }

    /// Counts the result of `part` for `item`, once.
    fn result(&mut self, part: &str, item: u64) {
        let was = self.has_results(item);
        Arc::make_mut(&mut self.results).insert((part.into(), item));
        if !was && self.has_results(item) {
            self.steps.remove(&item);
            if self.items.is_some_and(|n| item < n) {
                self.done += 1;
            }
        }
    }

    /// Whether every part with an edge out of the job has a result for `item`.
    fn has_results(&self, item: u64) -> bool {
        self.result_parts()
            .iter()
            .all(|p| self.results.contains(&((*p).to_string(), item)))
    }

    /// Its priority: its graph's, held to its stamp's ceiling.
    fn priority(&self) -> u32 {
        match self.stamp.priority_ceiling {
            Some(ceiling) => self.graph.job.priority.min(ceiling),
            None => self.graph.job.priority,
        }
    }

    fn waiting(&self) -> bool {
        self.arrangement
            .places
            .iter()
            .any(|p| matches!(p, Place::Waiting))
    }

    /// The groups placed as one: each chain's parts, or each run of them between its cuts where
    /// it is divided ([`Live::cuts`]), and each atomic part outside a chain, each back part
    /// ([`mag_by::Part::with`]) in its forward part's group.
    fn groups(&self) -> Vec<Vec<usize>> {
        let g = &self.graph;
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (c, chain) in g.chains.iter().enumerate() {
            let parts: Vec<usize> = (chain.parts.iter())
                .filter_map(|n| g.parts.iter().position(|p| &p.name == n))
                .collect();
            let mut begin = 0;
            for &cut in self.cuts.get(&c).into_iter().flatten() {
                groups.push(parts[begin..cut].to_vec());
                begin = cut;
            }
            groups.push(parts[begin..].to_vec());
        }
        for i in 0..g.parts.len() {
            if !copied(g, i)
                && g.parts[i].with.is_none()
                && !groups.iter().any(|gr| gr.contains(&i))
            {
                groups.push(vec![i]);
            }
        }
        // A back part goes where its forward part goes, in its group: a pair is one group.
        for (i, part) in g.parts.iter().enumerate() {
            let Some(forward) = &part.with else { continue };
            let f = g.parts.iter().position(|p| &p.name == forward);
            match groups
                .iter_mut()
                .find(|gr| f.is_some_and(|f| gr.contains(&f)))
            {
                Some(group) => group.push(i),
                None => groups.push(vec![i]),
            }
        }
        groups
    }
}

/// A pool: its members, their offers, its jobs, and its ledger: what it began with and every
/// change it was told, with the record of the loop's run on each.
#[derive(Clone, Debug)]
pub struct Pool {
    members: Vec<Member>,
    offers: Vec<Offer>,
    jobs: Vec<Live>,
    ledger: Ledger,
    now: f64,
    /// For each member with a device in the pool, the pool's time when it last held a part, or,
    /// if it has held none since its devices joined, when they did. Kept from the changes alone,
    /// so a replay keeps it the same.
    held: BTreeMap<String, f64>,
    /// In a trial of a wanted kind that names no backend, the device added for it: no pin to a
    /// backend is met on it, since the kind does not say which it has.
    unnamed_backend: Option<DeviceId>,
    /// For each member, the weights it holds as far as the pool knows: those of each part it has
    /// run a step of, less those it said it dropped. Kept from the changes alone.
    holds: BTreeMap<String, BTreeSet<String>>,
    /// The steps told of each unit, by name and version, on each device, of any job: the device
    /// of a step is the one of its member where its part was placed. Kept from the changes alone.
    measured: BTreeMap<(DeviceId, String, u32), Tally>,
    /// Of those, the settled ones told with no part of another job on the device, each its own
    /// seconds, the learner's a copy beside one stands still for not among them
    /// ([`Live::own_seconds`]): what the device takes for the unit alone ([`Pool::settled`]).
    alone: BTreeMap<(DeviceId, String, u32), Tally>,
    /// What each device last joined with, though it has left since: one that joins with another
    /// offer is measured and tried anew, `measured`, `alone`, `beside` and `tried` emptied of it.
    /// Kept from the changes alone.
    offered: BTreeMap<DeviceId, Offer>,
    /// The order of the steps told on each device, of the jobs the pool holds, whether placed
    /// there or not: a step said from a device its part has left still ran on it. Kept from the
    /// changes alone.
    turns: BTreeMap<DeviceId, Turns>,
    /// The steps of each job's parts past their runners' settled windows, by what shared their
    /// device. Kept from the changes alone.
    beside: Beside,
    /// The sets a share's trial was judged on. Kept from the changes alone.
    tried: Tried,
    /// The fetches ahead of a move asked of members and not yet said fetched, by job
    /// ([`FetchAhead`]). Kept from the changes alone.
    ahead: BTreeMap<String, Vec<FetchAhead>>,
    /// The parts of running jobs each device held after the loop last ran, each a job's name and
    /// the part's index: a device that held one it no longer holds has been freed since. Kept
    /// from the changes alone.
    placed: BTreeMap<DeviceId, BTreeSet<(String, usize)>>,
    /// The devices freed or joined and not yet weighed for a spread: freed by a move the loop
    /// made, freed or joined while a job that may spread there was on trial, or in a run that
    /// could list no spread, past [`EXHAUSTIVE`]. Kept from the changes alone.
    freed: BTreeSet<DeviceId>,
    /// Whether the loop last ran past that bound, so that it listed no spread: the next run would
    /// find no more, unless something changes. Kept from the changes alone.
    unlisted: bool,
    /// Each job's reasons for parts kept off devices before listing, as its last record that
    /// carries it says them ([`Record::kept_off`]): a run writes a job's only where they differ.
    /// Kept from the changes alone.
    kept: BTreeMap<String, Vec<Removal>>,
    /// The jobs with state the change being taken has ended for a place they lost, for its
    /// record ([`Record::lost`]); empty between changes.
    losing: Vec<mag_by::Lost>,
}

/// One candidate under construction: the jobs as they would be, and what was left out.
#[derive(Clone)]
struct Built {
    jobs: Vec<Live>,
    moves: Vec<Move>,
    left_out: Vec<(String, Removal)>,
    no_copy: Option<Removal>,
    /// The running jobs it moves (J6), by index, each with how.
    migrated: Vec<(usize, Move)>,
    /// For a raise (J11), the seconds its trial may take ([`Pool::raises`]).
    raise_seconds: Option<f64>,
}

impl Pool {
    /// A pool of these members and their devices' offers, holding no job, at time 0. Of two
    /// reports of one member the lower trust stands, and of two offers for one device the later,
    /// as when they join. Its ledger is a first one, written by this crate's [`VERSION`].
    pub fn new(members: Vec<Member>, offers: Vec<Offer>) -> Self {
        Pool::begin(members, offers, 0.0)
    }

    /// A pool begun from a description, as a pool file holds one: its members, offers and time.
    /// A description of a pool that holds jobs is refused.
    pub fn from_description(d: &Description) -> Result<Pool, HoldsJobs> {
        if !d.jobs.is_empty() {
            return Err(HoldsJobs {
                jobs: d.jobs.iter().map(|h| h.arrangement.job.clone()).collect(),
            });
        }
        Ok(Pool::begin(d.members.clone(), d.offers.clone(), d.at))
    }

    /// Of two offers for one device the later stands, as a join replaces the earlier offer.
    fn begin(members: Vec<Member>, given: Vec<Offer>, at: f64) -> Self {
        let mut offers: Vec<Offer> = Vec::new();
        for o in given {
            offers.retain(|x| x.device != o.device);
            offers.push(o);
        }
        offers.sort_by(|a, b| a.device.cmp(&b.device));
        let mut pool = Pool {
            members: Vec::new(),
            offers: offers.clone(),
            jobs: Vec::new(),
            ledger: Ledger {
                at,
                written_by: Some(VERSION.into()),
                follows: None,
                members: members.clone(),
                offers,
                entries: Vec::new(),
            },
            now: at,
            held: BTreeMap::new(),
            unnamed_backend: None,
            holds: BTreeMap::new(),
            measured: BTreeMap::new(),
            alone: BTreeMap::new(),
            offered: BTreeMap::new(),
            turns: BTreeMap::new(),
            beside: BTreeMap::new(),
            tried: BTreeMap::new(),
            ahead: BTreeMap::new(),
            placed: BTreeMap::new(),
            freed: BTreeSet::new(),
            unlisted: false,
            kept: BTreeMap::new(),
            losing: Vec::new(),
        };
        for m in members {
            pool.add_member(m);
        }
        pool.offered = (pool.offers.iter())
            .map(|o| (o.device.clone(), o.clone()))
            .collect();
        for m in pool.present() {
            pool.held.insert(m, at);
        }
        pool
    }

    /// The pool a ledger describes: begun with its time, members and offers, then told each
    /// change at its time, each record compared with the one logged. Its own ledger is then the
    /// same, its header too: which version wrote it and which ledger it follows are as logged.
    ///
    /// The end of a job the pool did not hold is replayed as it was logged. [`Pool::apply`]
    /// refuses it now (`ChangeError::NoJob`), but before it did, it took one as any end, and a
    /// ledger written then may hold it; its record is still the one the loop makes.
    pub fn replay(ledger: &Ledger) -> Result<Pool, ReplayError> {
        let mut pool = Pool::begin(ledger.members.clone(), ledger.offers.clone(), ledger.at);
        pool.ledger.written_by.clone_from(&ledger.written_by);
        pool.ledger.follows.clone_from(&ledger.follows);
        for (entry, e) in ledger.entries.iter().enumerate() {
            match pool.take(e.change.clone(), e.at) {
                Ok(record) if record == &e.record => {}
                Ok(_) => return Err(ReplayError::Differs { entry }),
                Err(error) => return Err(ReplayError::Refused { entry, error }),
            }
        }
        Ok(pool)
    }

    /// A pool that follows `old`, a ledger another version of this crate wrote, begun at `at` from
    /// its facts alone; its ledger's header names the ledger it follows, `follows`.
    ///
    /// A ledger replays only on the version that wrote it, since another version's loop may
    /// decide otherwise (`ReplayError::Differs`). So the old ledger's decisions are not taken:
    /// only what it was told. The new pool begins with the members as the old one knew them, each
    /// at the lowest trust and the shortest time to give a device back it was reported with, and
    /// the devices it held when the old ledger ends, every device that joined and has not left.
    /// Then each job it held, submitted and not ended, is submitted again at `at`, with its graph
    /// and its stamp, in the order it arrived, and the loop places it as on any arrival. Each
    /// submission is an entry of the new ledger, so that the new ledger replays by itself.
    ///
    /// A job submitted again starts waiting from 0, and is placed afresh: the ledger's words
    /// carry no job held where it was, nor its time waited, so a pool beginning from them could
    /// not be replayed from its own ledger. A job this version refuses, as a graph its check now
    /// refuses, is left out and returned, with why. A service's asks are taken again after every
    /// job is, in the order they were, so its items keep their numbers.
    pub fn follow(old: &Ledger, follows: &str, at: f64) -> (Pool, Vec<(String, ChangeError)>) {
        let mut members: Vec<Member> = Vec::new();
        let mut report = |m: &Member| match members.iter_mut().find(|x| x.name == m.name) {
            Some(known) => {
                known.trust = known.trust.min(m.trust);
                known.give_back_seconds = known.give_back_seconds.min(m.give_back_seconds);
                // The later report's units and fetch rate stand, each where it states one, as in
                // the pool that wrote the ledger.
                if m.units.is_some() {
                    known.units = m.units.clone();
                }
                if m.fetch_bytes_per_second.is_some() {
                    known.fetch_bytes_per_second = m.fetch_bytes_per_second;
                }
            }
            None => members.push(m.clone()),
        };
        old.members.iter().for_each(&mut report);
        let mut offers: BTreeMap<DeviceId, Offer> = old
            .offers
            .iter()
            .map(|o| (o.device.clone(), o.clone()))
            .collect();
        let mut jobs: Vec<(Graph, Stamp, Vec<InputItems>, bool)> = Vec::new();
        // A service's asks, carried with it.
        let mut asks: Vec<Change> = Vec::new();
        let mut ended: Vec<Change> = Vec::new();
        for e in &old.entries {
            match &e.change {
                Change::Join { member, offer } => {
                    if let Some(m) = member {
                        report(m);
                    }
                    offers.insert(offer.device.clone(), offer.clone());
                }
                Change::Leave { device } | Change::GiveUp { device, .. } => {
                    offers.remove(device);
                }
                Change::Report { member } => report(member),
                Change::Submit {
                    graph,
                    stamp,
                    items,
                    service,
                } => jobs.push((graph.clone(), stamp.clone(), items.clone(), *service)),
                Change::Ask { .. } => asks.push(e.change.clone()),
                Change::End { job } | Change::Done { job } | Change::Failed { job, .. } => {
                    jobs.retain(|(g, _, _, _)| &g.job.name != job);
                    asks.retain(|a| !matches!(a, Change::Ask { job: j, .. } if j == job));
                }
                // What ran of a job is this coordinator's to know, not the pool's.
                Change::Step { .. }
                | Change::Result { .. }
                | Change::State { .. }
                | Change::Weights { .. }
                | Change::WeightsGiven { .. }
                | Change::Stale { .. }
                | Change::Dropped { .. }
                | Change::Fetched { .. }
                | Change::Differs { .. } => {}
                // A run on the timer changes nothing but the time, which the new pool begins at.
                Change::Tick => {}
                Change::Ended { .. } => ended.push(e.change.clone()),
            }
            // A job with state the change ended for a place it lost is gone as an end is.
            for lost in &e.record.lost {
                jobs.retain(|(g, _, _, _)| g.job.name != lost.job);
                asks.retain(|a| !matches!(a, Change::Ask { job: j, .. } if *j == lost.job));
            }
        }
        let mut pool = Pool::begin(members, offers.into_values().collect(), at);
        pool.ledger.follows = Some(follows.into());
        // The leases that ended, so that their certificates stay refused.
        for change in ended {
            pool.take(change, at)
                .expect("an end of a lease is always taken");
        }
        let mut refused = Vec::new();
        for (graph, stamp, items, service) in jobs {
            let job = graph.job.name.clone();
            if let Err(e) = pool.apply(
                Change::Submit {
                    graph,
                    stamp,
                    items,
                    service,
                },
                at,
            ) {
                refused.push((job, e));
            }
        }
        // A service's asks after it, in order, each an entry of the new ledger: its items are
        // numbered as before. Those of a service left out are left out with it.
        for ask in asks {
            if let Change::Ask { job, .. } = &ask
                && pool.jobs.iter().any(|j| &j.graph.job.name == job)
            {
                pool.apply(ask, at)
                    .expect("an ask carried of a service held is taken as it was");
            }
        }
        (pool, refused)
    }

    /// What the pool began with, then every change it took, with the record of each. Its host
    /// writes each entry when the change is taken, before acknowledging it, and restores the pool
    /// with [`Pool::replay`]; the pool itself writes nothing.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Every run of the loop so far, in order.
    pub fn records(&self) -> impl ExactSizeIterator<Item = &Record> {
        self.ledger.entries.iter().map(|e| &e.record)
    }

    /// Whether a job the pool holds waits, a part of it with no place, while the pool holds a
    /// member: what a coordinator's timer runs the loop for.
    pub fn waits_with_members(&self) -> bool {
        !self.members.is_empty() && self.jobs.iter().any(Live::waiting)
    }

    /// Where a job's parts are, if the pool holds it.
    pub fn arrangement(&self, job: &str) -> Option<&Arrangement> {
        self.jobs
            .iter()
            .find(|j| j.graph.job.name == job)
            .map(|j| &j.arrangement)
    }

    /// The fetches ahead of a move asked of members and not yet said fetched
    /// ([`Record::fetch_ahead`], [`Change::Fetched`]), in the order of the jobs' names: kept from
    /// the changes alone, so that a coordinator begun again from its ledger asks each again of
    /// its member when it joins.
    pub fn fetching_ahead(&self) -> impl Iterator<Item = &FetchAhead> {
        self.ahead.values().flatten()
    }

    /// The place in the ledger of the entry that last changed where a job's parts are, or that
    /// began its runners again, its submission's if none since, if the pool holds it: the number
    /// its host gives that arrangement of the job's work. It only grows while the pool holds the
    /// job, a job submitted again under a name starts above every number of the one before, and
    /// [`Pool::replay`] gives the same, since it is kept from the changes alone. A step or a
    /// result changes it only where it ends the job's trial by going back ([`Record::trials`]); a
    /// change that places the job where it was does not. A [`Change::Differs`] changes it, no
    /// part moving, for each job it begins the runners of again ([`Event::Differs`]): a member
    /// whose runners of the job are gone, as when its program was started again, lost what they
    /// held, so the job's runners begin again, and each item without a result runs again from its
    /// first part, but for what a copy that shares the items holds on another member: it runs on,
    /// and says this number from then on.
    pub fn arranged(&self, job: &str) -> Option<u64> {
        self.jobs
            .iter()
            .find(|j| j.graph.job.name == job)
            .map(|j| j.arranged)
    }

    /// The pool as an author sees it: its members and offers, where each job is and how long each
    /// waiting one has waited, at the pool's time, and the file formats it reads.
    pub fn describe(&self) -> Description {
        Description {
            at: self.now,
            members: self.members.clone(),
            offers: self.offers.clone(),
            jobs: self
                .jobs
                .iter()
                .map(|j| Held {
                    arrangement: j.arrangement.clone(),
                    priority: j.priority(),
                    waited_seconds: j.waited,
                })
                .collect(),
            formats: [
                (GRAPH_FORMAT, GRAPH_VERSION),
                (LEDGER_FORMAT, LEDGER_VERSION),
                (POOL_FORMAT, POOL_VERSION),
            ]
            .into_iter()
            .flat_map(|(name, newest)| {
                (1..=newest).map(move |version| Format {
                    name: name.into(),
                    version,
                })
            })
            .collect(),
        }
    }

    /// The record [`Pool::submit`] would make of this graph and stamp at `at` seconds, or its
    /// refusal. The pool is left as it is: it holds no new job, keeps no record and does not move
    /// its time. A graph with state ([`mag_by::Graph::holds_state`]), which is submitted with its
    /// items, is planned as one with an end: where it goes does not depend on how many.
    pub fn plan(&self, graph: &Graph, stamp: &Stamp, at: f64) -> Result<Record, ChangeError> {
        let mut trial = Pool {
            members: self.members.clone(),
            offers: self.offers.clone(),
            jobs: self.jobs.clone(),
            ledger: Ledger::default(),
            now: self.now,
            held: self.held.clone(),
            unnamed_backend: None,
            holds: self.holds.clone(),
            measured: self.measured.clone(),
            alone: self.alone.clone(),
            offered: self.offered.clone(),
            turns: self.turns.clone(),
            beside: self.beside.clone(),
            tried: self.tried.clone(),
            ahead: self.ahead.clone(),
            placed: self.placed.clone(),
            freed: self.freed.clone(),
            unlisted: self.unlisted,
            kept: self.kept.clone(),
            losing: Vec::new(),
        };
        // A job with state must have an end: it is planned as submitted with one item of each
        // input, as a submission is taken, its time checked and the trials it ends ended.
        let items = match has_state(graph) {
            true => (graph.inputs.iter())
                .map(|input| mag_by::InputItems {
                    input: input.name.clone(),
                    dtype: (graph.edges.iter())
                        .find(|e| e.from == input.name)
                        .map_or(mag_by::Dtype::Bytes, |e| e.dtype),
                    shape: Vec::new(),
                    items: vec![String::new()],
                })
                .collect(),
            false => Vec::new(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph.clone(),
            stamp: stamp.clone(),
            items,
        };
        trial.apply(submit, at).cloned()
    }

    /// What the pool asks of its host at `at` seconds: the kind of device it most wants
    /// ([`Pool::wants`]), and the members it would give back after `idle_seconds`
    /// ([`Pool::gives_back`]), never `coordinator`. The host polls it and decides; the pool is
    /// left as it is.
    pub fn asks(&self, coordinator: &str, idle_seconds: f64, at: f64) -> Asks {
        Asks {
            wants: self.wants(at),
            gives_back: self.gives_back(coordinator, idle_seconds, at),
        }
    }

    /// The kind of device the pool most wants at `at` seconds, while jobs wait: of the kinds that
    /// would take a waiting job's parts, the one whose device, joining now, the loop would place
    /// parts on for the greatest gain in score. `None` when no job waits, or when no such device
    /// would take any. The pool is left as it is.
    ///
    /// **The kinds tried.** For each waiting job, one kind for each of its groups (a chain's
    /// parts, or an atomic part outside a chain), one for each replicable part, as one copy, and
    /// one for the whole job on one device. A kind for some parts asks what the loop's
    /// constraints ask of a device for them all: their memory together; the backend a part is
    /// pinned to, if one is; the highest level any of them is kept at, as its member's trust,
    /// left out when it is `outside`; their tolerance classes; and the dtypes of the edges into
    /// and out of them, opaque bytes aside. A pin to a member, a stamp's devices and a rate the
    /// job needs are not a kind's to name: no new device meets the first two, and the third is
    /// for the loop's estimate of its time to settle.
    ///
    /// **The gain.** Each kind is tried as one device of exactly that kind joining the pool at
    /// `at`: its member trusted at the kind's trust (else `outside`), its memory, tolerance
    /// classes and dtypes the kind's and no more, no pin to a backend met on it unless the kind
    /// names that backend, and every cost on it estimated. The loop then runs on the waiting
    /// jobs as on a join, their priorities grown by their wait until `at`, once for each place
    /// the device's id could sort at among the pool's devices, first to last: the loop takes
    /// devices in that order, and of equal loads or scores the first wins, so a device first in
    /// order may be given parts that one last is not. The gain is the least, over those places,
    /// of the chosen candidate's score less the score of leaving things as they are; a kind
    /// whose device the chosen candidate puts nothing on, or for which nothing is chosen, at any
    /// one place, gains nothing.
    ///
    /// **The memory.** A kind that gains nothing is tried again with twice the memory, up to the
    /// memory of every waiting part together, and asked for with the first memory that gains.
    /// Its parts' memory alone is not always enough: past [`EXHAUSTIVE`] candidates the loop
    /// places part by part, and may first give the device other parts that fit on it, leaving
    /// no room for those the kind is for. A device with the memory of every waiting part has
    /// room for whatever the loop gives it, so past that, what stops a kind is not its memory.
    /// The memory asked for places parts, but is not always the least that would: a larger
    /// device may be given a part a smaller one has no room for, and then lack room for the
    /// kind's own, so a memory between two tried may do where the larger of them did not.
    ///
    /// **The order, and ties.** The greatest gain wins. Of equal gains, the smaller kind, as
    /// asked for: less memory, then a lower trust, then no backend before one named, then the
    /// backends, the tolerance classes and the dtypes in the order `mag-by` declares them. A
    /// host that adds the device asked for, and polls again, is asked for the next.
    pub fn wants(&self, at: f64) -> Option<DeviceKind> {
        let mut kinds: Vec<DeviceKind> = Vec::new();
        // The memory of every waiting part together: the most the loop could put on a device
        // that joins, since it moves no running job.
        let mut most: u64 = 0;
        for j in self.jobs.iter().filter(|j| j.waiting()) {
            most = j
                .graph
                .parts
                .iter()
                .fold(most, |m, p| m.saturating_add(p.memory_bytes));
            let mut sets = j.groups();
            sets.extend(
                (0..j.graph.parts.len())
                    .filter(|&p| copied(&j.graph, p))
                    .map(|p| vec![p]),
            );
            sets.push((0..j.graph.parts.len()).collect());
            for set in sets {
                let kind = kind_for(j, &set);
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
        }
        // Ordered as grown, so that of equal gains the smaller kind asked for wins.
        let mut grown: Vec<(DeviceKind, f64)> = kinds
            .into_iter()
            .filter_map(|kind| self.grown(kind, most, at))
            .collect();
        grown.sort_by_key(|(kind, _)| kind_order(kind));
        let mut best: Option<(DeviceKind, f64)> = None;
        for (kind, gain) in grown {
            if best.as_ref().is_none_or(|(_, top)| gain > *top) {
                best = Some((kind, gain));
            }
        }
        best.map(|(kind, _)| kind)
    }

    /// Which device the pool gives up when its host takes one back by need: of the devices of
    /// `kind`, the one whose loss costs the pool least, at `at` seconds. The host wants it within
    /// `deadline_seconds`. The pool is left as it is: the leave is the host's to tell it, as
    /// [`Pool::leave`], once the device's member has been told.
    ///
    /// **The devices weighed.** Each device `kind` admits ([`DeviceKind::admits`]), its member
    /// trusted as the guard takes it (`outside` for a member the pool was never told of), whose
    /// member gives a device back within the deadline: its `give_back_seconds` at most
    /// `deadline_seconds`. A device of a member the pool was never told of has no time to give
    /// back the pool knows, and meets no deadline. When none is left, nothing the pool holds
    /// meets the need, and [`Unmet`] lists the devices of the kind whose members are too slow.
    ///
    /// **The loss.** Each device is tried as leaving at `at`: the jobs with a part on it wait,
    /// and the loop runs as on a leave, placing them again where they fit or leaving them
    /// waiting. The loss is the score of the jobs as they are less the score of the jobs as the
    /// loop leaves them, both scored as the loop scores, with every job's priority grown by its
    /// wait until `at`, and every job's rate over its best rate alone on the pool as it is, with
    /// the device: one scale for every device weighed, so that losing the fastest device is not
    /// made cheap by the slower best rate the pool would have without it.
    ///
    /// **The order, and ties.** The coordinator's own devices come last: of the devices that meet
    /// the need, one of `coordinator`'s is given up only when no other member's is left. The host
    /// takes the coordinator's machine back last, and a device of it given up costs the pool
    /// its placements as any other does, while a need refused would leave the host only SIGTERM
    /// on the coordinator, which stops the door and every placement until a coordinator starts
    /// again. Then the least loss; of equal losses the device that offers the least memory, so
    /// that the pool keeps its larger devices for the jobs to come; then the devices in the order
    /// of their ids.
    pub fn give_up(
        &self,
        coordinator: &str,
        kind: &DeviceKind,
        deadline_seconds: f64,
        at: f64,
    ) -> Result<GiveUp, Unmet> {
        let in_time = |o: &&Offer| {
            self.member(&o.device)
                .is_some_and(|m| m.give_back_seconds <= deadline_seconds)
        };
        let (meet, slow): (Vec<&Offer>, Vec<&Offer>) = self
            .offers
            .iter()
            .filter(|o| kind.admits(o, self.trust(&o.device)))
            .partition(in_time);
        if meet.is_empty() {
            return Err(Unmet {
                slow: slow.into_iter().map(|o| o.device.clone()).collect(),
            });
        }
        let mut now = self.without_ledger();
        now.advance(at);
        let (before, _) = now.score(&now.jobs);
        let mut ranked: Vec<(&Offer, f64)> = meet
            .into_iter()
            .map(|o| {
                let mut after = now.without_ledger();
                after.remove_device(&o.device, at);
                let mut jobs = now.jobs.clone();
                for j in &mut jobs {
                    // A job with state it held is gone after it: it scores as waiting.
                    match (after.jobs.iter()).find(|a| a.graph.job.name == j.graph.job.name) {
                        Some(moved) => j.arrangement = moved.arrangement.clone(),
                        None => {
                            j.arrangement.places.fill(Place::Waiting);
                            j.arrangement.counts.clear();
                        }
                    }
                }
                (o, before - now.score(&jobs).0)
            })
            .collect();
        let last = |o: &Offer| o.device.member == coordinator;
        // A device that a part holding state is placed on is given up last but the coordinator's:
        // the job would end with it. One that holds only a copy of a part with no state is given
        // up as any is: the copy is placed again.
        let holds_state = |o: &Offer| (now.jobs.iter()).any(|j| state_on(j, &o.device));
        ranked.sort_by(|(a, la), (b, lb)| {
            last(a)
                .cmp(&last(b))
                .then(holds_state(a).cmp(&holds_state(b)))
                .then(la.total_cmp(lb))
                .then(a.memory_bytes.cmp(&b.memory_bytes))
                .then(a.device.cmp(&b.device))
        });
        let ranked: Vec<(DeviceId, f64)> = ranked
            .into_iter()
            .map(|(o, loss)| (o.device.clone(), loss))
            .collect();
        Ok(GiveUp {
            device: ranked[0].0.clone(),
            loss: ranked[0].1,
            ranked,
        })
    }

    /// The members the pool would give back at `at` seconds: each member with a device in the
    /// pool, other than `coordinator`, that holds no part now and has held none for at least
    /// `idle_seconds`, counted from when it last held one, or from when its devices joined if it
    /// has held none since. Longest idle first, then by name. The time is the pool's if `at` is
    /// earlier. The pool is left as it is.
    pub fn gives_back(&self, coordinator: &str, idle_seconds: f64, at: f64) -> Vec<String> {
        let now = self.now.max(at);
        let holding = self.holders();
        let mut idle: Vec<(&String, f64)> = self
            .held
            .iter()
            .filter(|(m, _)| m.as_str() != coordinator && !holding.contains(*m))
            .filter(|&(_, &since)| now - since >= idle_seconds)
            .map(|(m, &since)| (m, since))
            .collect();
        idle.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(b.0)));
        idle.into_iter().map(|(m, _)| m.clone()).collect()
    }

    /// The one way into the pool: it takes a change at `at` seconds, runs the loop, and adds the
    /// change with the loop's record to its ledger. A change it refuses leaves it as it was and is
    /// not logged: among them the end of a job it does not hold (`ChangeError::NoJob`).
    ///
    /// A time earlier than the pool's is taken as it is told, and logged as given: the pool's time
    /// does not go back, and no job's wait grows or shrinks for it. Hosts deliver changes in the
    /// order they happened, and a change reported a little late is still a change; refusing it
    /// would lose a job's end or a device's leaving. A replay takes the same path.
    pub fn apply(&mut self, change: Change, at: f64) -> Result<&Record, ChangeError> {
        if let Change::End { job } | Change::Done { job } | Change::Failed { job, .. } = &change
            && !self.jobs.iter().any(|j| &j.graph.job.name == job)
        {
            return Err(ChangeError::NoJob { job: job.clone() });
        }
        self.take(change, at)
    }

    /// [`Pool::apply`], but an end of a job the pool does not hold is taken, as [`Pool::replay`]
    /// takes one an earlier version logged.
    fn take(&mut self, change: Change, at: f64) -> Result<&Record, ChangeError> {
        if !at.is_finite() {
            return Err(ChangeError::Time);
        }
        let (holding, present) = (self.holders(), self.present());
        // Where each job's parts were: a job placed otherwise by this change, or new, is
        // arranged by its entry. A step or a result moves a job only where it ends a trial.
        let before: Vec<(String, Arrangement)> = self
            .jobs
            .iter()
            .map(|j| (j.graph.job.name.clone(), j.arrangement.clone()))
            .collect();
        // A change told past a trial's deadline ends it before the loop runs on the change; a
        // step or a result of the job, past its seconds too, once it is counted; a submission or
        // an ask once nothing refuses it ([`Pool::arrive`], [`Pool::ask`]), as one refused changes
        // nothing.
        let stepped = match &change {
            Change::Step { job, .. } | Change::Result { job, .. } => Some(job.clone()),
            _ => None,
        };
        let mut trials = match &change {
            Change::Submit { .. } | Change::Ask { .. } => Vec::new(),
            _ if stepped.is_some() => Vec::new(),
            _ => self.end_trials(at, None),
        };
        let mut record = match &change {
            Change::Submit {
                graph,
                stamp,
                items,
                service,
            } => {
                let count = items.first().map(|i| i.items.len() as u64);
                let of = (count, *service);
                self.arrive(graph.clone(), stamp.clone(), of, at, &mut trials)?
            }
            Change::Ask {
                job,
                key,
                items,
                interactive,
            } => self.ask(job, key, items, *interactive, at, &mut trials)?,
            Change::End { job } => self.finish(job, at),
            Change::Join { member, offer } => self.add_device(member.clone(), offer.clone(), at),
            Change::Leave { device } => self.remove_device(device, at),
            Change::GiveUp {
                device,
                kind,
                deadline_seconds,
                coordinator,
            } => {
                // Weighed on the pool as it is, before the device leaves: as the host weighed it.
                let weighed = self
                    .give_up(coordinator, kind, *deadline_seconds, at)
                    .map(|g| g.ranked)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(device, loss)| Weighed { device, loss })
                    .collect();
                let mut record = self.remove_device(device, at);
                record.event = Event::GivenUp {
                    device: device.clone(),
                    weighed,
                };
                record
            }
            Change::Report { member } => {
                self.advance(at);
                let lowered = self.add_member(member.clone());
                self.unplace_unsound();
                self.rebase();
                self.run(
                    Event::Reported {
                        member: member.name.clone(),
                    },
                    lowered,
                    None,
                )
            }
            Change::Tick => {
                // As a report, with no member: the members and devices are as they were, and
                // nothing but the time and what waits is new.
                self.advance(at);
                self.unplace_unsound();
                self.rebase();
                self.run(Event::Tick, Vec::new(), None)
            }
            Change::Ended { member, .. } => {
                self.advance(at);
                Record {
                    event: Event::LeaseEnded {
                        member: member.clone(),
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::Done { job } => {
                let mut record = self.finish(job, at);
                record.event = Event::Done { job: job.clone() };
                record
            }
            Change::Failed { job, .. } => {
                let mut record = self.finish(job, at);
                record.event = Event::Failed { job: job.clone() };
                record
            }
            Change::Dropped { member, blobs, .. } => {
                self.advance(at);
                if let Some(held) = self.holds.get_mut(member) {
                    blobs.iter().for_each(|b| {
                        held.remove(b);
                    });
                }
                Record {
                    event: Event::Dropped {
                        member: member.clone(),
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::Fetched { device, blobs } => {
                self.advance(at);
                (self.holds.entry(device.member.clone()))
                    .or_default()
                    .extend(blobs.iter().cloned());
                // The fetches ahead it answers: those of the device whose blobs its member now
                // holds every one of. Another job's, asked of the device too, stays asked until it
                // does, though the two share a blob.
                let held = &self.holds[&device.member];
                for asked in self.ahead.values_mut() {
                    asked.retain(|f| {
                        &f.device != device || !f.blobs.iter().all(|b| held.contains(b))
                    });
                }
                self.ahead.retain(|_, asked| !asked.is_empty());
                // The moves onto the device are weighed again, as at its join, with what it holds
                // now; where it has left, the loop runs as on a report.
                let offered = self.offers.iter().any(|o| &o.device == device);
                self.run(
                    Event::Fetched {
                        device: device.clone(),
                    },
                    Vec::new(),
                    offered.then(|| device.clone()),
                )
            }
            Change::Step {
                job,
                part,
                item,
                device,
                arrangement,
                seconds,
                settled,
                copy,
                ..
            } => {
                self.advance(at);
                let seconds = seconds_taken(*seconds);
                if let Some(i) = self.jobs.iter().position(|j| &j.graph.job.name == job) {
                    // A step said under an arrangement before is not this arrangement's, even
                    // where it leaves the part on the device, as a count of copies raised or gone
                    // back does (J11): it is measured nowhere, nor counted in flight. A runner the
                    // change stopped said it, its output dropped with it, or a copy that stays,
                    // before it was told the change: every step it ends after that it says under
                    // this one.
                    let current = *arrangement == self.jobs[i].arranged;
                    let named = |p: &mag_by::Part| &p.name == part;
                    if current && let Some(p) = self.jobs[i].graph.parts.iter().position(named) {
                        self.jobs[i].step((p, device.clone(), *copy), *item, seconds);
                    }
                    let sharing: Sharing = match current {
                        true => (self.turns.entry(device.clone()).or_default())
                            .step(job, part, *copy)
                            .into_iter()
                            .map(|(o, q)| self.shown_by_name(o, q, device))
                            .collect(),
                        false => Sharing::new(),
                    };
                    let shared = !sharing.is_empty() || others_on(&self.jobs, i, device);
                    let j = &mut self.jobs[i];
                    if let Some(p) = j.graph.parts.iter().position(|p| &p.name == part) {
                        let held = self.holds.entry(device.member.clone()).or_default();
                        held.extend(j.graph.parts[p].weights.iter().map(|w| w.hash.clone()));
                        // Measured on the device that ran it, if the part is placed there: a step
                        // said under an arrangement before, from a device the part has left, is
                        // not this placement's.
                        // The pool's tally of the unit takes the steps the trace counts settled,
                        // of one copy alone: k copies' steps are each k copies' turns.
                        if current && devices_of(&j.arrangement.places[p]).contains(&device) {
                            let unit = j.graph.parts[p].unit.clone();
                            let own = own_on(j, device);
                            let copies = copies_on(j, p, device);
                            let alone = j.own_seconds(p, device, seconds, at);
                            let traced = j.trace.entry((p, device.clone())).or_default();
                            if traced.past(copies) {
                                let key = (device.clone(), job.clone(), part.clone(), own);
                                let by = self.beside.entry(key).or_default();
                                by.entry(sharing).or_default().add(alone);
                            }
                            if traced.add(seconds, *settled, (*copy, copies)) && copies == 1 {
                                let key = (device.clone(), unit.name.clone(), unit.version);
                                if !shared {
                                    self.alone.entry(key.clone()).or_default().add(alone);
                                }
                                self.measured.entry(key).or_default().add(seconds);
                            }
                        }
                    }
                }
                Record {
                    event: Event::Step {
                        job: job.clone(),
                        part: part.clone(),
                        item: *item,
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::Differs {
                member,
                placed,
                said,
            } => {
                self.advance(at);
                // Before those that begin again: a job that lost a state is not one of them.
                for p in placed {
                    if let Some(part) = self.lost_state(member, p, said) {
                        let reason = format!(
                            "its member `{member}` began its runners again, and its state there is \
                             gone"
                        );
                        self.lose(&p.job, &part, member, reason);
                    }
                }
                let began = self.begins(placed, said);
                Record {
                    event: Event::Differs {
                        member: member.clone(),
                        began,
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::Result {
                job, part, item, ..
            } => {
                self.advance(at);
                if let Some(j) = self.jobs.iter_mut().find(|j| &j.graph.job.name == job) {
                    j.result(part, *item);
                }
                Record {
                    event: Event::Result {
                        job: job.clone(),
                        part: part.clone(),
                        item: *item,
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            // A part's state is the coordinator's to keep and the door's to give: the pool records
            // it, and nothing else changes.
            Change::State { job, part, .. } => {
                self.advance(at);
                Record {
                    event: Event::State {
                        job: job.clone(),
                        part: part.clone(),
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            // A weight's version, a version given and a result too old to be taken are the
            // coordinator's to keep (version 5): the pool records each, and nothing else changes.
            Change::Weights {
                job,
                part,
                blob,
                version,
                ..
            } => {
                self.advance(at);
                Record {
                    event: Event::Weights {
                        job: job.clone(),
                        part: part.clone(),
                        blob: *blob,
                        version: *version,
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::WeightsGiven {
                job,
                part,
                blob,
                version,
                member,
            } => {
                self.advance(at);
                Record {
                    event: Event::WeightsGiven {
                        job: job.clone(),
                        part: part.clone(),
                        blob: *blob,
                        version: *version,
                        member: member.clone(),
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
            Change::Stale {
                job, part, item, ..
            } => {
                self.advance(at);
                Record {
                    event: Event::Stale {
                        job: job.clone(),
                        part: part.clone(),
                        item: *item,
                    },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                }
            }
        };
        if let Some(job) = &stepped {
            trials = self.end_trials(at, Some(job));
        }
        record.trials = trials;
        // A member that held a part held it until now: one that holds a part after this change is
        // among those holding before the next, and is not idle meanwhile. A member whose first
        // device joins starts its idle time now, and one with no device left is no longer kept.
        let now_present = self.present();
        for m in holding {
            self.held.insert(m, self.now);
        }
        for m in now_present.difference(&present) {
            self.held.insert(m.clone(), self.now);
        }
        self.held.retain(|m, _| now_present.contains(m));
        let entry = self.ledger.entries.len() as u64;
        for job in &mut self.jobs {
            let was = before
                .iter()
                .find(|(name, _)| *name == job.graph.job.name)
                .map(|(_, arrangement)| arrangement);
            if was != Some(&job.arrangement) {
                job.arranged = entry;
                // Its runners begin again: the steps they ran are what was lost, and their trace
                // begins again. A trial ends with any move but its own, a raise's with one that its
                // copies do not run on through ([`raised_stay`]). A part that holds state
                // and stays where it was runs on, as a learner does through what moves only its
                // job's copies: its trace is kept. So does each copy that stays, of a part whose
                // copies share the items ([`copy_stays`]): its steps are kept, and its trace, the
                // copies' of its part there together, where they are as many as before. It settles
                // a window again under the arrangement now, which is not the member as it runs.
                let now = job.arrangement.clone();
                job.keep_steps(|graph, (p, d, copy)| {
                    was.is_some_and(|w| copy_stays(graph, (w, &now), (*p, d, *copy)))
                });
                let graph = &job.graph;
                job.trace.retain(|(p, d), traced| {
                    let Some(was) = was else { return false };
                    if graph.holds_state(*p) {
                        return state_stays(graph, (was, &now), *p);
                    }
                    traced.begin_again();
                    copy_stays(graph, (was, &now), (*p, d, 0))
                        && was.copies(*p, d) == now.copies(*p, d)
                });
                let ends =
                    |t: &OnTrial| t.entry != entry && !was.is_some_and(|w| raised_stay(w, &now, t));
                if job.trial.as_ref().is_some_and(ends) {
                    job.trial = None;
                }
            } else if let Event::Differs { member, began } = &record.event
                && began.contains(&job.graph.job.name)
            {
                // Its runners begin again where they are: the steps they ran are lost, but its
                // parts are where its trace measured them, and a trial goes on. Every runner
                // makes its kernels again. A copy that shares the items, on another member, runs
                // on: its steps are kept, and it settles a window again as the rest do. A part
                // that holds state is on another member too, or its job was lost: it runs on, and
                // settles no window again.
                job.arranged = entry;
                let now = job.arrangement.clone();
                job.keep_steps(|graph, (p, d, copy)| {
                    &d.member != member && copy_stays(graph, (&now, &now), (*p, d, *copy))
                });
                let graph = &job.graph;
                (job.trace
                    .iter_mut()
                    .filter(|((p, _), _)| !graph.holds_state(*p)))
                .for_each(|(_, traced)| traced.begin_again());
            }
        }
        record.lost = std::mem::take(&mut self.losing);
        self.ledger.entries.push(Entry { at, change, record });
        Ok(&self.ledger.entries.last().expect("just pushed").record)
    }

    /// The part the job of `placed` fails at ([`failed_at`]) where `member` runs nothing of it, by
    /// what it said it runs, `said`, and `placed` names a part that holds state there: that state
    /// is gone. Whatever the job's arrangement is now: the member's own join may have changed it,
    /// as by a copy on a device it brings, but a part that holds state is where it was. None where
    /// `placed` is of another submission: that job ended, and its state with it, and the one of its
    /// name now lost nothing.
    fn lost_state(
        &self,
        member: &str,
        placed: &mag_by::Runs,
        said: &[mag_by::Runs],
    ) -> Option<String> {
        if said.iter().any(|s| s.job == placed.job) {
            return None;
        }
        let j = (self.jobs.iter())
            .find(|j| j.graph.job.name == placed.job && j.submission == placed.submission)?;
        let name = |i: usize| &j.graph.parts[i].name;
        let i = failed_at(j, |i| {
            placed.parts.contains(name(i))
                && (devices_of(&j.arrangement.places[i]).iter()).any(|d| d.member == member)
        })?;
        Some(name(i).clone())
    }

    /// The jobs whose runners a [`Change::Differs`] begins again, in the order `placed` names
    /// them: each the ledger places a part of on the member, that the member said it runs nothing
    /// of, and that the pool still holds under the arrangement `placed` gives. One the member runs
    /// under another arrangement, or another submission, missed a word and is told again; one
    /// placed otherwise since, by the member's own join, begins its runners again anyway. One that
    /// lost a state there has ended before.
    fn begins(&self, placed: &[mag_by::Runs], said: &[mag_by::Runs]) -> Vec<String> {
        let mut began: Vec<String> = Vec::new();
        for p in placed {
            let runs = said.iter().any(|s| s.job == p.job);
            let still = self
                .jobs
                .iter()
                .any(|j| j.graph.job.name == p.job && j.arranged == p.arrangement);
            if !runs && still && !began.contains(&p.job) {
                began.push(p.job.clone());
            }
        }
        began
    }

    /// A job arrives at `at` seconds, with the host's stamp: it is placed only on the devices the
    /// stamp names, if it names any, and its priority is held to the stamp's ceiling, if it has
    /// one. A graph that fails [`Graph::check`], a stamp with a ceiling of 0 or an empty list of
    /// devices, or a second job of a name the pool holds, is refused and the pool is unchanged.
    pub fn submit(&mut self, graph: Graph, stamp: Stamp, at: f64) -> Result<&Record, ChangeError> {
        self.apply(
            Change::Submit {
                service: false,
                graph,
                stamp,
                items: vec![],
            },
            at,
        )
    }

    /// A job ends at `at` seconds; the jobs waiting are placed again where they now fit. A job
    /// the pool does not hold is refused, and nothing is logged.
    pub fn end(&mut self, job: &str, at: f64) -> Result<&Record, ChangeError> {
        self.apply(Change::End { job: job.into() }, at)
    }

    /// A device joins at `at` seconds, with its member's report. Of two reports for one member
    /// the stricter stands: the lower trust, the shorter time to give a device back. A report that
    /// lowers the member's trust below what a job placed on it reads takes that job off its
    /// devices, to be placed again in the same run.
    pub fn join(
        &mut self,
        member: Option<Member>,
        offer: Offer,
        at: f64,
    ) -> Result<&Record, ChangeError> {
        self.apply(Change::Join { member, offer }, at)
    }

    /// A device leaves at `at` seconds: every job with a part on it waits, and is placed again
    /// where it fits.
    pub fn leave(&mut self, device: &DeviceId, at: f64) -> Result<&Record, ChangeError> {
        self.apply(
            Change::Leave {
                device: device.clone(),
            },
            at,
        )
    }

    /// A job arrives with `items` items, or as a service. Refused, it changes nothing: the trials
    /// a change at `at` ends are ended, into `trials`, once nothing refuses it.
    fn arrive(
        &mut self,
        graph: Graph,
        stamp: Stamp,
        (items, service): (Option<u64>, bool),
        at: f64,
        trials: &mut Vec<Trial>,
    ) -> Result<Record, ChangeError> {
        let keeps = graph.keeps().map_err(ChangeError::Graph)?;
        if stamp.priority_ceiling == Some(0) {
            return Err(ChangeError::ZeroCeiling);
        }
        if stamp.devices.as_ref().is_some_and(Vec::is_empty) {
            return Err(ChangeError::NoDevices);
        }
        let name = graph.job.name.clone();
        if self.jobs.iter().any(|j| j.graph.job.name == name) {
            return Err(ChangeError::Duplicate { job: name });
        }
        if has_state(&graph) && (service || items.is_none()) {
            return Err(ChangeError::StatefulWithoutEnd { job: name });
        }
        let parts = graph.parts.len();
        let state = (0..parts).map(|p| graph.holds_state(p)).collect();
        let mut live = Live {
            graph,
            stamp,
            keeps,
            state,
            arrangement: Arrangement {
                job: name.clone(),
                places: vec![Place::Waiting; parts],
                counts: Vec::new(),
            },
            waited: 0.0,
            arranged: 0,
            submission: self.ledger.entries.len() as u64,
            best_alone: 0.0,
            items: if service {
                Some(items.unwrap_or(0))
            } else {
                items
            },
            service,
            asks: Arc::default(),
            results: Arc::default(),
            done: 0,
            steps: BTreeMap::new(),
            trace: BTreeMap::new(),
            learnt: BTreeMap::new(),
            ruled_out: BTreeSet::new(),
            trial: None,
            floor_end: None,
            cuts: BTreeMap::new(),
        };
        self.versions_trusted(&live)?;
        trials.extend(self.end_trials(at, None));
        live.cuts = self.division(&live);
        live.best_alone = self.best_alone(&live);
        self.advance(at);
        self.jobs.push(live);
        Ok(self.run(Event::Arrival { job: name }, Vec::new(), None))
    }

    /// Refuses a loop whose versions of a weight leave the part they are versions of no device
    /// of the pool. Kept at their level ([`mag_by::Graph::keeps`]), the part loses the devices not
    /// trusted that far, as [`Pool::eligibility`] says; refused only when it had a device at the
    /// level of what it reads itself, its weights and the edges into it, and has none left. One
    /// with no device either way waits for one, as any part does.
    fn versions_trusted(&self, j: &Live) -> Result<(), ChangeError> {
        let g = &j.graph;
        let index = |name: &str| g.parts.iter().position(|p| p.name == name);
        for of in g.edges.iter().filter_map(|e| e.version_of.as_ref()) {
            let Some(q) = index(&of.part) else { continue };
            let keep = j.keeps.parts[q];
            let own = (g.parts[q].weights.iter().map(|w| w.keep))
                .chain(
                    (g.edges.iter().zip(&j.keeps.edges))
                        .filter(|(e, _)| e.to.as_deref() == Some(of.part.as_str()))
                        .map(|(_, &k)| k),
                )
                .fold(Trust::Outside, Ord::max);
            let some = |level: Trust| {
                (self.offers.iter()).any(|o| self.eligibility_at(j, q, &o.device, level).is_none())
            };
            // Kept no higher than what it reads, it has every device it had.
            if some(own) && !some(keep) {
                return Err(ChangeError::VersionsUntrusted {
                    job: g.job.name.clone(),
                    part: of.part.clone(),
                    keep,
                });
            }
        }
        Ok(())
    }

    /// Items asked of the service `job` under `key`: numbered on from its items, kept by key.
    /// Refused, they change nothing, as a job that arrives does ([`Pool::arrive`]).
    fn ask(
        &mut self,
        job: &str,
        key: &str,
        items: &[InputItems],
        interactive: bool,
        at: f64,
        trials: &mut Vec<Trial>,
    ) -> Result<Record, ChangeError> {
        let Some(j) = self.jobs.iter().find(|j| j.graph.job.name == job) else {
            return Err(ChangeError::NoJob { job: job.into() });
        };
        if !j.service {
            return Err(ChangeError::NotService { job: job.into() });
        }
        if j.asks.contains_key(key) {
            return Err(ChangeError::KeyHeld {
                job: job.into(),
                key: key.into(),
            });
        }
        let count = asked_count(&j.graph, items).map_err(|reason| ChangeError::Asked { reason })?;
        trials.extend(self.end_trials(at, None));
        self.advance(at);
        let j = self
            .jobs
            .iter_mut()
            .find(|j| j.graph.job.name == job)
            .expect("found above");
        let first = j.items.unwrap_or(0);
        j.items = Some(first + count);
        Arc::make_mut(&mut j.asks).insert(
            key.into(),
            Ask {
                first,
                items: items.to_vec(),
                interactive,
                entry: self.ledger.entries.len(),
            },
        );
        Ok(quiet(Event::Asked {
            job: job.into(),
            key: key.into(),
            first,
            count,
        }))
    }

    /// The ask of `key` that the service `job` holds: the first item's number, the items,
    /// whether they are interactive, and the place of its `Ask` entry among the ledger's. What
    /// the door answers an ask asked again with, once that entry is synced.
    pub fn asked(&self, job: &str, key: &str) -> Option<(u64, &[InputItems], bool, usize)> {
        let j = self.jobs.iter().find(|j| j.graph.job.name == job)?;
        let a = j.asks.get(key)?;
        Some((a.first, &a.items, a.interactive, a.entry))
    }

    /// Why candidate `b` is removed for a job's state, if it is ([`Removal::Stateful`]): it moves
    /// a placed part of a running job that holds state, whose state is on its device and is not
    /// moved, or stops such a job, which takes that part off; or it places a part of one of
    /// `touched` that holds state from waiting where another job's part runs. A job's parts that
    /// hold no state, such as a learner's rollout copies, are spread, raised and placed as any
    /// job's are; and a job with state is never on a share's trial ([`Pool::sharing_trials`]).
    fn stateful_removal(&self, b: &Built, touched: &[usize]) -> Option<Removal> {
        let moved = (b.migrated.iter()).find(|(i, _)| {
            let (was, will) = (&self.jobs[*i], &b.jobs[*i]);
            (0..was.state.len()).any(|p| {
                state_placed(was, p) && will.arrangement.places[p] != was.arrangement.places[p]
            })
        });
        if let Some((i, _)) = moved {
            return Some(Removal::Stateful {
                job: self.jobs[*i].graph.job.name.clone(),
            });
        }
        touched.iter().find_map(|&i| {
            let (was, j) = (&self.jobs[i], &b.jobs[i]);
            let beside = (j.arrangement.places.iter().enumerate()).any(|(p, place)| {
                j.state[p]
                    && was.arrangement.places[p] == Place::Waiting
                    && (runs_on(j, p, place).into_iter()).any(|d| others_on(&b.jobs, i, d))
            });
            beside.then(|| Removal::Stateful {
                job: j.graph.job.name.clone(),
            })
        })
    }

    /// The rate the pool predicts for `job` as it is placed now, in items a second, with its band:
    /// the rate model's, on the costs stated, estimated or measured ([`Pool::describe`] has the
    /// arrangement it is of). 0 for a job that waits; none for a job the pool does not hold.
    pub fn rate(&self, job: &str) -> Option<(f64, f64)> {
        self.rates(&self.jobs).get(job).copied()
    }

    /// Whether the pool holds `job` as a service.
    pub fn is_service(&self, job: &str) -> bool {
        self.jobs
            .iter()
            .any(|j| j.graph.job.name == job && j.service)
    }

    fn finish(&mut self, job: &str, at: f64) -> Record {
        self.advance(at);
        self.forget(job);
        self.run(Event::End { job: job.into() }, Vec::new(), None)
    }

    /// Job `job` with state, which lost the place of `part` on `member` for `reason`, ends as
    /// failed, in the change that took the place ([`mag_by::Lost`]).
    fn lose(&mut self, job: &str, part: &str, member: &str, reason: String) {
        self.losing.push(mag_by::Lost {
            job: job.into(),
            failure: mag_by::Failure {
                part: part.into(),
                item: None,
                member: member.into(),
                reason,
            },
        });
        self.forget(job);
    }

    /// Takes job `job` out of the pool, with everything kept of it.
    fn forget(&mut self, job: &str) {
        self.jobs.retain(|j| j.graph.job.name != job);
        self.ahead.remove(job);
        // Its steps share no device from now on; one submitted again under its name begins anew.
        for turns in self.turns.values_mut() {
            turns.last.retain(|(other, ..), _| other != job);
        }
        // Nor do its figures, or the figures of others measured beside it, stand any more.
        self.beside.retain(|(_, other, _, _), _| other != job);
        for by in self.beside.values_mut() {
            by.retain(|sharing, _| !sharing.iter().any(|(other, _)| other == job));
        }
        self.beside.retain(|_, by| !by.is_empty());
        self.tried.retain(|(_, other, _, _), _| other != job);
        for by in self.tried.values_mut() {
            by.retain(|sharing| !sharing.iter().any(|(other, _)| other == job));
        }
        self.tried.retain(|_, by| !by.is_empty());
        // A job submitted again under its name has reasons of its own, from its submission.
        self.kept.remove(job);
    }

    fn add_device(&mut self, member: Option<Member>, offer: Offer, at: f64) -> Record {
        self.advance(at);
        let lowered = member.map(|m| self.add_member(m)).unwrap_or_default();
        let device = offer.device.clone();
        // Another card, or its units' costs measured again: the steps told there are of the device
        // it was, and so is what was judged by them. By those a copy could be kept off it for good,
        // or never be joined there by a second one.
        let was = self.offered.insert(device.clone(), offer.clone());
        if was.is_some_and(|was| was != offer) {
            self.measured.retain(|(on, ..), _| on != &device);
            self.alone.retain(|(on, ..), _| on != &device);
            self.beside.retain(|(on, ..), _| on != &device);
            self.tried.retain(|(on, ..), _| on != &device);
        }
        self.offers.retain(|o| o.device != device);
        self.offers.push(offer);
        self.offers.sort_by(|a, b| a.device.cmp(&b.device));
        self.unplace_unsound();
        self.rebase();
        self.run(
            Event::Join {
                device: device.clone(),
            },
            lowered,
            Some(device),
        )
    }

    fn remove_device(&mut self, device: &DeviceId, at: f64) -> Record {
        self.advance(at);
        self.offers.retain(|o| &o.device != device);
        self.forget_ahead(device);
        // A job with a part that holds state on it ends: its state there is gone with it. A job
        // with state that held only parts with no state there loses those places alone, as every
        // place that may no longer be where it is ([`Pool::unplace_unsound`]), each placed again
        // by the run that follows around the parts that hold state, where they are; any other job
        // on it waits whole, to be placed again, as before parts held state.
        let mut lost: Vec<(String, String)> = Vec::new();
        for j in &mut self.jobs {
            let on = |p: &Place| devices_of(p).contains(&device);
            if !j.arrangement.places.iter().any(on) {
                continue;
            }
            if let Some(s) = failed_at(j, |p| on(&j.arrangement.places[p])) {
                lost.push((j.graph.job.name.clone(), j.graph.parts[s].name.clone()));
                continue;
            }
            if j.state.iter().any(|&s| s) {
                continue;
            }
            j.arrangement
                .places
                .iter_mut()
                .for_each(|p| *p = Place::Waiting);
            j.arrangement.counts.clear();
        }
        for (job, part) in lost {
            let reason =
                format!("its device `{device}` left the pool, and its state there with it");
            self.lose(&job, &part, &device.member, reason);
        }
        // The device gone, no place on it stands; its costs gone, those estimated for devices that
        // never measured a unit may rise.
        self.unplace_unsound();
        self.rebase();
        self.run(
            Event::Leave {
                device: device.clone(),
            },
            Vec::new(),
            None,
        )
    }

    /// Takes off their devices, to wait and be placed again by the loop that follows, as a
    /// device's leave does, the jobs placed where the pool may no longer hold them: a job with a
    /// part on a device it is no longer eligible for, then the jobs on a device that holds more
    /// than it offers, then a job that runs below the rate it needs, until none is left. A
    /// report that lowers a member's trust or drops a unit, an offer that no longer meets a part
    /// or holds it, or that changes the costs estimated for devices that never measured a unit,
    /// and a device that leaves, can each leave a job where every candidate of every later run
    /// would be removed for it. A job the pool may still hold stays where it is.
    fn unplace_unsound(&mut self) {
        // Each turn takes one job or more off, so the turns end.
        loop {
            let ineligible = (0..self.jobs.len()).find(|&k| {
                let j = &self.jobs[k];
                j.arrangement.places.iter().enumerate().any(|(i, place)| {
                    devices_of(place)
                        .into_iter()
                        .any(|d| self.eligibility(j, i, d).is_some())
                })
            });
            let removal = match ineligible {
                Some(_) => None,
                None => self.removal(&self.jobs),
            };
            let off: Vec<usize> = match (ineligible, &removal) {
                (Some(k), _) => vec![k],
                (None, Some(Removal::Memory { device })) => (0..self.jobs.len())
                    .filter(|&k| {
                        self.jobs[k]
                            .arrangement
                            .places
                            .iter()
                            .any(|p| devices_of(p).contains(&device))
                    })
                    .collect(),
                // A job with state below its need is not taken off: its removal skips it.
                (None, Some(Removal::Need { job })) => (0..self.jobs.len())
                    .filter(|&k| &self.jobs[k].graph.job.name == job && !self.jobs[k].waiting())
                    .collect(),
                _ => break,
            };
            if off.is_empty() {
                break;
            }
            // A job with state ends instead where a place that broke is of a part that holds
            // state, for the first such: its state is on its device, and it cannot be placed
            // again. One whose places that broke are all of parts with no state loses those
            // alone, each placed again by the run that follows around the parts that hold state.
            let mut lost: Vec<(String, String, String, String)> = Vec::new();
            let mut parted: Vec<(usize, Vec<(usize, DeviceId)>)> = Vec::new();
            for &k in &off {
                let j = &self.jobs[k];
                if !j.state.iter().any(|&s| s) {
                    continue;
                }
                let mut broke: Vec<(usize, DeviceId, Removal)> = Vec::new();
                for (i, place) in j.arrangement.places.iter().enumerate() {
                    for d in devices_of(place) {
                        let why = match &removal {
                            Some(r @ Removal::Memory { device }) if device == d => Some(r.clone()),
                            _ => self.eligibility(j, i, d),
                        };
                        broke.extend(why.map(|r| (i, d.clone(), r)));
                    }
                }
                assert!(!broke.is_empty(), "a job taken off has a place that broke");
                let failed = failed_at(j, |p| broke.iter().any(|(i, ..)| *i == p));
                match failed.and_then(|f| broke.iter().find(|(i, ..)| *i == f)) {
                    Some((i, d, why)) => lost.push((
                        j.graph.job.name.clone(),
                        j.graph.parts[*i].name.clone(),
                        d.member.clone(),
                        format!("{why}, and its state there cannot be moved"),
                    )),
                    None => parted.push((k, broke.into_iter().map(|(i, d, _)| (i, d)).collect())),
                }
            }
            for (k, broke) in &parted {
                for (i, d) in broke {
                    take_off(&mut self.jobs[*k], *i, d);
                }
            }
            for k in off {
                if !parted.iter().any(|(p, _)| *p == k) {
                    self.unplace(k);
                }
            }
            for (job, part, member, reason) in lost {
                self.lose(&job, &part, &member, reason);
            }
        }
    }

    /// Takes job `k` off its devices, to wait.
    fn unplace(&mut self, k: usize) {
        let a = &mut self.jobs[k].arrangement;
        a.places.iter_mut().for_each(|p| *p = Place::Waiting);
        a.counts.clear();
    }

    /// Records a member's report; returns its name if it lowers the trust the member was known
    /// at.
    fn add_member(&mut self, m: Member) -> Vec<String> {
        match self.members.iter_mut().find(|x| x.name == m.name) {
            Some(known) => {
                let lowered = m.trust < known.trust;
                known.trust = known.trust.min(m.trust);
                known.give_back_seconds = known.give_back_seconds.min(m.give_back_seconds);
                if m.units.is_some() {
                    known.units = m.units;
                }
                if m.fetch_bytes_per_second.is_some() {
                    known.fetch_bytes_per_second = m.fetch_bytes_per_second;
                }
                if lowered { vec![m.name] } else { Vec::new() }
            }
            None => {
                self.members.push(m);
                Vec::new()
            }
        }
    }

    /// The members with a device in the pool.
    fn present(&self) -> BTreeSet<String> {
        self.offers
            .iter()
            .map(|o| o.device.member.clone())
            .collect()
    }

    /// The members a part of a job is placed on now.
    fn holders(&self) -> BTreeSet<String> {
        self.jobs
            .iter()
            .flat_map(|j| j.arrangement.places.iter().flat_map(devices_of))
            .map(|d| d.member.clone())
            .collect()
    }

    /// `kind`, its memory doubled until the loop would place a part on a device of it joining at
    /// `at`, up to `most`, with the gain: see [`Pool::wants`]. `None` when not even a device of
    /// `most` would take a part.
    fn grown(&self, mut kind: DeviceKind, most: u64, at: f64) -> Option<(DeviceKind, f64)> {
        loop {
            if let Some(gain) = self.gain(&kind, at) {
                return Some((kind, gain));
            }
            let memory = kind.memory_bytes.unwrap_or(0);
            if memory >= most {
                return None;
            }
            // From a byte at least, so that doubling ends: a group's memory is above 0, since the
            // graph's check refuses a part of none but a back part, which is in its forward part's
            // group.
            kind.memory_bytes = Some(memory.saturating_mul(2).max(1).min(most));
        }
    }

    /// The gain in score of a device of `kind` joining at `at`, if the loop would place a part
    /// on it wherever its id falls among the pool's devices: the least gain of those places. See
    /// [`Pool::wants`].
    fn gain(&self, kind: &DeviceKind, at: f64) -> Option<f64> {
        (0..=self.offers.len()).try_fold(f64::INFINITY, |least, place| {
            self.gain_at(kind, place, at).map(|gain| least.min(gain))
        })
    }

    /// [`Pool::gain`] with the device's offer at index `place` among the pool's, where an id that
    /// sorts there would put it. The loop takes devices in that order, and of equal loads or
    /// scores the first wins, so where a device falls decides what it is given.
    fn gain_at(&self, kind: &DeviceKind, place: usize, at: f64) -> Option<f64> {
        let device = DeviceId {
            member: WANTED.into(),
            index: 0,
        };
        let mut trial = Pool {
            members: self.members.clone(),
            offers: self.offers.clone(),
            jobs: self.jobs.clone(),
            ledger: Ledger::default(),
            now: self.now,
            held: BTreeMap::new(),
            unnamed_backend: kind.backend.is_none().then(|| device.clone()),
            holds: self.holds.clone(),
            measured: self.measured.clone(),
            alone: self.alone.clone(),
            offered: self.offered.clone(),
            turns: self.turns.clone(),
            beside: self.beside.clone(),
            tried: self.tried.clone(),
            ahead: self.ahead.clone(),
            placed: self.placed.clone(),
            freed: self.freed.clone(),
            unlisted: self.unlisted,
            kept: self.kept.clone(),
            losing: Vec::new(),
        };
        trial.advance(at);
        trial.members.push(Member {
            name: WANTED.into(),
            trust: kind.trust.unwrap_or(Trust::Outside),
            give_back_seconds: 0.0,
            units: None,
            fetch_bytes_per_second: None,
        });
        trial.offers.insert(
            place,
            Offer {
                device: device.clone(),
                backend: kind.backend.unwrap_or(Backend::Flex),
                memory_bytes: kind.memory_bytes.unwrap_or(0),
                tolerances: kind.tolerances.clone(),
                dtypes: kind.dtypes.clone(),
                costs: Vec::new(),
            },
        );
        trial.rebase();
        let (current, _) = trial.score(&trial.jobs);
        // A trial of what the waiting jobs gain: no running job moves in it.
        let record = trial.run(Event::Join { device }, Vec::new(), None);
        let chosen = &record.candidates[record.chosen?];
        let on_it = chosen
            .arrangements
            .iter()
            .flat_map(|a| a.places.iter().flat_map(devices_of))
            .any(|d| d.member == WANTED);
        on_it.then(|| chosen.score.expect("a chosen candidate is scored") - current)
    }

    /// Each job's best rate alone, again, after the pool's devices change: a job that no device
    /// could take when it arrived has none until one joins.
    fn rebase(&mut self) {
        let best: Vec<f64> = self.jobs.iter().map(|j| self.best_alone(j)).collect();
        for (j, b) in self.jobs.iter_mut().zip(best) {
            j.best_alone = b;
        }
    }

    fn advance(&mut self, at: f64) {
        let dt = (at - self.now).max(0.0);
        for j in &mut self.jobs {
            if j.waiting() {
                j.waited += dt;
            }
        }
        self.now = self.now.max(at);
    }

    /// One run of the loop over the waiting jobs, which every event here touches; on the join of
    /// `joined`, the running jobs that may move onto it (J6); and on any run, the running jobs
    /// that may spread onto a device freed since they were last weighed for it.
    fn run(&mut self, event: Event, lowered: Vec<String>, joined: Option<DeviceId>) -> Record {
        let late = self.take_off_late();
        self.prune_ahead();
        let touched: Vec<usize> = (0..self.jobs.len())
            .filter(|&i| self.jobs[i].waiting())
            .collect();
        // A waiting job's chains are divided afresh, for the pool as it now is.
        for &i in &touched {
            self.jobs[i].cuts = self.division(&self.jobs[i]);
        }
        // Counted, not built: a job has the product over its groups of the devices each may go on
        // ([`Pool::group_devices`]) placements, each with its copies' ways to leave out the devices
        // they contend for, and each job may wait. Where those ways pass the bound and one way a
        // job does not, the copies leave nothing out, as before them.
        let lists: Vec<Vec<Vec<usize>>> = (self.jobs.iter())
            .map(|j| {
                if j.waiting() {
                    self.group_devices(j)
                } else {
                    Vec::new()
                }
            })
            .collect();
        let count_with = |ways: &dyn Fn(usize) -> usize| {
            touched
                .iter()
                .map(|&i| placements(&lists[i]) * ways(i) as f64 + 1.0)
                .product::<f64>()
        };
        let leaving = count_with(&|i| self.leave_outs_at_most(i, &touched));
        let one_way = count_with(&|_| 1);
        let leave = leaving <= EXHAUSTIVE as f64;
        let count = if leave { leaving } else { one_way };
        let greedy = count > EXHAUSTIVE as f64;
        // The devices freed since the loop last ran, and those freed before it and not yet
        // weighed.
        let held_now = self.holdings();
        let mut freed = self.freed.clone();
        for (d, parts) in &self.placed {
            if parts
                .iter()
                .any(|x| !held_now.get(d).is_some_and(|now| now.contains(x)))
            {
                freed.insert(d.clone());
            }
        }
        // One where a copy would have been late as the loop last ran, and would not be now.
        freed.extend(self.counted_again());
        // One idle, of no use to a loop while it had more copies than it has.
        freed.extend(self.idle_for_a_loss(&held_now));
        // A device no longer offered is dropped: a copy there would be refused as ineligible
        // anyway, so this only keeps the set to devices in the pool.
        freed.retain(|d| self.offers.iter().any(|o| &o.device == d));
        let freed: Vec<DeviceId> = freed.into_iter().collect();
        // Each running job's ways onto the device that joined, and its spreads onto the devices
        // freed, each besides staying where it is, only while every candidate can still be listed.
        let spreads: Option<Vec<Vec<Vec<Place>>>> = (!greedy).then(|| {
            (0..self.jobs.len())
                .map(|i| self.spreads(i, &freed))
                .collect()
        });
        // The waiting jobs that have no placement touching no running job, and the sets of devices
        // where their parts do not fit beside what is held now: a running job with no end may give
        // up its copies there (loop 11), a set at a time (loop 12).
        let (starved, wanted): (Vec<usize>, Vec<BTreeSet<DeviceId>>) = if greedy {
            (Vec::new(), Vec::new())
        } else {
            let mut starved = Vec::new();
            let mut wanted: Vec<BTreeSet<DeviceId>> = Vec::new();
            for &i in &touched {
                if let Some(sets) = self.starved(i, &lists) {
                    starved.push(i);
                    for set in sets {
                        if !wanted.contains(&set) {
                            wanted.push(set);
                        }
                    }
                }
            }
            (starved, wanted)
        };
        let mut shifts: Vec<(usize, Vec<Vec<Place>>)> = if greedy {
            Vec::new()
        } else {
            (0..self.jobs.len())
                .map(|i| {
                    let mut ways = joined.as_ref().map_or(Vec::new(), |d| self.shifts(i, d));
                    let mut squeezes = self.squeezes(i, &wanted);
                    if self.stoppable(i, &starved, &wanted) {
                        squeezes.push(vec![Place::Waiting; self.jobs[i].arrangement.places.len()]);
                    }
                    for way in spreads.iter().flat_map(|s| s[i].iter()).chain(&squeezes) {
                        if !ways.contains(way) {
                            ways.push(way.clone());
                        }
                    }
                    (i, ways)
                })
                .filter(|(_, ways)| !ways.is_empty())
                .collect()
        };
        let with_shifts = shifts
            .iter()
            .map(|(_, ways)| ways.len() as f64 + 1.0)
            .product::<f64>();
        if count * with_shifts > EXHAUSTIVE as f64 {
            shifts.clear();
        }
        // The freed devices were weighed where the run could list their spreads.
        let weighed = !greedy && count * with_shifts <= EXHAUSTIVE as f64;
        let built: Vec<Built> = if greedy {
            vec![self.greedy(&touched)]
        } else {
            self.every_candidate(&touched, &lists, &shifts, leave)
        };
        // A squeeze is listed only where a starved job is placed on every device it takes.
        let built: Vec<Built> = (built.into_iter())
            .filter(|b| squeezes_used(b, &starved))
            .collect();
        // The candidates with a stop are weighed after the rest (loop 13).
        let (with_stop, built): (Vec<Built>, Vec<Built>) =
            (built.into_iter()).partition(|b| b.migrated.iter().any(|(_, m)| *m == Move::Stop));
        // What was kept off before listing: each job touched, and each running job a join weighs
        // moving onto the device that joined; written for a job only where it differs.
        let mut kept_now: BTreeMap<String, Vec<Removal>> = BTreeMap::new();
        for &i in &touched {
            kept_now.insert(self.jobs[i].graph.job.name.clone(), self.kept_off(i));
        }
        // A running job a join weighs: its groups' reasons on every device, as a waiting job's,
        // then its copies' on the device that joined.
        if let Some(d) = &joined {
            for i in 0..self.jobs.len() {
                if self.movable(i) {
                    let mut why = self.kept_off(i);
                    why.extend(self.copies_kept_off(i, d).into_iter().map(|(_, r)| r));
                    kept_now.insert(self.jobs[i].graph.job.name.clone(), why);
                }
            }
        }
        let mut kept_off: BTreeMap<String, Vec<Removal>> = BTreeMap::new();
        for (job, reasons) in kept_now {
            let last = self.kept.get(&job).map_or(&[][..], |v| v.as_slice());
            if reasons != last {
                kept_off.insert(job.clone(), reasons.clone());
                self.kept.insert(job, reasons);
            }
        }
        let rates_now = self.rates(&self.jobs);
        // Each job that may move, at the rate measured where it runs: what a trial is budgeted
        // from.
        let measured_now: BTreeMap<usize, (f64, f64)> = shifts
            .iter()
            .map(|&(i, _)| (i, self.rate_before(i)))
            .collect();
        // A candidate as the record lists it, the jobs it moves and their rates as predicted; or
        // none, where it would stop a job and that is no stop.
        let weigh = |b: Built| -> Option<Listed> {
            let stateful_removed = self.stateful_removal(&b, &touched);
            let mut arrangements: Vec<Arrangement> = touched
                .iter()
                .map(|&i| b.jobs[i].arrangement.clone())
                .collect();
            let mut moves = b.moves;
            let mut moved: Vec<Moved> = Vec::new();
            // The same, every fetch priced at no seconds (D).
            let mut unfetched: Vec<Moved> = Vec::new();
            let mut rates: Vec<(f64, f64)> = Vec::new();
            for (i, m) in &b.migrated {
                let i = *i;
                arrangements.push(b.jobs[i].arrangement.clone());
                moves.push(m.clone());
                let (mut figures, band) = self.moved(i, &b.jobs, &rates_now);
                // A stopped job gains nothing, by rule: its rate is 0, and its gain would be no
                // number at all.
                if *m == Move::Stop {
                    figures.gain_seconds = 0.0;
                    figures.gain_band_seconds = 0.0;
                }
                // Where its bands overlap the move is tried, for a share of its remaining time; a
                // raise always, for a share's steps, so that it is judged on what both its counts
                // measured, never on a figure measured beside one stated.
                let tried = |figures: &mut Moved| {
                    let raise = b.raise_seconds.is_some();
                    if (raise || figures.overlaps()) && self.jobs[i].items_left().is_some() {
                        let measured = measured_now.get(&i).map_or(0.0, |&(rate, _)| rate);
                        figures.trial_seconds = Some(match b.raise_seconds {
                            Some(seconds) => seconds,
                            None if measured > 0.0 => {
                                TRIAL_SHARE * figures.items_left as f64 / measured
                            }
                            None => 0.0,
                        });
                    }
                };
                let mut free = figures.clone();
                free.fetch_seconds = 0.0;
                free.stop_seconds = free.rerun_seconds + free.in_flight_seconds;
                free.stop_band_seconds = free.in_flight_seconds;
                tried(&mut figures);
                tried(&mut free);
                rates.push((figures.rate, band));
                moved.push(figures);
                unfetched.push(free);
            }
            // A job a candidate would stop altogether is no way to move it, but for a stop.
            if (moved.iter().zip(&b.migrated))
                .any(|(m, (_, how))| m.rate <= 0.0 && *how != Move::Stop)
            {
                return None;
            }
            // Where the prediction cannot say that a move pays and a trial is too dear, the job
            // stays.
            let too_dear = moved
                .iter()
                .find(|m| m.trial_seconds.is_some_and(|s| 2.0 * m.stop_seconds > s))
                .map(|m| Removal::Trial { job: m.job.clone() });
            let removed = b
                .no_copy
                .clone()
                .or_else(|| stateful_removed.clone())
                .or_else(|| self.removal(&b.jobs))
                .or(too_dear);
            let (score, band, shares, promised) = match removed {
                Some(_) => (None, None, Vec::new(), Vec::new()),
                None => {
                    let (s, band, promised) = self.score_moved(&b.jobs, &moved);
                    (Some(s), Some(band), self.shares(&b.jobs), promised)
                }
            };
            // Its score with every fetch priced at no seconds, as the run would weigh it once the
            // members held what it fetches.
            let free = match moved.iter().any(|m| m.fetch_seconds > 0.0) {
                false => score,
                true => {
                    let too_dear = (unfetched.iter())
                        .any(|m| m.trial_seconds.is_some_and(|s| 2.0 * m.stop_seconds > s));
                    let removed = b.no_copy.is_some()
                        || stateful_removed.is_some()
                        || self.removal(&b.jobs).is_some()
                        || too_dear;
                    (!removed).then(|| self.score_moved(&b.jobs, &unfetched).0)
                }
            };
            let candidate = Candidate {
                arrangements,
                moves,
                removed,
                left_out: b.left_out,
                score,
                band,
                moved,
                shares,
                rates: promised,
            };
            Some((
                candidate,
                b.migrated.iter().map(|&(i, _)| i).collect(),
                rates,
                free,
            ))
        };
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut migrated: Vec<Vec<usize>> = Vec::new();
        let mut predicted: Vec<Vec<(f64, f64)>> = Vec::new();
        let mut frees: Vec<Option<f64>> = Vec::new();
        let mut best: Option<(usize, f64)> = None;
        let mut take = |weighed: Option<Listed>, candidates: &mut Vec<Candidate>| {
            let Some((candidate, moves, rates, free)) = weighed else {
                return;
            };
            frees.push(free);
            if let Some(s) = candidate.score
                && best.is_none_or(|(_, top)| s > top)
            {
                best = Some((candidates.len(), s));
            }
            migrated.push(moves);
            predicted.push(rates);
            candidates.push(candidate);
        };
        for b in built {
            take(weigh(b), &mut candidates);
        }
        // A stop is listed only for a starved job no candidate without a stop places, listed and
        // not removed: a squeeze, or a placement beside what runs, comes first.
        if !with_stop.is_empty() {
            let unserved: Vec<usize> = (starved.iter().copied())
                .filter(|&k| {
                    let at = touched.iter().position(|&t| t == k);
                    !candidates.iter().any(|c| {
                        c.removed.is_none()
                            && at.is_some_and(|at| {
                                !c.arrangements[at].places.contains(&Place::Waiting)
                            })
                    })
                })
                .collect();
            for b in with_stop {
                if self.stops_used(&b, &unserved) {
                    take(weigh(b), &mut candidates);
                }
            }
        }
        // Leaving things as they are scores what the waiting jobs already have: nothing.
        let (current, _) = self.score(&self.jobs);
        // Where none scores above leaving things as they are, a share within the band of a summed
        // figure of that is tried.
        let mut chosen = (best.filter(|&(_, s)| s > current).map(|(i, _)| i))
            .or_else(|| self.share_to_try(&candidates, &touched, current));
        // On a tick where nothing else is chosen, a count of a part's copies raised is weighed,
        // and tried as a share is (J11).
        if chosen.is_none() && matches!(event, Event::Tick) {
            let first = candidates.len();
            for i in 0..self.jobs.len() {
                for b in self.raises(i, touched.len()) {
                    if let Some((candidate, moves, rates, free)) = weigh(b) {
                        frees.push(free);
                        migrated.push(moves);
                        predicted.push(rates);
                        candidates.push(candidate);
                    }
                }
            }
            chosen = self.raise_to_try(&candidates, first);
        }
        // The candidate it would choose with every fetch priced at no seconds (D): where that is
        // not the one chosen, the fetches of its moves are asked ahead.
        let unfetched = (frees.iter().enumerate())
            .filter_map(|(c, free)| free.map(|s| (c, s)))
            .fold(None, |best: Option<(usize, f64)>, (c, s)| {
                if best.is_none_or(|(_, top)| s > top) {
                    Some((c, s))
                } else {
                    best
                }
            })
            .filter(|&(_, s)| s > current)
            .map(|(c, _)| c);
        // Asked only on a join, of the device that joined, for the moves J6 weighs onto it, of
        // jobs with an end: the moves the run on the member's word that it fetched weighs again.
        // None is asked on that word itself: what it could not fetch it would be asked again at
        // once, and again. Nor for a job the choice moves now.
        let asking = match (&event, &joined) {
            (Event::Join { .. }, Some(d)) => Some(d),
            _ => None,
        };
        let moving: Vec<usize> = chosen.map_or_else(Vec::new, |c| migrated[c].clone());
        let fetch_ahead = match (unfetched, asking) {
            (Some(c), Some(d)) if Some(c) != chosen => {
                let mut asked = self.fetches_ahead(&candidates[c], &migrated[c], touched.len());
                asked.retain(|f| {
                    &f.device == d
                        && !(moving.iter()).any(|&i| self.jobs[i].graph.job.name == f.job)
                        && (self.jobs.iter())
                            .any(|j| j.graph.job.name == f.job && j.items_left().is_some())
                });
                asked
            }
            _ => Vec::new(),
        };
        for f in &fetch_ahead {
            self.ahead.entry(f.job.clone()).or_default().push(f.clone());
        }
        // A job placed from waiting beside running jobs at a figure summed is placed on trial:
        // each running job there is measured alone first, before anything is placed.
        let sharing_trials: Vec<ShareToTry> = match chosen {
            Some(c) => self.sharing_trials(&candidates[c], &touched),
            None => Vec::new(),
        };
        if let Some(c) = chosen {
            let mut placed_now: Vec<usize> = Vec::new();
            for (k, &j) in touched.iter().enumerate() {
                let placed = candidates[c].arrangements[k].clone();
                if !placed.places.iter().any(|p| matches!(p, Place::Waiting)) {
                    if self.jobs[j].waiting() {
                        placed_now.push(j);
                    }
                    self.jobs[j].waited = 0.0;
                }
                self.jobs[j].arrangement = placed;
            }
            // Each job placed on a device a stopped job held is placed by the stop, and has its
            // floor from this entry; any other placed from waiting has none, though a run before
            // this one, which a leave or an unsound report unplaced it in, had not cleared it.
            let freed: Vec<DeviceId> = (migrated[c].iter().enumerate())
                .filter(|&(k, _)| candidates[c].moves[touched.len() + k] == Move::Stop)
                .flat_map(|(_, &j)| self.jobs[j].arrangement.places.iter().flat_map(devices_of))
                .cloned()
                .collect();
            let floor_end = floor_ends(self.now, &candidates[c]);
            for &j in &placed_now {
                let job = &mut self.jobs[j];
                let by_stop = (job.arrangement.places.iter())
                    .flat_map(devices_of)
                    .any(|d| freed.contains(d));
                job.floor_end = by_stop.then_some(floor_end);
            }
            for (k, &j) in migrated[c].iter().enumerate() {
                let placed = candidates[c].arrangements[touched.len() + k].clone();
                // A job stopped waits, its wait counted from 0, as a running job's is; it has a
                // floor again only where a stop places it again.
                let back = self.jobs[j].arrangement.places.clone();
                let counts = self.jobs[j].arrangement.counts.clone();
                // A count raised alone (J11), its places as they were.
                let raise = placed.places == back && placed.counts != counts;
                let lifted = raised(&counts, &placed.counts);
                // A raise is judged by the rate of the copies raised alone, at the count before.
                let rate_before = match (raise, measured_now.get(&j)) {
                    (true, _) => self
                        .copies_rate(j, &lifted, SHARE_STEPS)
                        .map_or((0.0, 0.0), |r| r.0),
                    (false, Some(&rate)) => rate,
                    (false, None) => self.rate_before(j),
                };
                redivide(&mut self.jobs[j], &placed.places);
                self.jobs[j].arrangement = placed;
                if let Some(seconds) = candidates[c].moved[k].trial_seconds {
                    let moved = match raise {
                        true => lifted,
                        false => (self.jobs[j].arrangement.places.iter())
                            .zip(&back)
                            .enumerate()
                            .flat_map(|(p, (will, was))| {
                                let was = devices_of(was);
                                devices_of(will)
                                    .into_iter()
                                    .filter(move |d| !was.contains(d))
                                    .map(move |d| (p, d.clone()))
                            })
                            .collect(),
                    };
                    self.jobs[j].trial = Some(OnTrial {
                        entry: self.ledger.entries.len() as u64,
                        began: self.now,
                        seconds,
                        back,
                        counts,
                        raise,
                        rate_before,
                        rate_predicted: predicted[c][k],
                        moved,
                        slowed: Vec::new(),
                        priority: 0.0,
                    });
                }
            }
        }
        if !sharing_trials.is_empty() {
            let rates: BTreeMap<String, (f64, f64)> = (self.rates(&self.jobs).into_iter())
                .map(|(name, rate)| (name.to_owned(), rate))
                .collect();
            let loads = self.loads_by(&self.jobs, None);
            for to_try in sharing_trials {
                let ShareToTry {
                    job: j,
                    priority,
                    slowed,
                    shared: moved,
                } = to_try;
                let job = &self.jobs[j];
                let predicted = rates[&job.graph.job.name];
                // Its settled window and a share's steps past it, at the slowest the sum
                // predicts of a device shared, a step of each part there in turn, and of an
                // item of any job there: a job waits on its slowest part, wherever it is.
                let there: BTreeSet<&DeviceId> = moved.iter().map(|(_, d)| d).collect();
                let slowest = (there.iter())
                    .filter_map(|d| loads.get(*d).map(|l| l.0))
                    .chain(
                        (self.jobs.iter())
                            .filter(|o| {
                                (o.arrangement.places.iter().enumerate()).any(|(p, place)| {
                                    runs_on(o, p, place).iter().any(|d| there.contains(d))
                                })
                            })
                            .filter_map(|o| rates.get(&o.graph.job.name))
                            .filter(|r| r.0 > 0.0)
                            .map(|r| 1.0 / r.0),
                    )
                    .fold(0.0, f64::max);
                let seconds = (TRIAL_STEPS + SHARE_STEPS + 1) as f64 * slowest;
                let back = vec![Place::Waiting; job.arrangement.places.len()];
                self.jobs[j].trial = Some(OnTrial {
                    entry: self.ledger.entries.len() as u64,
                    began: self.now,
                    seconds,
                    back,
                    counts: Vec::new(),
                    raise: false,
                    rate_before: (0.0, 0.0),
                    rate_predicted: predicted,
                    moved,
                    slowed,
                    priority,
                });
            }
        }
        // A device the chosen moves took a part off is weighed at the next run; one freed before
        // and not weighed in this run stays to be.
        let after = self.holdings();
        // A job on trial moves nowhere, neither onto a device freed nor onto the one that joined: a
        // device that it may take a copy on stays to be weighed once its trial is over, and every
        // one where the run could list no way onto any.
        let mut pending: BTreeSet<DeviceId> = (freed.into_iter().chain(joined))
            .filter(|d| {
                !weighed || (self.jobs.iter()).any(|j| j.trial.is_some() && self.may_spread(j, d))
            })
            .collect();
        for (d, parts) in &held_now {
            if parts
                .iter()
                .any(|x| !after.get(d).is_some_and(|now| now.contains(x)))
            {
                pending.insert(d.clone());
            }
        }
        self.freed = pending;
        self.unlisted = !weighed;
        self.placed = after;
        for k in 0..self.jobs.len() {
            self.jobs[k].ruled_out = self.ruled_out(k);
        }
        // What was promised is the chosen candidate's alone. A copy the run took off as late,
        // before it listed them, every candidate leaves out, first.
        for (i, c) in candidates.iter_mut().enumerate() {
            if Some(i) != chosen {
                c.rates.clear();
            }
            c.left_out.splice(0..0, late.iter().cloned());
        }
        Record {
            event,
            candidates,
            chosen,
            greedy,
            lowered,
            trials: vec![],
            kept_off,
            fetch_ahead,
            lost: Vec::new(),
        }
    }

    /// The raises weighed for running job `i` on a tick (J11), each a candidate that leaves the
    /// `touched` jobs waiting: for a job not on trial, with an end, on each device it holds alone
    /// with copies there of one part, which share the job's items, the count there raised to the
    /// next of 2 and 4 above it, where its figure at its count there is measured, [`SHARE_STEPS`]
    /// steps of each copy past its window, the count raised has not been tried there ([`Tried`]),
    /// and the device's memory holds it. A raise predicts no gain, k copies taking k turns of the
    /// device a round, with [`ESTIMATE_BAND`], so it is always tried ([`Pool::raise_to_try`]), for
    /// a share's seconds: its window and [`SHARE_STEPS`] past it at the slower of a step of the
    /// device and an item of the job, as the sum predicts them. A raise of copies a learner takes
    /// from is weighed only where it could run the loop faster ([`Pool::raise_gains`]).
    fn raises(&self, i: usize, touched: usize) -> Vec<Built> {
        let name = &self.jobs[i].graph.job.name;
        let mut out = Vec::new();
        for (p, d, next, measured) in self.raisable(i) {
            let mut jobs = self.jobs.clone();
            set_count(&mut jobs[i].arrangement, p, &d, next);
            let step = (self.loads(&jobs).get(&d).copied().unwrap_or(0.0)).max(measured);
            let rate = self.rates(&jobs)[name.as_str()].0;
            let item = if rate > 0.0 { 1.0 / rate } else { 0.0 };
            out.push(Built {
                jobs,
                moves: vec![Move::Wait; touched],
                left_out: Vec::new(),
                no_copy: None,
                migrated: vec![(i, Move::Spread)],
                raise_seconds: Some((TRIAL_STEPS + SHARE_STEPS + 1) as f64 * step.max(item)),
            });
        }
        out
    }

    /// The counts [`Pool::raises`] weighs for job `i`: each part, device and count raised to, and
    /// a copy's step at that count as the sum gives it from the figure measured at the count now.
    fn raisable(&self, i: usize) -> Vec<(usize, DeviceId, u32, f64)> {
        let j = &self.jobs[i];
        if j.waiting() || j.trial.is_some() || j.items_left().is_none_or(|left| left == 0) {
            return Vec::new();
        }
        let name = &j.graph.job.name;
        let mut out = Vec::new();
        for (p, place) in j.arrangement.places.iter().enumerate() {
            let Place::Copies(on) = place else { continue };
            if !j.graph.shares(p, place) {
                continue;
            }
            let part = &j.graph.parts[p].name;
            for d in on {
                let own = own_on(j, d);
                if own.len() != 1 || others_on(&self.jobs, i, d) {
                    continue;
                }
                let key = |own| (d.clone(), name.clone(), part.clone(), own);
                // Alone, its copies share the device with each other only.
                let now = copies_on(j, p, d);
                let measured = (self.beside.get(&key(own)))
                    .and_then(|by| by.get(&sharing_on(&self.jobs, i, d)))
                    .filter(|t| t.count >= SHARE_STEPS * u64::from(now));
                let Some(next) = RAISED.into_iter().find(|&n| n > now) else {
                    continue;
                };
                let Some(measured) = measured else {
                    continue;
                };
                // Raised, its copies share the device with each other.
                let raised = format!("{part}×{next}");
                let tried = (self.tried.get(&key(BTreeSet::from([raised.clone()]))))
                    .is_some_and(|by| by.contains(&Sharing::from([(name.clone(), raised)])));
                let more = j.graph.parts[p].memory_bytes * u64::from(next - now);
                let fits = (self.offer(d))
                    .is_some_and(|o| memory_used(&self.jobs, d) + more <= o.memory_bytes);
                if !tried && fits && self.raise_gains(i, p, d, next) {
                    // A copy's step raised, as the sum gives it from the count's figure.
                    let step = measured.mean() * f64::from(next) / f64::from(now);
                    out.push((p, d.clone(), next, step));
                }
            }
        }
        out
    }

    /// Whether `next` copies of part `p` of job `i` on `d` could run its loop faster than the
    /// copies there now do, where a learner takes their results (M-2): at best each takes an item
    /// in the seconds a copy there takes now. They could not where the learner's step is the
    /// period, nor where they add less than the pacing then holds back, as more copies on a slow
    /// device do ([`Taking::made`]): each copy's item is one of the K the hold counts, however
    /// long it takes. True of a part no learner takes from.
    fn raise_gains(&self, i: usize, p: usize, d: &DeviceId, next: u32) -> bool {
        (self.takings_now(i).iter())
            .filter(|t| t.source == p)
            .all(|t| t.with(d, next, None).rate() > t.rate())
    }

    /// Whether a count of a part's copies may be raised on a tick (J11): what a coordinator's
    /// timer runs the loop for while no job waits ([`Pool::waits_with_members`]). A raise is
    /// weighed on a tick alone; with no job waiting, none comes but for it.
    pub fn raise_due(&self) -> bool {
        !self.members.is_empty() && (0..self.jobs.len()).any(|i| !self.raisable(i).is_empty())
    }

    /// Whether a device freed or joined waits to be weighed for a spread, the trials that kept it
    /// waiting over: what a coordinator's timer runs the loop for while no job waits, as for a
    /// raise ([`Pool::raise_due`]). A step or a result ends a trial and runs no loop, and with no
    /// job waiting no run need come after it. Not while a job that may spread there is on trial,
    /// nor where the last run could list no spread, past [`EXHAUSTIVE`]: the next would list none
    /// either, until something changes.
    pub fn freed_due(&self) -> bool {
        !self.unlisted
            && self.freed.iter().any(|d| {
                let may: Vec<&Live> = (self.jobs.iter())
                    .filter(|j| self.may_spread(j, d))
                    .collect();
                !may.is_empty() && may.iter().all(|j| j.trial.is_none())
            })
    }

    /// Of the raises listed from `first` on ([`Pool::raises`]), each set a trial, the one to try:
    /// the best by score, with no bar against leaving things as they are. A share's bar
    /// ([`Pool::share_to_try`]) is not a raise's: the count a raise leaves is priced at the stated
    /// cost where it holds one copy, and the count raised at what it measured where it ran
    /// before, so the two scores are not of one kind; the trial measures both, and its end judges
    /// them.
    fn raise_to_try(&self, candidates: &[Candidate], first: usize) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (c, candidate) in candidates.iter().enumerate().skip(first) {
            let Some(s) = candidate.score.filter(|_| candidate.removed.is_none()) else {
                continue;
            };
            let tried = (candidate.moved.first()).is_some_and(|m| m.trial_seconds.is_some());
            if tried && best.is_none_or(|(_, top)| s > top) {
                best = Some((c, s));
            }
        }
        best.map(|(c, _)| c)
    }

    /// The jobs `candidate` places from waiting, of `touched`, beside parts of running jobs where
    /// any job on a device it shares is rated at a figure summed, each with its priority aged by
    /// its wait, every device it shares with a running job, and every running job it is placed
    /// beside: each with its rate alone where it runs, measured ([`Pool::rate_before`]), and its
    /// places. None of a candidate that also moves, stops or squeezes a running job: the rates
    /// alone of the jobs beside it are not what they would then be, and its shares are made at
    /// the sum. None of a job with state.
    fn sharing_trials(&self, candidate: &Candidate, touched: &[usize]) -> Vec<ShareToTry> {
        if !candidate.moved.is_empty() {
            return Vec::new();
        }
        let running = |name: &str| {
            self.jobs
                .iter()
                .position(|j| j.graph.job.name == name && !j.waiting())
        };
        let mut trials = Vec::new();
        for (k, &j) in touched.iter().enumerate() {
            let name = self.jobs[j].graph.job.name.as_str();
            let places = &candidate.arrangements[k].places;
            // A job with state is never on a share's trial: going back to waiting would take its
            // parts that hold state off their devices. Its parts with no state placed beside a
            // running job are placed at the figure summed, as the candidate scores them.
            if places.contains(&Place::Waiting) || self.jobs[j].state.iter().any(|&s| s) {
                continue;
            }
            let mut slowed: Vec<SlowedBy> = Vec::new();
            let mut shared = Vec::new();
            let mut summed = false;
            for share in candidate.shares.iter().filter(|s| s.job == name) {
                let there = (candidate.shares.iter()).filter(|o| o.device == share.device);
                let beside: Vec<usize> = there
                    .clone()
                    .filter(|o| o.job != name)
                    .filter_map(|o| running(&o.job))
                    .collect();
                if beside.is_empty() {
                    continue;
                }
                // Tried where any job there, it or one beside it, is rated at the sum; measured on
                // every device it shares, at a figure summed or measured.
                summed |= there.clone().any(|o| o.figure == Figure::Summed);
                for (p, place) in places.iter().enumerate() {
                    if devices_of(place).contains(&&share.device) {
                        shared.push((p, share.device.clone()));
                    }
                }
                for i in beside {
                    let other = &self.jobs[i];
                    let other_name = &other.graph.job.name;
                    if !slowed.iter().any(|(s, ..)| s == other_name) {
                        let then = other.arrangement.clone();
                        slowed.push((other_name.clone(), self.rate_before(i), then));
                    }
                }
            }
            if summed && !slowed.is_empty() {
                trials.push(ShareToTry {
                    job: j,
                    priority: self.priority(&self.jobs[j]),
                    slowed,
                    shared,
                });
            }
        }
        trials
    }

    /// Where no candidate scores above leaving things as they are, the one to try instead: the
    /// best of those that place a waiting job beside a running one at a figure summed
    /// ([`Figure::Summed`]), and move no running job, whose score at the top of its band is above
    /// leaving things as they are: each job rated at a figure summed on a device the share would
    /// try ([`Pool::sharing_trials`]) at its rate times 1 + [`ESTIMATE_BAND`], every other at its
    /// rate. A summed figure is not what a shared device
    /// does (two jobs on one CUDA card each ran at 0.7 of their rate alone where the sum gave
    /// 0.5), so such a candidate is an estimate, measured on trial rather than trusted either
    /// way; what else it scores is not, and is not widened.
    fn share_to_try(
        &self,
        candidates: &[Candidate],
        touched: &[usize],
        current: f64,
    ) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (c, candidate) in candidates.iter().enumerate() {
            let Some(s) = candidate.score.filter(|_| candidate.removed.is_none()) else {
                continue;
            };
            if best.is_some_and(|(_, top)| s <= top) {
                continue;
            }
            let trials = self.sharing_trials(candidate, touched);
            let tried: BTreeSet<&DeviceId> = (trials.iter())
                .flat_map(|t| t.shared.iter().map(|(_, d)| d))
                .collect();
            let summed: BTreeSet<&str> = (candidate.shares.iter())
                .filter(|share| share.figure == Figure::Summed && tried.contains(&share.device))
                .map(|share| share.job.as_str())
                .collect();
            let mut jobs = self.jobs.clone();
            for (k, &j) in touched.iter().enumerate() {
                jobs[j].arrangement = candidate.arrangements[k].clone();
            }
            let rates = self.rates(&jobs);
            let widened: f64 = (jobs.iter())
                .filter(|j| summed.contains(j.graph.job.name.as_str()) && j.best_alone > 0.0)
                .map(|j| {
                    let rate = rates[j.graph.job.name.as_str()].0;
                    self.priority(j) * rate / j.best_alone * ESTIMATE_BAND
                })
                .sum();
            if s + widened > current && !trials.is_empty() {
                best = Some((c, s));
            }
        }
        best.map(|(c, _)| c)
    }

    /// The scores of a share's job `i` at `priority` and the jobs `slowed`, at `rate`, and of
    /// those jobs at their rates alone before it: each rate at its job's priority over its best
    /// alone. A job the pool no longer holds counts for nothing in either.
    fn share_scores(
        &self,
        i: usize,
        priority: f64,
        slowed: &[SlowedBy],
        rate: impl Fn(&str) -> f64,
    ) -> (f64, f64) {
        let weight = |o: &Live, priority: f64| match o.best_alone {
            b if b > 0.0 => priority / b,
            _ => 0.0,
        };
        let j = &self.jobs[i];
        let mut shared = weight(j, priority) * rate(&j.graph.job.name);
        let mut alone = 0.0;
        for (other, rate_alone, _) in slowed {
            if let Some(o) = self.jobs.iter().find(|o| &o.graph.job.name == other) {
                shared += weight(o, self.priority(o)) * rate(other);
                alone += weight(o, self.priority(o)) * rate_alone.0;
            }
        }
        (shared, alone)
    }

    /// The parts of running jobs on each device, each a job's name and the part's index.
    fn holdings(&self) -> BTreeMap<DeviceId, BTreeSet<(String, usize)>> {
        let mut held: BTreeMap<DeviceId, BTreeSet<(String, usize)>> = BTreeMap::new();
        for j in &self.jobs {
            for (p, place) in j.arrangement.places.iter().enumerate() {
                for d in devices_of(place) {
                    held.entry(d.clone())
                        .or_default()
                        .insert((j.graph.job.name.clone(), p));
                }
            }
        }
        held
    }

    /// The devices that hold no part, as `held_now` has them, and may take a copy of a learner's
    /// rollouts (M-2) that have lost a device since the loop last ran, which left or gave its copy
    /// up. Where the learner is the slower, its job gains nothing by a device more, so one that
    /// joined then was given no copy, and no change of its own brings it to be weighed again. Any
    /// other job gains by each device its copies may go on.
    fn idle_for_a_loss(
        &self,
        held_now: &BTreeMap<DeviceId, BTreeSet<(String, usize)>>,
    ) -> Vec<DeviceId> {
        let lost = |j: &&Live| {
            let taken =
                |name: &String| (j.graph.edges.iter()).any(|e| e.take.is_some() && &e.from == name);
            (j.graph.parts.iter().enumerate())
                .filter(|(_, part)| taken(&part.name))
                .any(|(p, _)| {
                    let copy = (j.graph.job.name.clone(), p);
                    let holds = |parts: &BTreeSet<(String, usize)>| parts.contains(&copy);
                    (self.placed.iter())
                        .any(|(d, parts)| holds(parts) && !held_now.get(d).is_some_and(holds))
                })
        };
        let lost: Vec<&Live> = self.jobs.iter().filter(lost).collect();
        (self.offers.iter().map(|o| &o.device))
            .filter(|d| !held_now.contains_key(*d) && lost.iter().any(|j| self.may_spread(j, d)))
            .cloned()
            .collect()
    }

    /// The places running job `i` may take when `d` joins (J6), each other than where it is:
    /// for each nonempty set of its groups and replicable parts, the groups on `d` and a copy of
    /// each of the parts there besides those it has, its other parts where they are. None for a
    /// job that waits, has no end the pool knows, has no item left, runs at no rate or is on
    /// trial, nor past [`EXHAUSTIVE`] such sets.
    fn shifts(&self, i: usize, d: &DeviceId) -> Vec<Vec<Place>> {
        if !self.movable(i) {
            return Vec::new();
        }
        let j = &self.jobs[i];
        let (groups, copies, _) = self.onto(i, d);
        let n = groups.len() + copies.len();
        if n >= usize::BITS as usize || (1usize << n) > EXHAUSTIVE {
            return Vec::new();
        }
        let mut ways: Vec<Vec<Place>> = Vec::new();
        for set in 1..(1usize << n) {
            let mut places = j.arrangement.places.clone();
            for (k, group) in groups.iter().enumerate() {
                if set & (1 << k) != 0 {
                    for &p in group {
                        places[p] = Place::On(d.clone());
                    }
                }
            }
            for (k, &p) in copies.iter().enumerate() {
                if set & (1 << (groups.len() + k)) != 0
                    && let Place::Copies(on) = &mut places[p]
                    && !on.contains(d)
                {
                    on.push(d.clone());
                    on.sort();
                }
            }
            if places != j.arrangement.places && !ways.contains(&places) {
                ways.push(places);
            }
        }
        self.without_late(i, ways)
    }

    /// `ways` of running job `i`, each with any copy it adds that the device rule would take off
    /// ([`Taking::late`]) left out, and those then where the job is, or listed before, dropped:
    /// a copy is placed only while it is counted, its device decided with it counted, as it is
    /// for taking off. A copy already placed that a way would leave late stays, to be taken off
    /// by the run it is late in ([`Pool::take_off_late`]).
    fn without_late(&self, i: usize, ways: Vec<Vec<Place>>) -> Vec<Vec<Place>> {
        let j = &self.jobs[i];
        if !j.graph.edges.iter().any(|e| e.stale.is_some()) {
            return ways;
        }
        let mut kept: Vec<Vec<Place>> = Vec::new();
        for places in ways {
            let mut jobs = self.jobs.clone();
            jobs[i].arrangement.places = places;
            for (p, d, _) in self.late_copies(&jobs, i) {
                if !devices_of(&j.arrangement.places[p]).contains(&&d) {
                    take_off(&mut jobs[i], p, &d);
                }
            }
            let places = std::mem::take(&mut jobs[i].arrangement.places);
            if places != j.arrangement.places && !kept.contains(&places) {
                kept.push(places);
            }
        }
        kept
    }

    /// Whether running job `i` may be moved onto a device that joins (J6): it is placed, has items
    /// left and a rate, and is on no trial.
    fn movable(&self, i: usize) -> bool {
        let j = &self.jobs[i];
        !(j.waiting() || j.items_left().is_none_or(|left| left == 0) || j.trial.is_some())
            && self.rates(&self.jobs)[j.graph.job.name.as_str()].0 > 0.0
    }

    /// What of running job `i` may go onto device `d`: its groups that may (for which
    /// [`Pool::group_kept_off`] gives none) and its parts in copies that may take a copy there;
    /// and why the rest may not, in the order of the groups and then the copies.
    fn onto(&self, i: usize, d: &DeviceId) -> (Vec<Vec<usize>>, Vec<usize>, Vec<Removal>) {
        let j = &self.jobs[i];
        let mut why = Vec::new();
        let mut groups = Vec::new();
        for group in j.groups() {
            let kept = self.group_kept_off(j, &group, d);
            if kept.is_empty() {
                groups.push(group);
            } else {
                why.extend(kept);
            }
        }
        let kept = self.copies_kept_off(i, d);
        let copies = (0..j.graph.parts.len())
            .filter(|&p| copied(&j.graph, p) && !kept.iter().any(|(k, _)| *k == p))
            .collect();
        why.extend(kept.into_iter().map(|(_, r)| r));
        (groups, copies, why)
    }

    /// Why running job `i`'s parts in copies may not take a copy on device `d`: each part not
    /// eligible there, with its first reason, or one eligible whose memory the device does not
    /// hold alone ([`Removal::Alone`]); each with the part's index, in the order of the graph's
    /// parts.
    fn copies_kept_off(&self, i: usize, d: &DeviceId) -> Vec<(usize, Removal)> {
        let j = &self.jobs[i];
        let alone = self.offer(d).map_or(0, |o| o.memory_bytes);
        (0..j.graph.parts.len())
            .filter(|&p| copied(&j.graph, p))
            .filter_map(|p| {
                let part = &j.graph.parts[p];
                let why = self.eligibility(j, p, d).or_else(|| {
                    (part.memory_bytes > alone).then(|| Removal::Alone {
                        parts: vec![part.name.clone()],
                        device: d.clone(),
                    })
                });
                why.map(|r| (p, r))
            })
            .collect()
    }

    /// Why `group` of `j` may not go on device `d`: each part the device may not take, with its
    /// first reason; or, where every part may, its memory if the device cannot hold the group
    /// alone. None where it may go there.
    fn group_kept_off(&self, j: &Live, group: &[usize], d: &DeviceId) -> Vec<Removal> {
        let parts: Vec<Removal> = group
            .iter()
            .filter_map(|&p| self.eligibility(j, p, d))
            .collect();
        if !parts.is_empty() {
            return parts;
        }
        let memory: u64 = group.iter().map(|&p| j.graph.parts[p].memory_bytes).sum();
        match self.offer(d) {
            Some(o) if memory <= o.memory_bytes => Vec::new(),
            Some(_) => vec![Removal::Alone {
                parts: group
                    .iter()
                    .map(|&p| j.graph.parts[p].name.clone())
                    .collect(),
                device: d.clone(),
            }],
            None => vec![Removal::NoDevice { device: d.clone() }],
        }
    }

    /// The devices, by their index in the pool's offers, each group of `j` may go on, in the order
    /// of its groups: those no part of it is kept off ([`Pool::group_kept_off`]). A group with a
    /// part that holds state placed already, of a job whose part with no state lost its place and
    /// waits, may go only where it is: its state is on that device, and is not moved.
    fn group_devices(&self, j: &Live) -> Vec<Vec<usize>> {
        (j.groups().iter())
            .map(|group| {
                let pinned = group.iter().find_map(|&p| match &j.arrangement.places[p] {
                    Place::On(d) if j.state[p] => Some(d),
                    _ => None,
                });
                (self.offers.iter().enumerate())
                    .filter(|(_, o)| pinned.is_none_or(|d| d == &o.device))
                    .filter(|(_, o)| self.group_kept_off(j, group, &o.device).is_empty())
                    .map(|(d, _)| d)
                    .collect()
            })
            .collect()
    }

    /// Why waiting job `i`'s parts are kept off devices before listing: for each group and each
    /// device it may not go on, in the pool's order, [`Pool::group_kept_off`].
    fn kept_off(&self, i: usize) -> Vec<Removal> {
        let j = &self.jobs[i];
        let mut why = Vec::new();
        for group in j.groups() {
            for o in &self.offers {
                why.extend(self.group_kept_off(j, &group, &o.device));
            }
        }
        why
    }

    /// Whether waiting job `i` may go somewhere, a device for each of its groups, but has no
    /// placement that touches no running job: every candidate of it alone, the running jobs where
    /// they are, is removed or leaves it waiting. If so, the sets of devices a squeeze may free
    /// for it (loop 12), each once: for each of its placements, the devices where its parts do not
    /// fit beside what is held now. A placement is its groups as one of those candidates puts
    /// them, and each of its parts in copies on one device a copy of it may take, every choice of
    /// one device a part; past [`EXHAUSTIVE`] choices, each such device alone.
    fn starved(&self, i: usize, lists: &[Vec<Vec<usize>>]) -> Option<Vec<BTreeSet<DeviceId>>> {
        if placements(&lists[i]) == 0.0 {
            return None;
        }
        let alone = self.every_candidate(&[i], lists, &[], true);
        if alone.iter().any(|b| {
            !b.jobs[i].waiting()
                && b.no_copy.is_none()
                && self.stateful_removal(b, &[i]).is_none()
                && self.removal(&b.jobs).is_none()
        }) {
            return None;
        }
        let j = &self.jobs[i];
        let copied_part = |p: usize| copied(&j.graph, p);
        // The devices a copy of part `p` may take, as copies are placed, once a device holds
        // nothing else.
        let copy_devices = |p: usize| -> Vec<&DeviceId> {
            (self.offers.iter())
                .filter(|o| {
                    self.eligibility(j, p, &o.device).is_none()
                        && j.graph.parts[p].memory_bytes <= o.memory_bytes
                })
                .map(|o| &o.device)
                .collect()
        };
        let mut sets: Vec<BTreeSet<DeviceId>> = Vec::new();
        let mut push = |need: BTreeMap<&DeviceId, u64>, state: &BTreeSet<&DeviceId>| {
            // Only the devices where what it puts there does not fit beside what is held there; for
            // a part that holds state, which shares no device from waiting, the device it goes on
            // if another job's part is on it too.
            let set: BTreeSet<DeviceId> = (need.into_iter())
                .filter(|(d, bytes)| {
                    let memory = self.offer(d).map_or(0, |o| o.memory_bytes);
                    *bytes > memory.saturating_sub(memory_used(&self.jobs, d))
                        || (state.contains(d) && others_on(&self.jobs, i, d))
                })
                .map(|(d, _)| d.clone())
                .collect();
            if !set.is_empty() && !sets.contains(&set) {
                sets.push(set);
            }
        };
        // Its candidates alone place a copy only where memory is free, so a holder's device is
        // named for its copies here: for each of its parts in copies, wherever a candidate put
        // it, one device a copy of it may take. One copy places such a part; more would add rate,
        // which a squeeze does not take for. Every choice of one device a part, within the bound;
        // past it, each device alone.
        // A part of it placed already, as a loop's learner is while its copies wait, needs nothing
        // freed: it is among what its device holds, and a part with a copy needs no other.
        let copies: Vec<(usize, Vec<&DeviceId>)> = (0..j.graph.parts.len())
            .filter(|&p| copied_part(p) && j.arrangement.places[p] == Place::Waiting)
            .map(|p| (p, copy_devices(p)))
            .collect();
        // A part no copy of which may go anywhere leaves the job waiting whatever is freed.
        if copies.iter().any(|(_, ds)| ds.is_empty()) {
            return Some(sets);
        }
        let count = (copies.iter()).fold(1usize, |n, (_, ds)| n.saturating_mul(ds.len()));
        // A choice that puts more on a device than it holds empty is dropped as it is made.
        let fits =
            |d: &DeviceId, bytes: u64| self.offer(d).is_some_and(|o| bytes <= o.memory_bytes);
        let mut seen: Vec<BTreeMap<&DeviceId, u64>> = Vec::new();
        for b in &alone {
            let places = &b.jobs[i].arrangement.places;
            // A candidate that leaves a group waiting places nothing a squeeze could serve.
            if (0..places.len()).any(|p| !copied_part(p) && places[p] == Place::Waiting) {
                continue;
            }
            // Its groups where the candidate puts them, each placement once.
            let mut placed: BTreeMap<&DeviceId, u64> = BTreeMap::new();
            for (p, place) in places.iter().enumerate().filter(|(p, _)| !copied_part(*p)) {
                if place == &j.arrangement.places[p] {
                    continue;
                }
                for d in devices_of(place) {
                    let bytes = placed.entry(d).or_default();
                    *bytes = bytes.saturating_add(j.graph.parts[p].memory_bytes);
                }
            }
            if seen.contains(&placed) {
                continue;
            }
            seen.push(placed.clone());
            // The devices its parts that hold state go on from waiting.
            let state: BTreeSet<&DeviceId> = (places.iter().enumerate())
                .filter(|&(p, _)| j.state[p] && j.arrangement.places[p] == Place::Waiting)
                .flat_map(|(_, place)| devices_of(place))
                .collect();
            if count <= EXHAUSTIVE {
                let mut choices: Vec<BTreeMap<&DeviceId, u64>> = vec![placed];
                for (p, ds) in &copies {
                    let bytes = j.graph.parts[*p].memory_bytes;
                    choices = (choices.iter())
                        .flat_map(|need| {
                            ds.iter().filter_map(move |d| {
                                let mut need = need.clone();
                                let on = need.entry(*d).or_default();
                                *on = on.saturating_add(bytes);
                                fits(d, *on).then_some(need)
                            })
                        })
                        .collect();
                }
                choices.into_iter().for_each(|need| push(need, &state));
            } else {
                for (p, ds) in &copies {
                    for d in ds {
                        let mut need = placed.clone();
                        let on = need.entry(*d).or_default();
                        *on = on.saturating_add(j.graph.parts[*p].memory_bytes);
                        push(need, &state);
                    }
                }
            }
        }
        Some(sets)
    }

    /// The devices waiting job `i` may use, in the pool's order: those its groups may go on
    /// (`list`, from [`Pool::group_devices`]), and those a copy of one of its parts in copies may
    /// take, as copies are placed, when the device holds nothing else.
    fn may_use(&self, i: usize, list: &[Vec<usize>]) -> Vec<DeviceId> {
        let j = &self.jobs[i];
        (self.offers.iter().enumerate())
            .filter(|(d, o)| list.iter().any(|g| g.contains(d)) || self.copy_may_take(j, o))
            .map(|(_, o)| o.device.clone())
            .collect()
    }

    /// Whether a copy of one of waiting job `j`'s parts in copies may take device `o`, as copies
    /// are placed, once the device holds nothing else.
    fn copy_may_take(&self, j: &Live, o: &Offer) -> bool {
        (0..j.graph.parts.len()).any(|p| {
            copied(&j.graph, p)
                && self.eligibility(j, p, &o.device).is_none()
                && j.graph.parts[p].memory_bytes <= o.memory_bytes
        })
    }

    /// Whether running job `i` may be stopped (loop 13): no end the pool knows, not on a move's
    /// trial, past its floor if a stop placed it, and holding a device where a starved job, whose
    /// aged priority is at least [`STOP_BAR`] times its own, does not fit beside what is held.
    fn stoppable(&self, i: usize, starved: &[usize], wanted: &[BTreeSet<DeviceId>]) -> bool {
        let j = &self.jobs[i];
        if j.waiting() || j.items_left().is_some() || j.moving_trial() {
            return false;
        }
        if j.floor_end.is_some_and(|end| self.now < end) {
            return false;
        }
        let held: Vec<&DeviceId> = j.arrangement.places.iter().flat_map(devices_of).collect();
        starved.iter().any(|&k| {
            self.priority(&self.jobs[k]) >= STOP_BAR * self.priority(j)
                && wanted
                    .iter()
                    .any(|set| held.iter().any(|d| set.contains(*d)))
        })
    }

    /// Whether each job `built` stops has one of `starved`, whose aged priority is at least
    /// [`STOP_BAR`] times its own, placed whole with a part on a device it held.
    fn stops_used(&self, built: &Built, starved: &[usize]) -> bool {
        built.migrated.iter().all(|(i, m)| {
            *m != Move::Stop || {
                let h = &self.jobs[*i];
                let held: Vec<&DeviceId> =
                    h.arrangement.places.iter().flat_map(devices_of).collect();
                starved.iter().any(|&k| {
                    self.priority(&self.jobs[k]) >= STOP_BAR * self.priority(h)
                        && !built.jobs[k].waiting()
                        && (built.jobs[k].arrangement.places.iter())
                            .flat_map(devices_of)
                            .any(|d| held.contains(&d))
                })
            }
        })
    }

    /// The places running job `i` with no end may take by giving up copies (loop 11) for a set of
    /// devices in `wanted`, where a starved job's parts do not fit ([`Pool::starved`], loop 12):
    /// for each, the devices in it that hold a copy of one of its parts whose copies share the
    /// items ([`Graph::shares`]) and no such part's last copy, its copies of those parts there
    /// taken off, each part keeping one copy at least, its other parts where they are; each such
    /// set of devices once. None for a job with an end or on a move's trial. A part in copies that
    /// do not share is never taken from: it runs on its first copy alone.
    fn squeezes(&self, i: usize, wanted: &[BTreeSet<DeviceId>]) -> Vec<Vec<Place>> {
        let j = &self.jobs[i];
        if j.waiting() || j.items_left().is_some() || j.moving_trial() {
            return Vec::new();
        }
        let places = &j.arrangement.places;
        // Its parts it may give copies of up: those whose copies share the items.
        let sharing = |p: usize| j.graph.shares(p, &places[p]);
        let copies_on = |p: usize, d: &DeviceId| {
            sharing(p) && matches!(&places[p], Place::Copies(on) if on.contains(d))
        };
        // The devices it may give up: those wanted that hold such a copy, and no such part's last.
        let held: Vec<&DeviceId> = (self.offers.iter())
            .map(|o| &o.device)
            .filter(|d| (0..places.len()).any(|p| copies_on(p, d)))
            .filter(|d| {
                !(0..places.len()).any(|p| {
                    copies_on(p, d) && matches!(&places[p], Place::Copies(on) if on.len() == 1)
                })
            })
            .collect();
        // Each set: the devices one placement of a starved job uses that it may give up.
        let mut sets: Vec<Vec<&DeviceId>> = Vec::new();
        for want in wanted {
            let set: Vec<&DeviceId> = held.iter().copied().filter(|d| want.contains(*d)).collect();
            if !set.is_empty() && !sets.contains(&set) {
                sets.push(set);
            }
        }
        let mut ways = Vec::new();
        for taken in sets {
            let places: Vec<Place> = (places.iter().enumerate())
                .map(|(p, place)| match place {
                    Place::Copies(on) if sharing(p) => {
                        Place::Copies(on.iter().filter(|d| !taken.contains(d)).cloned().collect())
                    }
                    other => other.clone(),
                })
                .collect();
            if places
                .iter()
                .any(|p| matches!(p, Place::Copies(on) if on.is_empty()))
            {
                continue;
            }
            ways.push(places);
        }
        // Each divided chain, for each wanted device a group of it is on and no other part of the
        // job: the chain divided again over its other devices (M-6).
        for c in j.cuts.keys().copied() {
            for d in self.chain_devices(j, c) {
                if !wanted.iter().any(|w| w.contains(&d)) {
                    continue;
                }
                let others = (0..places.len())
                    .filter(|p| !chain_parts(&j.graph, c).contains(p))
                    .any(|p| devices_of(&places[p]).contains(&&d));
                if others {
                    continue;
                }
                let keep: Vec<DeviceId> = (self.chain_devices(j, c).into_iter())
                    .filter(|e| *e != d)
                    .collect();
                if let Some(way) = self.chain_on(j, c, &keep)
                    && !ways.contains(&way)
                {
                    ways.push(way);
                }
            }
        }
        ways
    }

    /// The devices chain `c` of `j` is on, each once, in the pool's order.
    fn chain_devices(&self, j: &Live, c: usize) -> Vec<DeviceId> {
        let parts = chain_parts(&j.graph, c);
        (self.offers.iter())
            .map(|o| o.device.clone())
            .filter(|d| (parts.iter()).any(|&p| devices_of(&j.arrangement.places[p]).contains(&d)))
            .collect()
    }

    /// `j`'s places with chain `c` divided over the devices `devices` ([`Pool::divide`]), its
    /// other parts where they are; None where it cannot be, or where it is so already.
    fn chain_on(&self, j: &Live, c: usize, devices: &[DeviceId]) -> Option<Vec<Place>> {
        let (at, on) = self.divide(j, c, |d| devices.contains(&self.offers[d].device))?;
        let parts = chain_parts(&j.graph, c);
        let mut places = j.arrangement.places.clone();
        let mut group = 0;
        for (k, &p) in parts.iter().enumerate() {
            if at.contains(&k) {
                group += 1;
            }
            places[p] = Place::On(self.offers[on[group]].device.clone());
            // A back part goes with its forward part: a pair is one group.
            for b in backs_of(&j.graph, p) {
                places[b] = places[p].clone();
            }
        }
        (places != j.arrangement.places).then_some(places)
    }

    /// Whether running job `j`, its trial aside, would weigh a spread onto device `d`: it has
    /// items left, or no end the pool knows (loop 11) and `d` is free for it
    /// ([`Pool::free_for_no_end`]); a rate; and a replicable part that may take a copy there.
    fn may_spread(&self, j: &Live, d: &DeviceId) -> bool {
        !j.waiting()
            && match j.items_left() {
                Some(left) => left > 0,
                None => self.free_for_no_end(d),
            }
            && self.rates(&self.jobs)[j.graph.job.name.as_str()].0 > 0.0
            && (0..j.graph.parts.len()).any(|p| spreadable(j, p) && self.may_copy(j, p, d))
    }

    /// Whether a job with no end may spread onto device `d`: no job holds a part on it, and no
    /// waiting job may use it ([`Pool::may_use`]: a group of it allowed there, as
    /// [`Pool::kept_off`] answers, memory alone included; or a copy of one of its parts). A device
    /// freed goes to a waiting job first, so that a spread does not take it only for a squeeze to
    /// take it back on the next run.
    fn free_for_no_end(&self, d: &DeviceId) -> bool {
        !self.holdings().get(d).is_some_and(|h| !h.is_empty())
            && !(0..self.jobs.len()).any(|w| {
                self.jobs[w].waiting()
                    && self
                        .may_use(w, &self.group_devices(&self.jobs[w]))
                        .contains(d)
            })
    }

    /// Whether part `p` of `j`, placed as copies, may take a copy on `d`: it has none there and
    /// is eligible there, as copies are placed.
    fn may_copy(&self, j: &Live, p: usize, d: &DeviceId) -> bool {
        matches!(&j.arrangement.places[p], Place::Copies(on) if !on.contains(d))
            && self.eligibility(j, p, d).is_none()
    }

    /// The spreads running job `i` may make onto the devices `freed`, each other than where it
    /// is: on each device, a copy there of each nonempty set of its replicable parts, its other
    /// parts where they are; and, onto two or more, a copy of every such part on each of them; a
    /// part's copy only where it is eligible, as copies are placed. None for a job on trial, nor
    /// for one that [`Pool::shifts`] would not move. Where the sets, counted at most (`2^r − 1`
    /// on each freed device that may take a copy of one of its `r` parts it lacks, and one more
    /// onto two or more), pass [`EXHAUSTIVE`], the job has one way a device, a copy there of
    /// every part that may take one, and the one onto all of them: counted, not built.
    fn spreads(&self, i: usize, freed: &[DeviceId]) -> Vec<Vec<Place>> {
        let j = &self.jobs[i];
        if j.trial.is_some() {
            return Vec::new();
        }
        let mut ways = self.chain_spreads(i, freed);
        let lacking: Vec<&DeviceId> = freed.iter().filter(|d| self.may_spread(j, d)).collect();
        if lacking.is_empty() {
            return ways;
        }
        let copies: Vec<usize> = (0..j.graph.parts.len())
            .filter(|&p| matches!(j.arrangement.places[p], Place::Copies(_)) && spreadable(j, p))
            .collect();
        let r = copies.len();
        let at_most = (lacking.len() as f64) * (2f64.powi(r.min(64) as i32) - 1.0)
            + if lacking.len() >= 2 { 1.0 } else { 0.0 };
        // Each set of the parts as the indices into `copies` it holds.
        let sets: Vec<Vec<usize>> = if at_most > EXHAUSTIVE as f64 {
            vec![(0..r).collect()]
        } else {
            (1..(1usize << r))
                .map(|set| (0..r).filter(|k| set & (1 << k) != 0).collect())
                .collect()
        };
        let add = |places: &mut [Place], p: usize, d: &DeviceId| {
            if self.may_copy(j, p, d)
                && let Place::Copies(on) = &mut places[p]
            {
                on.push(d.clone());
                on.sort();
            }
        };
        let keep = |places: Vec<Place>, ways: &mut Vec<Vec<Place>>| {
            if places != j.arrangement.places && !ways.contains(&places) {
                ways.push(places);
            }
        };
        for d in &lacking {
            for set in &sets {
                let mut places = j.arrangement.places.clone();
                for &k in set {
                    add(&mut places, copies[k], d);
                }
                keep(places, &mut ways);
            }
        }
        if lacking.len() >= 2 {
            let mut places = j.arrangement.places.clone();
            for &p in &copies {
                for d in &lacking {
                    add(&mut places, p, d);
                }
            }
            keep(places, &mut ways);
        }
        self.without_late(i, ways)
    }

    /// The spreads back of running job `i` with no end, not on trial: each divided chain of it,
    /// for each device freed that is free for it ([`Pool::free_for_no_end`]), divided again over
    /// its devices and that one (M-6).
    fn chain_spreads(&self, i: usize, freed: &[DeviceId]) -> Vec<Vec<Place>> {
        let j = &self.jobs[i];
        if j.waiting() || j.items_left().is_some() || j.trial.is_some() {
            return Vec::new();
        }
        let mut ways: Vec<Vec<Place>> = Vec::new();
        for c in j.cuts.keys().copied() {
            for d in freed.iter().filter(|d| self.free_for_no_end(d)) {
                let mut devices = self.chain_devices(j, c);
                if devices.contains(d) {
                    continue;
                }
                devices.push(d.clone());
                if let Some(way) = self.chain_on(j, c, &devices)
                    && !ways.contains(&way)
                {
                    ways.push(way);
                }
            }
        }
        ways
    }

    /// What moving running job `i` to where `jobs` has it costs and gains, `rates_now` being
    /// each job's rate as the pool is: see [`mag_by::Moved`]; with the band of its rate there.
    fn moved(
        &self,
        i: usize,
        jobs: &[Live],
        rates_now: &BTreeMap<&str, (f64, f64)>,
    ) -> (Moved, f64) {
        let j = &self.jobs[i];
        let name = j.graph.job.name.as_str();
        let now = rates_now[name];
        let then = self.rates(jobs)[name];
        let to = &jobs[i].arrangement;
        let in_flight = self.in_flight_by(j, to, &|_, _, c| c);
        (self.weigh(j, to, now, then, in_flight), then.1)
    }

    /// What moving job `j` to the arrangement `to` costs and gains, from its rate and band where it
    /// runs, its rate and band there as the rate model gives it, and the seconds of its steps in
    /// flight that the move loses.
    fn weigh(
        &self,
        j: &Live,
        to: &Arrangement,
        (rate_now, band_now): (f64, f64),
        (rate, band): (f64, f64),
        in_flight_seconds: f64,
    ) -> Moved {
        let name = j.graph.job.name.as_str();
        let places = to.places.as_slice();
        let left = j.items_left().unwrap_or(0);
        // Each member's fetches and the edges it would take from another member, at its rate.
        let fetches = self.fetch_bytes(j, places);
        // Folded from 0.0: a sum of none is -0.0, and the record would say so.
        let fetch_seconds = fetches
            .iter()
            .map(|(m, bytes)| *bytes as f64 / self.fetch_rate(m).0)
            .fold(0.0, |a, b| a + b);
        // Folded from 0.0 too: with no step to run again the sum is of none. What a copy that
        // stays ran is not run again.
        let from = &j.arrangement;
        let rerun_seconds = (j.steps.values().flatten())
            .filter(|((p, d, copy), _)| !copy_stays(&j.graph, (from, to), (*p, d, *copy)))
            .fold(0.0, |a, (_, seconds)| a + seconds);
        let rate_of = |m: &str| self.fetch_rate(m).0;
        let (begins, stops, takers) = crossings(j, places, &rate_of);
        // The edges within a chain that cross, now and under the candidate, are in both rates
        // already; their rates are recorded, and their estimate counted in the gain's band.
        let (chained_now, takers_now) = self.chain_crossings(j, &j.arrangement.places);
        let (chained_then, takers_then) = self.chain_crossings(j, places);
        let mut priced: BTreeSet<&str> = fetches.keys().copied().collect();
        priced.extend(takers);
        priced.extend(takers_now);
        priced.extend(takers_then);
        let fetch_rates = priced
            .into_iter()
            .map(|m| {
                let (bytes_per_second, stated) = self.fetch_rate(m);
                FetchRate {
                    member: m.into(),
                    bytes_per_second,
                    stated,
                }
            })
            .collect();
        // Each edge timed on the side where it crosses: the seconds an item now, the edges that
        // stop crossing among them, against the model's seconds under the candidate, the edges
        // that begin to cross among them, as a ratio taken to the model's rate now. Both sides'
        // seconds are positive, so the rate is, unless the model stops the job (`rate` 0).
        let modelled = 1.0 / rate;
        let now_seconds = 1.0 / rate_now;
        let scale = now_seconds / (now_seconds + stops);
        let rate = if rate > 0.0 {
            rate_now * (now_seconds + stops) / (modelled + begins)
        } else {
            0.0
        };
        let left_f = left as f64;
        let (now, then) = (left_f / rate_now, left_f / rate);
        Moved {
            job: name.into(),
            items_left: left,
            rate_now,
            rate,
            fetch_seconds,
            fetch_rates,
            rerun_seconds,
            in_flight_seconds,
            crossing_begins_seconds: begins,
            crossing_stops_seconds: stops,
            stop_seconds: fetch_seconds + rerun_seconds + in_flight_seconds,
            // The steps' seconds are as they ran; the fetch's are estimated, and a step in flight
            // may have just begun or be nearly done.
            stop_band_seconds: fetch_seconds * ESTIMATE_BAND + in_flight_seconds,
            gain_seconds: now - then,
            gain_band_seconds: now * band_now
                + left_f * scale * modelled * band
                + left_f * scale * (begins + stops + chained_now + chained_then) * ESTIMATE_BAND,
            trial_seconds: None,
        }
    }

    /// Job `i`'s rate where it runs, and its band, measured by its runners' live trace: the rate
    /// model, each part's cost on a device the mean of its steps there once it has
    /// [`TRIAL_STEPS`], the cost stated or estimated before.
    fn rate_before(&self, i: usize) -> (f64, f64) {
        self.rate_traced(i, SHARE_STEPS)
    }

    /// [`Pool::rate_before`], a figure measured beside other jobs standing once it has `least`
    /// steps.
    fn rate_traced(&self, i: usize, least: u64) -> (f64, f64) {
        let j = &self.jobs[i];
        let cost = |p: usize, d: &DeviceId, stated: Cost| {
            traced_cost(j, p, d, stated.clone(), (TRIAL_STEPS, true)).unwrap_or(stated)
        };
        self.rates_by(&self.jobs, Some((i, &cost)), &[], least)[j.graph.job.name.as_str()]
    }

    /// Ends the trials that a change at `at` ends: each told past [`TRIAL_DEADLINE`] times its
    /// seconds, and, after a step or a result of job `stepped`, its trial once each part moved
    /// has [`TRIAL_STEPS`] settled steps on its new device and as many past its settled window
    /// ([`Traced`]), or past its seconds once each has a settled step.
    fn end_trials(&mut self, at: f64, stepped: Option<&str>) -> Vec<Trial> {
        let mut ended = Vec::new();
        for i in 0..self.jobs.len() {
            let j = &self.jobs[i];
            let Some(t) = &j.trial else { continue };
            // A share's trial is measured by the steps of the jobs it slowed too.
            let own = stepped.is_some_and(|s| {
                s == j.graph.job.name || t.slowed.iter().any(|(name, ..)| name == s)
            });
            let told = |settled: u64, after: u64| {
                t.moved.iter().all(|(p, d)| {
                    j.trace
                        .get(&(*p, d.clone()))
                        .is_some_and(|s| s.settled.count >= settled && s.after.count >= after)
                })
            };
            let shared = !t.slowed.is_empty() || t.raise;
            let measured = own
                && told(TRIAL_STEPS, TRIAL_STEPS)
                && (!shared || self.share_measured(i, &t.moved));
            // A share's trial, or a raise's, is judged only measured, or past its deadline.
            let past = own && !shared && at > t.began + t.seconds && told(1, 0);
            if measured || past || at > t.began + TRIAL_DEADLINE * t.seconds {
                ended.push(self.end_trial(i, at));
            }
        }
        ended
    }

    /// Ends job `i`'s trial at `at`: weighs going back as a J6 move, from the rate measured on
    /// trial and the rate measured before, going back's own stop charged, and goes back where
    /// its gain is more than its stop.
    fn end_trial(&mut self, i: usize, at: f64) -> Trial {
        let t = self.jobs[i].trial.take().expect("a job on trial");
        if !t.slowed.is_empty() {
            return self.end_share_trial(i, t);
        }
        if t.raise {
            return self.end_raise_trial(i, t);
        }
        let j = &self.jobs[i];
        // Each part's cost on trial: the mean of its settled steps since the move, however few,
        // scaled as before a move by the steps past their settled windows; where a part on its
        // device has told none past its window (a trial past its seconds or its deadline),
        // unscaled. A part moved that has told no settled step there takes at least the trial's
        // seconds so far a step.
        let elapsed = (at - t.began).max(0.0);
        let cost = |p: usize, d: &DeviceId, stated: Cost| match traced_cost(
            j,
            p,
            d,
            stated.clone(),
            (1, false),
        ) {
            Some(c) => c,
            None if t.moved.contains(&(p, d.clone())) => Cost {
                seconds_per_step: stated.seconds_per_step.max(elapsed),
                ..stated
            },
            None => stated,
        };
        // On the devices it moved onto, only what it has done there since: a part stalled there
        // is not rated by what it did beside the same parts before it left.
        let fresh: Vec<&DeviceId> = t.moved.iter().map(|(_, d)| d).collect();
        let measured = self.rates_by(&self.jobs, Some((i, &cost)), &fresh, SHARE_STEPS)
            [j.graph.job.name.as_str()];
        // The pool's tallies, as `measured` gives them: every step of each unit on each device,
        // of any job, not the job's trace the rates are worked from (`Trial::costs`).
        let mut costs = Vec::new();
        let mut seen = BTreeSet::new();
        for places in [&t.back, &j.arrangement.places] {
            for (p, place) in places.iter().enumerate() {
                let unit = &j.graph.parts[p].unit;
                for d in devices_of(place) {
                    let key = (d.clone(), unit.name.clone(), unit.version);
                    if seen.insert(key.clone())
                        && let Some(m) = self.measured_one(&key)
                    {
                        costs.push(m);
                    }
                }
            }
        }
        // Going back: onto devices still in the pool, its places meeting every constraint now.
        let mut jobs = self.jobs.clone();
        jobs[i].arrangement.places = t.back.clone();
        jobs[i].arrangement.counts = t.counts.clone();
        let to = &jobs[i].arrangement;
        let present = t
            .back
            .iter()
            .flat_map(devices_of)
            .all(|d| self.offer(d).is_some());
        let back = (present && self.removal(&jobs).is_none() && measured.0 > 0.0)
            .then(|| {
                let in_flight = self.in_flight_by(j, to, &cost);
                self.weigh(j, to, measured, t.rate_before, in_flight)
            })
            .filter(|m| m.rate > 0.0);
        let went_back = back
            .as_ref()
            .is_some_and(|m| m.gain_seconds > m.stop_seconds);
        let trial = Trial {
            job: j.graph.job.name.clone(),
            rate_predicted: t.rate_predicted.0,
            rate_predicted_band: t.rate_predicted.1,
            rate_measured: measured.0,
            rate_before: t.rate_before.0,
            costs,
            back,
            went_back,
            slowed: Vec::new(),
        };
        if went_back {
            self.jobs[i].arrangement.places = t.back;
            self.jobs[i].arrangement.counts = t.counts;
        }
        trial
    }

    /// The items a second the copies of job `jobs[i]`'s parts on each device of `on` run, each part
    /// alone on its device, summed, and the widest band of their means (a step's spread over the
    /// root of their count), from the steps kept of each at its count there, alone ([`Beside`]),
    /// once each has `least` of each copy; with the fewest steps among them. None where another
    /// job's part runs on a device of `on`, or a part has fewer steps there: a raise is judged by
    /// what the copies raised run, not by the job's rate, whose other parts and devices it does not
    /// change.
    fn copies_rate(
        &self,
        i: usize,
        on: &[(usize, DeviceId)],
        least: u64,
    ) -> Option<((f64, f64), u64)> {
        let j = &self.jobs[i];
        let (mut rate, mut band, mut fewest) = (0.0, 0.0_f64, u64::MAX);
        for (p, d) in on {
            if others_on(&self.jobs, i, d) {
                return None;
            }
            let key = (
                d.clone(),
                j.graph.job.name.clone(),
                j.graph.parts[*p].name.clone(),
                own_on(j, d),
            );
            let tally = self.beside.get(&key)?.get(&sharing_on(&self.jobs, i, d))?;
            let copies = copies_on(j, *p, d);
            if tally.count < least.max(1) * u64::from(copies) || tally.mean() <= 0.0 {
                return None;
            }
            rate += f64::from(copies) / tally.mean();
            band = band.max(tally.band() / (tally.count as f64).sqrt());
            fewest = fewest.min(tally.count);
        }
        Some(((rate, band), fewest))
    }

    /// The rate the loop of job `i` runs at ([`Taking::rate`]) with `count` copies of part `p` on
    /// `d` that run `rate` items a second there between them, every other copy as it is now. None
    /// where no learner takes the part's results.
    fn loop_rate(
        &self,
        i: usize,
        p: usize,
        d: &DeviceId,
        (count, rate): (u32, f64),
    ) -> Option<f64> {
        (self.takings_now(i).iter())
            .filter(|t| t.source == p)
            .map(|t| t.with(d, count, Some(f64::from(count) / rate)).rate())
            .reduce(f64::min)
    }

    /// Ends the raise's trial `t` of job `i` (J11): judged as a share's trial of the part beside
    /// its own copies, by the copies raised alone ([`Pool::copies_rate`]). Where another job's
    /// part runs on a device raised, or the copies there have fewer than two steps at the count
    /// raised, it is not judged, and the count stays. Else their items a second, measured from
    /// those steps however few, at the top of their mean's band, against what they ran at the
    /// count before, measured: where that is less, or the job's need breaks at its rate now, the
    /// count goes back, and the trace of the copies raised with it, their steps at the count raised
    /// no measure of the count they go back to. A count judged is tried there, and not raised to
    /// again.
    ///
    /// Copies a learner takes from are judged by the rate their loop runs at with each of those
    /// three figures ([`Pool::loop_rate`]), and not by their own: more copies are held back more
    /// while the learner steps, so they may run more items a second there and the loop fewer.
    fn end_raise_trial(&mut self, i: usize, t: OnTrial) -> Trial {
        const LEAST: u64 = 2;
        let measured = self.copies_rate(i, &t.moved, LEAST);
        let judged = measured.is_some();
        let ((rate, band), _) = measured.unwrap_or(((0.0, 0.0), 0));
        let j = &self.jobs[i];
        // What it is judged by, of the copies raised running `rate` items a second there at the
        // counts `counts`: that, or their loop's rate where a learner takes their results.
        let by = |counts: &[CopyCount], rate: f64| match &t.moved[..] {
            [(p, d)] if rate > 0.0 => {
                let count = copies_counted(counts, *p, d);
                self.loop_rate(i, *p, d, (count, rate)).unwrap_or(rate)
            }
            _ => rate,
        };
        let before = by(&t.counts, t.rate_before.0);
        let now = by(&j.arrangement.counts, rate);
        let top = by(&j.arrangement.counts, rate * (1.0 + band));
        let need = (j.graph.job.need.rate_per_second)
            .is_some_and(|need| self.rate_traced(i, LEAST).0 < need);
        let went_back = judged && (need || top < before);
        let mut costs = Vec::new();
        let mut seen = BTreeSet::new();
        for (p, d) in &t.moved {
            let unit = &j.graph.parts[*p].unit;
            let key = (d.clone(), unit.name.clone(), unit.version);
            if seen.insert(key.clone())
                && let Some(m) = self.measured_one(&key)
            {
                costs.push(m);
            }
        }
        let trial = Trial {
            job: j.graph.job.name.clone(),
            rate_predicted: t.rate_predicted.0,
            rate_predicted_band: t.rate_predicted.1,
            rate_measured: now,
            rate_before: before,
            costs,
            back: None,
            went_back,
            slowed: Vec::new(),
        };
        if judged {
            let j = &self.jobs[i];
            let keys: Vec<_> = (t.moved.iter())
                .map(|(p, d)| {
                    let key = (
                        d.clone(),
                        j.graph.job.name.clone(),
                        j.graph.parts[*p].name.clone(),
                        own_on(j, d),
                    );
                    (key, sharing_on(&self.jobs, i, d))
                })
                .collect();
            for (key, sharing) in keys {
                self.tried.entry(key).or_default().insert(sharing);
            }
        }
        if went_back {
            let j = &mut self.jobs[i];
            // The counts it raised alone: another device may have left, and its count, since.
            for (p, d) in &t.moved {
                let count = copies_counted(&t.counts, *p, d);
                set_count(&mut j.arrangement, *p, d, count);
            }
            j.trace
                .retain(|(p, d), _| !t.moved.contains(&(*p, d.clone())));
        }
        trial
    }

    /// Whether every job on each device in `on` beside job `i` is rated there at a figure
    /// measured: what a share's trial waits for.
    fn share_measured(&self, i: usize, on: &[(usize, DeviceId)]) -> bool {
        let devices: BTreeSet<&DeviceId> = on.iter().map(|(_, d)| d).collect();
        devices.into_iter().all(|d| {
            (0..self.jobs.len())
                .filter(|&k| {
                    let j = &self.jobs[k];
                    k == i
                        || (j.arrangement.places.iter().enumerate())
                            .any(|(p, place)| runs_on(j, p, place).contains(&d))
                })
                .all(|k| self.shared_seconds(&self.jobs, k, d, SHARE_STEPS).is_some())
        })
    }

    /// Ends the share's trial `t` of job `i`, placed from waiting beside the jobs it slowed. Where
    /// a job it slowed has ended or moved since it began, or a job there has fewer than two steps
    /// beside the others on a device shared, it is not judged, and the job stays. Else it is
    /// weighed by the score on what it measured: the job and those it slowed, each at its rate
    /// from the steps kept beside the others, however few, where its runners' trace gives the
    /// rest, at the top of their mean's band (a step's spread over the root of their count), at
    /// its priority over its best alone (the job placed at its own as it was placed), against
    /// those it slowed at their rates alone before it. The job goes back to waiting where that is
    /// less, as a share that loses outside its band, or where the need of any of them breaks.
    fn end_share_trial(&mut self, i: usize, t: OnTrial) -> Trial {
        // A mean of one step has no spread: a job is measured beside the others with two.
        const LEAST: u64 = 2;
        let j = &self.jobs[i];
        let name = j.graph.job.name.as_str();
        // Each job's rate now, as its rate alone before it was: by its runners' trace where no
        // figure measured beside others stands.
        let rates: BTreeMap<&str, (f64, f64)> = std::iter::once(name)
            .chain(t.slowed.iter().map(|(other, ..)| other.as_str()))
            .filter_map(|n| {
                let k = self.jobs.iter().position(|o| o.graph.job.name == n)?;
                Some((n, self.rate_traced(k, LEAST)))
            })
            .collect();
        // Each job it slowed, if the pool still holds it, and whether it stayed where it was.
        let slowed: Vec<SlowedNow> = (t.slowed.iter())
            .map(|(other, alone, places)| {
                let o = self.jobs.iter().find(|o| &o.graph.job.name == other);
                let stayed = o.is_some_and(|o| &o.arrangement == places);
                (other.as_str(), o, *alone, stayed)
            })
            .collect();
        let stayed = slowed.iter().all(|(.., stayed)| *stayed);
        // Each job's band of its mean on the devices it shares, and whether it kept steps there.
        let devices: BTreeSet<&DeviceId> = t.moved.iter().map(|(_, d)| d).collect();
        let mean_band = |k: usize| {
            let o = &self.jobs[k];
            let on = (devices.iter()).filter(|d| {
                (o.arrangement.places.iter().enumerate())
                    .any(|(p, place)| runs_on(o, p, place).contains(*d))
            });
            on.fold((0.0_f64, true), |(band, kept), d| {
                match self.shared_seconds(&self.jobs, k, d, LEAST) {
                    Some((_, b, n)) => (band.max(b / (n as f64).sqrt()), kept),
                    None => (band.max(ESTIMATE_BAND), false),
                }
            })
        };
        let index = |name: &str| self.jobs.iter().position(|o| o.graph.job.name == name);
        let top = |name: &str| {
            let rate = rates.get(name).map_or(0.0, |r| r.0);
            index(name).map_or(0.0, |k| rate * (1.0 + mean_band(k).0))
        };
        let (shared, alone) = self.share_scores(i, t.priority, &t.slowed, top);
        // Judged only where every job there kept steps beside the others: unmeasured, a job's
        // rate is its cost summed, which is what the trial is to replace.
        let measured = std::iter::once(i)
            .chain(slowed.iter().filter_map(|(other, ..)| index(other)))
            .all(|k| mean_band(k).1);
        let judged = stayed && measured;
        // The need of the job or any it slowed, each at its rate now.
        let need = std::iter::once(j)
            .chain(slowed.iter().filter_map(|(_, o, ..)| *o))
            .any(|o| {
                o.graph.job.need.rate_per_second.is_some_and(|need| {
                    rates
                        .get(o.graph.job.name.as_str())
                        .is_some_and(|r| r.0 < need)
                })
            });
        let went_back = judged && (need || shared < alone);
        let slowed: Vec<Slowed> = (slowed.iter())
            .map(|(other, _, rate_alone, _)| Slowed {
                job: other.to_string(),
                rate_alone: rate_alone.0,
                rate_shared: judged.then(|| rates[*other].0),
            })
            .collect();
        let mut costs = Vec::new();
        let mut seen = BTreeSet::new();
        for (p, d) in &t.moved {
            let unit = &j.graph.parts[*p].unit;
            let key = (d.clone(), unit.name.clone(), unit.version);
            if seen.insert(key.clone())
                && let Some(m) = self.measured_one(&key)
            {
                costs.push(m);
            }
        }
        let trial = Trial {
            job: name.into(),
            rate_predicted: t.rate_predicted.0,
            rate_predicted_band: t.rate_predicted.1,
            rate_measured: rates[name].0,
            rate_before: 0.0,
            costs,
            back: None,
            went_back,
            slowed,
        };
        // Judged, its figures stand in the score however few their steps: a share that lost is
        // weighed again at what it measured, and is placed again only as its aging makes that up.
        if judged {
            let held: Vec<(usize, DeviceId)> = (0..self.jobs.len())
                .flat_map(|k| {
                    let o = &self.jobs[k];
                    let ours = k == i || t.slowed.iter().any(|(s, ..)| s == &o.graph.job.name);
                    (t.moved.iter())
                        .map(|(_, d)| d)
                        .filter(move |d| {
                            ours && (o.arrangement.places.iter().enumerate())
                                .any(|(p, place)| runs_on(o, p, place).contains(d))
                        })
                        .map(move |d| (k, d.clone()))
                })
                .collect();
            for (k, d) in held {
                self.judged_on(k, &d);
            }
        }
        if went_back {
            self.jobs[i].arrangement.places = t.back;
            self.jobs[i].arrangement.counts = t.counts;
        }
        trial
    }

    /// Each unit on each device in the pool that ran a step of it, with its seconds a step as
    /// the loop predicts them and as measured: the mean of every settled step of it there the
    /// pool was told, of any job, unscaled: the unit's own seconds.
    pub fn measured(&self) -> Vec<Measured> {
        self.measured
            .keys()
            .filter_map(|key| self.measured_one(key))
            .collect()
    }

    /// The steps of part `part` of job `job` on `device` past its runner's settled window, by the
    /// parts of other jobs that shared the device with each ([`Sharing`]), the set alone, if any
    /// ran alone, first: told while the job's parts on the device were those it has there now,
    /// or, where it waits, `own`. None where the pool holds no such job, or the part has told no
    /// such step there.
    /// Part `part` of job `job` as [`Sharing`] names it on `device` ([`shown`]): as given, where
    /// the pool no longer holds the job or the part.
    fn shown_by_name(&self, job: String, part: String, device: &DeviceId) -> (String, String) {
        let j = self.jobs.iter().find(|j| j.graph.job.name == job);
        let p = j.and_then(|j| j.graph.parts.iter().position(|p| p.name == part));
        match (j, p) {
            (Some(j), Some(p)) => (job, shown(j, p, device)),
            _ => (job, part),
        }
    }

    pub fn shared(&self, job: &str, part: &str, device: &DeviceId, own: &[&str]) -> Vec<Shared> {
        let Some(j) = self.jobs.iter().find(|j| j.graph.job.name == job) else {
            return Vec::new();
        };
        let own = match j.waiting() {
            true => own.iter().map(|p| p.to_string()).collect(),
            false => own_on(j, device),
        };
        let key = (device.clone(), job.to_owned(), part.to_owned(), own);
        let Some(by) = self.beside.get(&key) else {
            return Vec::new();
        };
        by.iter()
            .map(|(sharing, tally)| Shared {
                sharing: sharing.clone(),
                count: tally.count,
                mean_seconds: tally.mean(),
                band: tally.band(),
            })
            .collect()
    }

    fn measured_one(&self, key: &(DeviceId, String, u32)) -> Option<Measured> {
        let (device, name, version) = key;
        let tally = self.measured.get(key)?;
        let unit = Unit {
            name: name.clone(),
            version: *version,
        };
        let predicted = self.cost(self.offer(device)?, &unit);
        Some(Measured {
            unit,
            device: device.clone(),
            predicted_seconds: predicted.seconds_per_step,
            predicted_band: predicted.band,
            mean_seconds: tally.mean(),
            count: tally.count,
        })
    }

    /// The seconds of the steps that a move of `j` to the arrangement `to` loses in flight, at the
    /// cost the rate model takes, `cost` giving it for a part and device from the cost stated or
    /// estimated. A member runs a job's parts with one runner, which steps one part at a time, and
    /// each copy of a part whose copies share the items ([`Graph::shares`]) with a runner of its
    /// own; a move replaces them all but the copies that stay ([`copy_stays`]) and a part that
    /// holds state, a learner, which stays ([`state_stays`]), so each other loses its step in
    /// flight: half a step of the costliest part a member's runner runs, and half a
    /// step of each such copy on its device. Copies on one device step in turn, so at most one is
    /// running and the rest have at most begun: half a step each is an upper estimate of what runs
    /// again, careful for a price that restrains.
    fn in_flight_by(&self, j: &Live, to: &Arrangement, cost: &CostBy<'_>) -> f64 {
        let mut costliest: BTreeMap<&str, f64> = BTreeMap::new();
        let mut copies = 0.0;
        for (p, place) in j.arrangement.places.iter().enumerate() {
            if state_stays(&j.graph, (&j.arrangement, to), p) {
                continue;
            }
            let shares = j.graph.shares(p, place);
            // A part in copies that do not share runs on its first copy alone.
            let on = match place {
                Place::Copies(on) if !shares => on.first().into_iter().collect(),
                _ => devices_of(place),
            };
            for d in on {
                let Some(o) = self.offer(d) else { continue };
                let stated = self.cost(o, &j.graph.parts[p].unit);
                let seconds = cost(p, d, stated).seconds_per_step;
                if shares {
                    let lost = (0..copies_on(j, p, d))
                        .filter(|&c| !copy_stays(&j.graph, (&j.arrangement, to), (p, d, c)))
                        .count();
                    copies += lost as f64 * seconds / 2.0;
                } else {
                    let most = costliest.entry(d.member.as_str()).or_insert(0.0);
                    *most = most.max(seconds);
                }
            }
        }
        costliest.values().map(|s| s / 2.0).sum::<f64>() + copies
    }

    /// The bytes of the weights a job's parts, placed at `places`, hold that a member they would
    /// move to does not, by that member: each blob once for each member.
    fn fetch_bytes<'a>(&'a self, j: &'a Live, places: &'a [Place]) -> BTreeMap<&'a str, u64> {
        let mut fetched: BTreeSet<(&str, &str)> = BTreeSet::new();
        let mut bytes: BTreeMap<&str, u64> = BTreeMap::new();
        for (p, (was, will)) in j.arrangement.places.iter().zip(places).enumerate() {
            let before = devices_of(was);
            for d in devices_of(will).into_iter().filter(|d| !before.contains(d)) {
                let held = self.holds.get(&d.member);
                for w in &j.graph.parts[p].weights {
                    if !held.is_some_and(|h| h.contains(&w.hash))
                        && fetched.insert((d.member.as_str(), w.hash.as_str()))
                    {
                        let b = bytes.entry(d.member.as_str()).or_insert(0);
                        *b = b.saturating_add(w.bytes);
                    }
                }
            }
        }
        bytes
    }

    /// The fetches ahead of `candidate`'s moves of running jobs (`migrated`, after the `touched`
    /// jobs' arrangements): for each job it moves to a member that does not hold the weights its
    /// parts would there, and of which no fetch ahead is asked yet, the blobs that member lacks,
    /// asked of the first device of it the job would take.
    fn fetches_ahead(
        &self,
        candidate: &Candidate,
        migrated: &[usize],
        touched: usize,
    ) -> Vec<FetchAhead> {
        let mut asked = Vec::new();
        for (k, &i) in migrated.iter().enumerate() {
            let j = &self.jobs[i];
            let name = &j.graph.job.name;
            if candidate.moved[k].fetch_seconds <= 0.0 || self.ahead.contains_key(name) {
                continue;
            }
            let places = &candidate.arrangements[touched + k].places;
            for (device, blobs) in self.fetch_blobs(j, places) {
                asked.push(FetchAhead {
                    job: name.clone(),
                    device,
                    blobs: blobs.into_iter().collect(),
                });
            }
        }
        asked
    }

    /// [`Pool::fetch_bytes`]'s blobs: by member, the first device of it a part moves to, and the
    /// hashes of the weights it does not hold.
    fn fetch_blobs(&self, j: &Live, places: &[Place]) -> BTreeMap<DeviceId, BTreeSet<String>> {
        let mut by_member: BTreeMap<&str, (DeviceId, BTreeSet<String>)> = BTreeMap::new();
        for (p, (was, will)) in j.arrangement.places.iter().zip(places).enumerate() {
            let before = devices_of(was);
            for d in devices_of(will).into_iter().filter(|d| !before.contains(d)) {
                let held = self.holds.get(&d.member);
                for w in &j.graph.parts[p].weights {
                    if !held.is_some_and(|h| h.contains(&w.hash)) {
                        (by_member.entry(d.member.as_str()))
                            .or_insert_with(|| (d.clone(), BTreeSet::new()))
                            .1
                            .insert(w.hash.clone());
                    }
                }
            }
        }
        by_member.into_values().collect()
    }

    /// The fetches ahead of moves the job could no longer make are done with: of a job the pool
    /// no longer holds, or onto a device on which a blob asked is read by no part that may now go
    /// there, as when its member's trust is lowered below the weights' keep
    /// ([`Pool::eligibility`]).
    fn prune_ahead(&mut self) {
        let mut ahead = std::mem::take(&mut self.ahead);
        for (job, asked) in &mut ahead {
            let Some(j) = self.jobs.iter().find(|j| &j.graph.job.name == job) else {
                asked.clear();
                continue;
            };
            asked.retain(|f| {
                let may: Vec<usize> = (0..j.graph.parts.len())
                    .filter(|&p| self.eligibility(j, p, &f.device).is_none())
                    .collect();
                f.blobs.iter().all(|b| {
                    (may.iter()).any(|&p| j.graph.parts[p].weights.iter().any(|w| &w.hash == b))
                })
            });
        }
        ahead.retain(|_, asked| !asked.is_empty());
        self.ahead = ahead;
    }

    /// The fetches ahead asked of `device` are done with: it left.
    fn forget_ahead(&mut self, device: &DeviceId) {
        for asked in self.ahead.values_mut() {
            asked.retain(|f| &f.device != device);
        }
        self.ahead.retain(|_, asked| !asked.is_empty());
    }

    /// The rate `member` fetches at, in bytes a second, and whether it stated it: the rate it
    /// said when it joined ([`Member::fetch_bytes_per_second`]), or [`FETCH_BYTES_PER_SECOND`]
    /// where it said none, or one not above 0 or not finite ([`rate_taken`]).
    fn fetch_rate(&self, member: &str) -> (f64, bool) {
        let stated = (self.members.iter())
            .find(|m| m.name == member)
            .and_then(|m| m.fetch_bytes_per_second)
            .and_then(rate_taken);
        match stated {
            Some(rate) => (rate, true),
            None => (FETCH_BYTES_PER_SECOND, false),
        }
    }

    /// Every combination of the touched jobs' choices, waiting first, devices in order, with their
    /// copies' ways to leave out the devices they contend for where `leave`; with each, every
    /// combination of the running jobs' `shifts`, staying first.
    fn every_candidate(
        &self,
        touched: &[usize],
        lists: &[Vec<Vec<usize>>],
        shifts: &[(usize, Vec<Vec<Place>>)],
        leave: bool,
    ) -> Vec<Built> {
        // Each job's choices: None to wait, or a device per group.
        let mut combos: Vec<Vec<Option<Vec<usize>>>> = vec![Vec::new()];
        for &i in touched {
            let mut next = Vec::new();
            for prefix in &combos {
                let mut wait = prefix.clone();
                wait.push(None);
                next.push(wait);
                for devices in device_tuples(&lists[i]) {
                    let mut p = prefix.clone();
                    p.push(Some(devices));
                    next.push(p);
                }
            }
            combos = next;
        }
        // Each running job's choices: None to stay, or one of its ways.
        let mut ways: Vec<Vec<Option<usize>>> = vec![Vec::new()];
        for (_, options) in shifts {
            let mut next = Vec::new();
            for prefix in &ways {
                for choice in std::iter::once(None).chain((0..options.len()).map(Some)) {
                    let mut p = prefix.clone();
                    p.push(choice);
                    next.push(p);
                }
            }
            ways = next;
        }
        // How each running job's way changes it, and whether that is a squeeze: a squeeze is
        // made before the waiting jobs are placed, so that they may take the devices it frees;
        // every other way after them, as before squeezes.
        let hows: Vec<Vec<Move>> = (shifts.iter())
            .map(|(i, options)| (options.iter()).map(|o| how(&self.jobs[*i], o)).collect())
            .collect();
        let squeezing =
            |s: usize, c: usize| matches!(hows[s][c], Move::Squeeze { .. } | Move::Stop);
        let mut out = Vec::new();
        for combo in &combos {
            // The devices each job's groups go on in this combination.
            let wants: Vec<Vec<DeviceId>> = combo
                .iter()
                .map(|c| {
                    c.iter()
                        .flatten()
                        .map(|&d| self.offers[d].device.clone())
                        .collect()
                })
                .collect();
            // The waiting jobs placed after each set of squeezes, built once a set.
            let mut placed: Vec<(Vec<Option<usize>>, Vec<Built>)> = Vec::new();
            for way in &ways {
                let squeezes: Vec<Option<usize>> = (way.iter().enumerate())
                    .map(|(s, c)| c.filter(|&c| squeezing(s, c)))
                    .collect();
                if !placed.iter().any(|(key, _)| key == &squeezes) {
                    let mut start = Built {
                        jobs: self.jobs.clone(),
                        moves: Vec::new(),
                        left_out: Vec::new(),
                        no_copy: None,
                        migrated: Vec::new(),
                        raise_seconds: None,
                    };
                    for (s, c) in squeezes.iter().enumerate() {
                        let Some(c) = c else { continue };
                        let i = shifts[s].0;
                        redivide(&mut start.jobs[i], &shifts[s].1[*c]);
                        start.migrated.push((i, hows[s][*c].clone()));
                    }
                    let partial = self.place_waiting(start, touched, combo, &wants, leave);
                    placed.push((squeezes.clone(), partial));
                }
                let partial = &placed.iter().find(|(key, _)| key == &squeezes).unwrap().1;
                for base in partial {
                    let mut built = base.clone();
                    for (s, choice) in way.iter().enumerate() {
                        let Some(c) = choice else { continue };
                        if squeezing(s, *c) {
                            continue;
                        }
                        let i = shifts[s].0;
                        redivide(&mut built.jobs[i], &shifts[s].1[*c]);
                        built.migrated.push((i, hows[s][*c].clone()));
                    }
                    // In the order of the running jobs, squeezed or moved.
                    built.migrated.sort_by_key(|(i, _)| *i);
                    out.push(built);
                }
            }
        }
        out
    }

    /// The waiting jobs `touched` placed from `start`, each as `combo` says: waiting, or its
    /// groups on the devices it names, its copies on every device that holds the part and, where
    /// another job holds or wants a device, copies that leave it out: each alone, and all at once.
    fn place_waiting(
        &self,
        start: Built,
        touched: &[usize],
        combo: &[Option<Vec<usize>>],
        wants: &[Vec<DeviceId>],
        leave: bool,
    ) -> Vec<Built> {
        let mut partial = vec![start];
        for (k, &i) in touched.iter().enumerate() {
            let later: Vec<DeviceId> = wants[k + 1..].iter().flatten().cloned().collect();
            let mut next = Vec::new();
            for mut built in partial {
                let Some(devices) = &combo[k] else {
                    built.moves.push(Move::Wait);
                    next.push(built);
                    continue;
                };
                built.moves.push(Move::Fit);
                let mut seen: Vec<Vec<Place>> = Vec::new();
                let contended = if leave {
                    self.contended(&built, i, &later)
                } else {
                    Vec::new()
                };
                for out in leave_outs(&contended) {
                    let mut b = built.clone();
                    self.place(&mut b, i, devices, &out);
                    let places = &b.jobs[i].arrangement.places;
                    let empties = !out.is_empty() && places.contains(&Place::Waiting);
                    if empties || seen.contains(places) {
                        continue;
                    }
                    seen.push(places.clone());
                    next.push(b);
                }
            }
            partial = next;
        }
        partial
    }

    /// At most how many ways job `i`'s copies have to leave devices out, as [`leave_outs`] gives
    /// them, when the jobs `touched` are placed: a device it may contend for is one another job
    /// holds now, or, with another job placed beside it, any device.
    fn leave_outs_at_most(&self, i: usize, touched: &[usize]) -> usize {
        let job = &self.jobs[i];
        if !(0..job.graph.parts.len()).any(|p| copied(&job.graph, p)) || job.items_left().is_none()
        {
            return 1;
        }
        let held = |d: &DeviceId| {
            self.jobs.iter().enumerate().any(|(j, other)| {
                j != i
                    && other
                        .arrangement
                        .places
                        .iter()
                        .any(|p| devices_of(p).contains(&d))
            })
        };
        let c = if touched.len() > 1 {
            self.offers.len()
        } else {
            self.offers.iter().filter(|o| held(&o.device)).count()
        };
        1 + c + usize::from(c >= 2)
    }

    /// The devices job `i`'s replicable parts contend for in `built`, in the pool's order: those
    /// holding a part of another job, and those `later`, the groups of the jobs placed after it,
    /// want, whether or not its own groups are there too. None for a job with no replicable part.
    fn contended(&self, built: &Built, i: usize, later: &[DeviceId]) -> Vec<DeviceId> {
        let job = &built.jobs[i];
        if !(0..job.graph.parts.len()).any(|p| copied(&job.graph, p)) || job.items_left().is_none()
        {
            return Vec::new();
        }
        self.offers
            .iter()
            .map(|o| &o.device)
            .filter(|d| {
                later.contains(d)
                    || built.jobs.iter().enumerate().any(|(j, other)| {
                        j != i
                            && other
                                .arrangement
                                .places
                                .iter()
                                .any(|p| devices_of(p).contains(d))
                    })
            })
            .cloned()
            .collect()
    }

    /// Places job `i` in `built`: group `g` on device `devices[g]`, then each replicable part's
    /// copies where they may go and fit, except on the devices `leave` names.
    fn place(&self, built: &mut Built, i: usize, devices: &[usize], leave: &[DeviceId]) {
        let groups = built.jobs[i].groups();
        for (g, group) in groups.iter().enumerate() {
            let d = &self.offers[devices[g]].device;
            for &p in group {
                built.jobs[i].arrangement.places[p] = Place::On(d.clone());
            }
        }
        let parts: Vec<usize> = (0..built.jobs[i].graph.parts.len())
            .filter(|&p| copied(&built.jobs[i].graph, p))
            .collect();
        for p in parts {
            // Listed anew, the copies it has among them, of a job another part of which lost its
            // place: what they hold of their devices is the part's own.
            built.jobs[i].arrangement.places[p] = Place::Waiting;
            let mut copies = Vec::new();
            for o in self.offers.iter().filter(|o| !leave.contains(&o.device)) {
                let part = &built.jobs[i].graph.parts[p];
                let name = part.name.clone();
                if let Some(r) = self.eligibility(&built.jobs[i], p, &o.device) {
                    built.left_out.push((name, r));
                    continue;
                }
                let used = memory_used(&built.jobs, &o.device);
                let there = u64::from(copies_on(&built.jobs[i], p, &o.device));
                if used + part.memory_bytes * there > o.memory_bytes {
                    built.left_out.push((
                        name,
                        Removal::Memory {
                            device: o.device.clone(),
                        },
                    ));
                    continue;
                }
                copies.push(o.device.clone());
                built.jobs[i].arrangement.places[p] = Place::Copies(copies.clone());
            }
            // A count of copies goes with its device (J11).
            let counts = &mut built.jobs[i].arrangement.counts;
            counts.retain(|c| c.part != p || copies.contains(&c.device));
            if copies.is_empty() {
                built.jobs[i].arrangement.places[p] = Place::Waiting;
                if built.no_copy.is_none() {
                    built.no_copy = built
                        .left_out
                        .iter()
                        .rev()
                        .find(|(n, _)| n == &built.jobs[i].graph.parts[p].name)
                        .map(|(_, r)| r.clone())
                        .or(Some(Removal::NoDevice {
                            device: DeviceId {
                                member: String::new(),
                                index: 0,
                            },
                        }));
                }
            }
        }
        // A copy of a learner's source whose settled figure breaks the device rule is not placed
        // ([`Taking::late`]), and the candidate says why; one is left at least.
        for (p, d, removal) in self.late_copies(&built.jobs, i) {
            take_off(&mut built.jobs[i], p, &d);
            built
                .left_out
                .push((built.jobs[i].graph.parts[p].name.clone(), removal));
        }
    }

    /// Past the bound: each touched job in turn, highest priority first, each group on the
    /// eligible device with room that adds least to the busiest device's time; a job with a
    /// group or a replicable part that fits nowhere waits.
    fn greedy(&self, touched: &[usize]) -> Built {
        let mut order: Vec<usize> = touched.to_vec();
        order.sort_by(|&a, &b| {
            let (pa, pb) = (self.priority(&self.jobs[a]), self.priority(&self.jobs[b]));
            pb.total_cmp(&pa).then(a.cmp(&b))
        });
        let mut built = Built {
            jobs: self.jobs.clone(),
            moves: vec![Move::Wait; touched.len()],
            left_out: Vec::new(),
            no_copy: None,
            migrated: Vec::new(),
            raise_seconds: None,
        };
        for i in order {
            let k = touched.iter().position(|&t| t == i).expect("touched");
            let mut trial = Built {
                jobs: built.jobs.clone(),
                moves: Vec::new(),
                left_out: Vec::new(),
                no_copy: None,
                migrated: Vec::new(),
                raise_seconds: None,
            };
            // A part that holds state placed from waiting shares no device with another job's
            // part, as the candidates' removal holds ([`Removal::Stateful`]): neither it beside
            // another, nor another beside it. Its group is kept off a device another job's part is
            // on, and every group and copy of a job off a device such a part of another is placed
            // on in this run; a job's parts with no state, and a part that holds state placed
            // already, are not.
            let placing = |x: usize, p: usize| {
                self.jobs[x].state[p] && self.jobs[x].arrangement.places[p] == Place::Waiting
            };
            let on = |o: &Offer, j: &Live, p: usize| {
                devices_of(&j.arrangement.places[p]).contains(&&o.device)
            };
            let held: Vec<DeviceId> = (self.offers.iter())
                .filter(|o| {
                    (trial.jobs.iter().enumerate())
                        .any(|(x, j)| x != i && (0..j.state.len()).any(|p| on(o, j, p)))
                })
                .map(|o| o.device.clone())
                .collect();
            let apart: Vec<DeviceId> = (self.offers.iter())
                .filter(|o| {
                    (trial.jobs.iter().enumerate()).any(|(x, j)| {
                        x != i && (0..j.state.len()).any(|p| placing(x, p) && on(o, j, p))
                    })
                })
                .map(|o| o.device.clone())
                .collect();
            // A group with a part that holds state placed already stays on its device.
            let pinned = |group: &[usize]| {
                group
                    .iter()
                    .find_map(|&p| match &self.jobs[i].arrangement.places[p] {
                        Place::On(d) if self.jobs[i].state[p] => Some(d.clone()),
                        _ => None,
                    })
            };
            let mut devices = Vec::new();
            for group in trial.jobs[i].groups() {
                let mut best: Option<(usize, f64)> = None;
                let state = group.iter().any(|&p| placing(i, p));
                let pin = pinned(&group);
                for (d, o) in self.offers.iter().enumerate() {
                    let fits = !apart.contains(&o.device)
                        && !(state && held.contains(&o.device))
                        && pin.as_ref().is_none_or(|pin| pin == &o.device)
                        && group
                            .iter()
                            .all(|&p| self.eligibility(&trial.jobs[i], p, &o.device).is_none())
                        && memory_used(&trial.jobs, &o.device)
                            + group
                                .iter()
                                // A part there already, as a learner whose job's copies wait, is
                                // among what the device holds.
                                .filter(|&&p| {
                                    !devices_of(&trial.jobs[i].arrangement.places[p])
                                        .contains(&&o.device)
                                })
                                .map(|&p| trial.jobs[i].graph.parts[p].memory_bytes)
                                .sum::<u64>()
                            <= o.memory_bytes;
                    if !fits {
                        continue;
                    }
                    let mut with = trial.jobs.clone();
                    for &p in &group {
                        with[i].arrangement.places[p] = Place::On(o.device.clone());
                    }
                    let busiest = self.busiest(&with);
                    if best.is_none_or(|(_, b)| busiest < b) {
                        best = Some((d, busiest));
                    }
                }
                let Some((d, _)) = best else {
                    devices.clear();
                    break;
                };
                for &p in &group {
                    trial.jobs[i].arrangement.places[p] = Place::On(self.offers[d].device.clone());
                }
                devices.push(d);
            }
            if devices.len() != trial.jobs[i].groups().len() {
                continue;
            }
            self.place(&mut trial, i, &devices, &apart);
            if trial.no_copy.is_none()
                && self.stateful_removal(&trial, touched).is_none()
                && self.removal(&trial.jobs).is_none()
            {
                built.jobs = trial.jobs;
                built.left_out.extend(trial.left_out);
                built.moves[k] = Move::Fit;
            }
        }
        built
    }

    /// The busiest device's time per step over every placed part.
    fn busiest(&self, jobs: &[Live]) -> f64 {
        self.loads(jobs).values().copied().fold(0.0, f64::max)
    }

    fn offer(&self, d: &DeviceId) -> Option<&Offer> {
        self.offers.iter().find(|o| &o.device == d)
    }

    fn member(&self, d: &DeviceId) -> Option<&Member> {
        self.members.iter().find(|m| m.name == d.member)
    }

    /// The trust of a device's member, as the guard takes it: `outside` for a member the pool
    /// does not know.
    fn trust(&self, d: &DeviceId) -> Trust {
        self.member(d).map_or(Trust::Outside, |m| m.trust)
    }

    /// Whether the member of `d` carries `unit`: every unit, for a member that has not said, or
    /// that the pool does not know.
    fn carries(&self, d: &DeviceId, unit: &Unit) -> bool {
        self.member(d)
            .and_then(|m| m.units.as_ref())
            .is_none_or(|units| units.contains(unit))
    }

    /// The pool as it is, with an empty ledger: for a trial that is not kept.
    fn without_ledger(&self) -> Pool {
        Pool {
            members: self.members.clone(),
            offers: self.offers.clone(),
            jobs: self.jobs.clone(),
            ledger: Ledger::default(),
            now: self.now,
            held: self.held.clone(),
            unnamed_backend: self.unnamed_backend.clone(),
            holds: self.holds.clone(),
            measured: self.measured.clone(),
            alone: self.alone.clone(),
            offered: self.offered.clone(),
            turns: self.turns.clone(),
            beside: self.beside.clone(),
            tried: self.tried.clone(),
            ahead: self.ahead.clone(),
            placed: self.placed.clone(),
            freed: self.freed.clone(),
            unlisted: self.unlisted,
            kept: self.kept.clone(),
            losing: Vec::new(),
        }
    }

    /// A part kind's cost on a device: measured, or else estimated as the slowest any other
    /// device measured, or else one second, marked as an estimate either way. One an offer states
    /// is at most [`MOST_SECONDS`], and its band at most that many times it.
    fn cost(&self, offer: &Offer, unit: &Unit) -> Cost {
        if let Some(c) = offer.costs.iter().find(|c| &c.unit == unit) {
            return Cost {
                seconds_per_step: c.seconds_per_step.min(MOST_SECONDS),
                band: c.band.min(MOST_SECONDS),
                ..c.clone()
            };
        }
        let elsewhere = self
            .offers
            .iter()
            .flat_map(|o| o.costs.iter())
            .filter(|c| &c.unit == unit && !c.estimate)
            .map(|c| c.seconds_per_step.min(MOST_SECONDS))
            .fold(None, |m: Option<f64>, t| Some(m.map_or(t, |m| m.max(t))));
        Cost {
            unit: unit.clone(),
            seconds_per_step: elsewhere.unwrap_or(1.0),
            band: ESTIMATE_BAND,
            estimate: true,
        }
    }

    /// Why a part of a job may not go on a device, if it may not: no such device, the guard, the
    /// job's stamp, a pin, its tolerance class, or a dtype its edges carry.
    fn eligibility(&self, j: &Live, i: usize, d: &DeviceId) -> Option<Removal> {
        self.eligibility_at(j, i, d, j.keeps.parts[i])
    }

    /// [`Pool::eligibility`], the part taken as kept at `keep`.
    fn eligibility_at(&self, j: &Live, i: usize, d: &DeviceId, keep: Trust) -> Option<Removal> {
        let g = &j.graph;
        let part = &g.parts[i];
        let (name, device) = (part.name.clone(), d.clone());
        let Some(offer) = self.offer(d) else {
            return Some(Removal::NoDevice { device });
        };
        // A device whose member the pool does not know is trusted at the lowest level.
        let trust = self.trust(d);
        if keep > trust {
            return Some(Removal::Guard {
                part: name,
                device,
                keep,
                trust,
            });
        }
        if !self.carries(d, &part.unit) {
            return Some(Removal::Unit { part: name, device });
        }
        if let Some(allowed) = &j.stamp.devices
            && !allowed.contains(d)
        {
            return Some(Removal::Stamp {
                job: g.job.name.clone(),
                device,
            });
        }
        let pinned_elsewhere = match &part.pin {
            Some(Pin::Member(m)) => &d.member != m,
            Some(Pin::Backend(b)) => {
                &offer.backend != b || self.unnamed_backend.as_ref() == Some(d)
            }
            None => false,
        };
        if pinned_elsewhere {
            return Some(Removal::Pin { part: name, device });
        }
        if !offer.tolerances.contains(&part.tolerance) {
            return Some(Removal::Tolerance { part: name, device });
        }
        let dtypes_met = g
            .edges
            .iter()
            .filter(|e| e.from == part.name || e.to.as_deref() == Some(&part.name))
            .all(|e| e.dtype == Dtype::Bytes || offer.dtypes.contains(&e.dtype));
        if !dtypes_met {
            return Some(Removal::Dtype { part: name, device });
        }
        None
    }

    /// The first constraint the jobs' places break, if any: every part's eligibility first,
    /// then each device's memory, then each placed job's need.
    fn removal(&self, jobs: &[Live]) -> Option<Removal> {
        for j in jobs {
            for (i, place) in j.arrangement.places.iter().enumerate() {
                for d in devices_of(place) {
                    if let Some(r) = self.eligibility(j, i, d) {
                        return Some(r);
                    }
                }
            }
        }
        for o in &self.offers {
            if memory_used(jobs, &o.device) > o.memory_bytes {
                return Some(Removal::Memory {
                    device: o.device.clone(),
                });
            }
        }
        let rates = self.rates(jobs);
        // A job with a part that holds state placed, which runs below its need as the pool now is,
        // its costs having risen since it was placed or a place of a part with no state lost, is
        // not taken off for it, nor does every candidate fall for it: it was weighed against its
        // need when it was placed. A candidate may leave it as slow as it
        // is, and no slower; one at its need is kept at it.
        let below = |j: &Live| {
            let name = j.graph.job.name.as_str();
            // Running: a part of it that holds state is placed, so that taking it off would end it.
            let running = (self.jobs.iter()).any(|o| {
                o.graph.job.name == name && (0..o.state.len()).any(|p| state_placed(o, p))
            });
            running
                && j.graph.job.need.rate_per_second.is_some_and(|need| {
                    let now = self.rates(&self.jobs)[name].0;
                    now < need && rates[name].0 >= now
                })
        };
        for j in jobs {
            if let Some(need) = j.graph.job.need.rate_per_second
                && !j.waiting()
                && rates[j.graph.job.name.as_str()].0 < need
                && !below(j)
            {
                return Some(Removal::Need {
                    job: j.graph.job.name.clone(),
                });
            }
        }
        None
    }

    /// Each device's time per step, over every placed part of every job on it.
    fn loads(&self, jobs: &[Live]) -> BTreeMap<DeviceId, f64> {
        self.loads_by(jobs, None)
            .into_iter()
            .map(|(d, (load, _))| (d, load))
            .collect()
    }

    /// [`Pool::loads`], the costs of the parts of job `k` of `over` as its function gives them for
    /// a part and device from the cost stated or estimated, each with the widest band among the
    /// costs summed, and at least [`ESTIMATE_BAND`] where they are more than one job's or of more
    /// than one copy of a part (J11).
    fn loads_by(
        &self,
        jobs: &[Live],
        over: Option<(usize, &CostBy<'_>)>,
    ) -> BTreeMap<DeviceId, (f64, f64)> {
        let mut load: BTreeMap<DeviceId, (f64, f64)> = BTreeMap::new();
        let mut held: BTreeMap<DeviceId, BTreeSet<usize>> = BTreeMap::new();
        let mut copied: BTreeSet<&DeviceId> = BTreeSet::new();
        for (k, j) in jobs.iter().enumerate() {
            for (i, place) in j.arrangement.places.iter().enumerate() {
                for (d, c) in self.part_costs(j, k, i, place, over) {
                    let (seconds, band) = load.entry(d.clone()).or_insert((0.0, 0.0));
                    *seconds += c.seconds_per_step;
                    *band = band.max(c.band);
                    held.entry(d.clone()).or_default().insert(k);
                    if copies_on(j, i, d) > 1 {
                        copied.insert(d);
                    }
                }
            }
        }
        // Summed over the parts of more than one job, or over a part's copies, a device's time is
        // an estimate: a shared device is not what its costs add to.
        for (d, (_, band)) in &mut load {
            if copied.contains(d) || held.get(d).is_some_and(|jobs| jobs.len() > 1) {
                *band = band.max(ESTIMATE_BAND);
            }
        }
        load
    }

    /// The devices part `i` of job `jobs[k]`, placed at `place`, runs on, with its cost on each:
    /// every copy where its copies share the job's items, else its device or first copy alone.
    fn part_costs<'d>(
        &self,
        j: &Live,
        k: usize,
        i: usize,
        place: &'d Place,
        over: Option<(usize, &CostBy<'_>)>,
    ) -> Vec<(&'d DeviceId, Cost)> {
        let unit = &j.graph.parts[i].unit;
        runs_on(j, i, place)
            .into_iter()
            .filter_map(|d| {
                let stated = self.cost(self.offer(d)?, unit);
                Some(match over {
                    Some((over, cost)) if over == k => (d, cost(i, d, stated)),
                    _ => (d, stated),
                })
            })
            .collect()
    }

    /// Each placed job's rate in steps per second, with its band; a waiting job's is 0.
    fn rates<'a>(&self, jobs: &'a [Live]) -> BTreeMap<&'a str, (f64, f64)> {
        self.rates_by(jobs, None, &[], SHARE_STEPS)
    }

    /// [`Pool::rates`], with the costs of job `k` of `over` as in [`Pool::loads_by`], and on the
    /// devices `fresh` that job rated by those costs and the others' summed: figures measured
    /// beside other jobs there before do not stand for what it does there now; a share's figure
    /// taken once it has `least` steps ([`Pool::shared_seconds`]).
    /// Each device gives what runs on it a step each in turn, so a part runs one step in the
    /// device's load; copies that share the items run at the sum of their copies' rates; a job
    /// at its slowest part's rate. A job every part of which is in a `with` pair ([`serial`]) runs
    /// one item at a time, so it overlaps nothing: its seconds an item are the sum of each
    /// device's time an item of it, forward and back together, and its crossings twice, each
    /// edge's tensor back as its gradient.
    fn rates_by<'a>(
        &self,
        jobs: &'a [Live],
        over: Option<(usize, &CostBy<'_>)>,
        fresh: &[&DeviceId],
        least: u64,
    ) -> BTreeMap<&'a str, (f64, f64)> {
        let load = self.loads_by(jobs, over);
        jobs.iter()
            .enumerate()
            .map(|(k, j)| {
                let name = j.graph.job.name.as_str();
                if j.waiting() {
                    return (name, (0.0, 0.0));
                }
                // The widest band among the figures it is rated by: the costs summed in a device's
                // load, or the spread measured where that stands for the load.
                let mut band: f64 = 0.0;
                // Each device's time an item of the job, for a job with state, which runs one item
                // at a time and overlaps nothing.
                let mut seconds_on: BTreeMap<&DeviceId, f64> = BTreeMap::new();
                let mut rates: Vec<f64> = (j.arrangement.places.iter().enumerate())
                    .map(|(i, place)| {
                        self.part_costs(j, k, i, place, over)
                            .iter()
                            .map(|(d, _)| {
                                let (seconds, b) =
                                    self.device_seconds(jobs, k, d, (&load, over), (fresh, least));
                                band = band.max(b);
                                seconds_on.insert(*d, seconds);
                                if seconds > 0.0 { 1.0 / seconds } else { 0.0 }
                            })
                            .sum::<f64>()
                    })
                    .collect();
                let serial = serial(j);
                // A part whose results a learner takes, and the learner, are rated in the items it
                // takes (M-2): the copies' summed rate less what they stand still for in each of
                // its steps ([`Taking::made`]), and K times its steps a second. The lesser is K
                // over the version period ([`Taking::period`]).
                if !serial {
                    for t in self.takings(jobs, k, (&load, over), (fresh, least)) {
                        // A copy the device rule does not count adds nothing.
                        let counted = t.counted();
                        rates[t.source] = t.copies_rate(&|d| counted.contains(d));
                        rates[t.learner] = t.learner_rate();
                    }
                }
                let rate = rates.into_iter().fold(f64::INFINITY, f64::min);
                // A job with state runs an item through every device it holds in turn, forward and
                // back: its seconds an item are the sum of theirs.
                let rate = if serial {
                    let sum: f64 = seconds_on.values().sum();
                    if sum > 0.0 { 1.0 / sum } else { 0.0 }
                } else {
                    rate
                };
                // A divided chain's items spend the time of its edges that cross between members
                // besides its parts' steps; a job with state's cross again back, its gradients the
                // bytes of the tensors forward.
                let crossing = self.crossing_seconds(j, &j.arrangement.places)
                    * if serial { 2.0 } else { 1.0 };
                let rate = if crossing > 0.0 && rate > 0.0 && rate.is_finite() {
                    1.0 / (1.0 / rate + crossing)
                } else {
                    rate
                };
                let rate = if rate.is_finite() { rate } else { 0.0 };
                (name, (rate, band))
            })
            .collect()
    }

    /// The settled figure of unit `unit` on device `d`, if the pool has one: the mean of its
    /// settled steps there, of one copy, of any job, and with no part of another job on the device,
    /// once they number [`TRIAL_STEPS`]; the learner's steps are not among a copy's beside it.
    /// The device rule judges a copy by it ([`Taking::counted`]), and the rate model rates a
    /// learner and its copies at it; it is kept from the changes alone, wherever the part goes,
    /// so that a copy taken off for it is not placed again to be measured.
    fn settled(&self, d: &DeviceId, unit: &Unit) -> Option<f64> {
        let key = (d.clone(), unit.name.clone(), unit.version);
        (self.alone.get(&key))
            .filter(|t| t.count >= TRIAL_STEPS)
            .map(Tally::mean)
    }

    /// The takes of job `i` as the pool's jobs are placed now ([`Pool::takings`]).
    fn takings_now(&self, i: usize) -> Vec<Taking> {
        if !self.jobs[i].graph.edges.iter().any(|e| e.take.is_some()) {
            return Vec::new();
        }
        let load = self.loads_by(&self.jobs, None);
        self.takings(&self.jobs, i, (&load, None), (&[], SHARE_STEPS))
    }

    /// The copies of job `jobs[k]` the device rule takes off ([`Taking::late`]), each its part and
    /// device, as the job is placed in `jobs`.
    fn late_copies(&self, jobs: &[Live], k: usize) -> Vec<(usize, DeviceId, Removal)> {
        if !jobs[k].graph.edges.iter().any(|e| e.stale.is_some()) {
            return Vec::new();
        }
        let load = self.loads_by(jobs, None);
        (self
            .takings(jobs, k, (&load, None), (&[], SHARE_STEPS))
            .iter())
        .flat_map(|t| {
            let part = &jobs[k].graph.parts[t.source].name;
            (t.late(part).into_iter()).map(|(d, removal)| (t.source, d, removal))
        })
        .collect()
    }

    /// Whether a copy the device rule no longer counts is placed, settled figures having broken
    /// it: the loop's next run takes it off, recorded as late ([`mag_by::Removal::Late`]), as a
    /// coordinator's timer may run it for, as for a raise ([`Pool::raise_due`]). Or whether the
    /// rule would count a copy again on a device where it would have been late as the loop last
    /// ran: the next run weighs the device as one freed.
    pub fn late_due(&self) -> bool {
        (0..self.jobs.len()).any(|k| !self.late_now(k).is_empty())
            || !self.counted_again().is_empty()
    }

    /// What the device rule weighs of the copies of the job `name` as it is placed now, by their
    /// device: of those whose own figures are settled, once the learner's is. A report of a run
    /// sets it beside the results of each device that came too old. None of a job that is not
    /// placed, or whose learner states no staleness.
    pub fn aged(&self, name: &str) -> Vec<Aged> {
        let Some(k) = self.jobs.iter().position(|j| j.graph.job.name == name) else {
            return Vec::new();
        };
        (self.takings_now(k).iter())
            .flat_map(|t| t.aged(&self.jobs[k].graph.parts[t.source].name))
            .collect()
    }

    /// The late copies of job `k` as it is placed ([`Pool::late_copies`]) that have run past their
    /// runners' settled window there. A copy placed where the rule counts it is so not taken off
    /// before it has told [`TRIAL_STEPS`] settled steps, however the others' figures and the
    /// fetches' move meanwhile: one at the edge goes on and off once in as many of its items at
    /// most, and never by a tick alone, which changes no figure.
    fn late_now(&self, k: usize) -> Vec<(usize, DeviceId, Removal)> {
        let j = &self.jobs[k];
        (self.late_copies(&self.jobs, k).into_iter())
            .filter(|(p, d, _)| {
                (j.trace.get(&(*p, d.clone()))).is_some_and(|t| t.past(copies_on(j, *p, d)))
            })
            .collect()
    }

    /// Whether a copy of part `p` of job `k` would be late on `d`, put there beside those placed
    /// now: the answer the rule would give of it once there.
    fn late_there(&self, k: usize, p: usize, d: &DeviceId) -> bool {
        let mut jobs = self.jobs.clone();
        if let Place::Copies(on) = &mut jobs[k].arrangement.places[p] {
            on.push(d.clone());
            on.sort();
        }
        (self.late_copies(&jobs, k).iter()).any(|(q, e, _)| *q == p && e == d)
    }

    /// The devices without a copy of a part of job `k` whose results a learner takes where one
    /// would be late ([`Pool::late_there`]), each with the part.
    fn ruled_out(&self, k: usize) -> BTreeSet<(usize, DeviceId)> {
        let j = &self.jobs[k];
        let source = |p: usize| {
            let name = &j.graph.parts[p].name;
            (j.graph.edges.iter()).any(|e| e.stale.is_some() && &e.from == name)
        };
        (0..j.graph.parts.len())
            .filter(|&p| source(p))
            .flat_map(|p| self.offers.iter().map(move |o| (p, &o.device)))
            .filter(|&(p, d)| self.may_copy(j, p, d) && self.late_there(k, p, d))
            .map(|(p, d)| (p, d.clone()))
            .collect()
    }

    /// The devices ruled out as the loop last ran where the rule would count a copy now: the
    /// copies faster than it have left, or a figure has moved.
    fn counted_again(&self) -> BTreeSet<DeviceId> {
        (self.jobs.iter().enumerate())
            .flat_map(|(k, j)| j.ruled_out.iter().map(move |(p, d)| (k, j, *p, d)))
            .filter(|&(k, j, p, d)| self.may_copy(j, p, d) && !self.late_there(k, p, d))
            .map(|(_, _, _, d)| d.clone())
            .collect()
    }

    /// Takes off each running job's copies the device rule no longer counts, their figures
    /// settled ([`Taking::late`]), each through [`take_off`], before the loop runs. A part is left
    /// one at least. A device with more than one copy (J11) goes back to the count before instead
    /// ([`Pool::count_back`]), its items shorter there, and the rule is judged again as the job
    /// then is, until no copy is late. Each copy taken off, and each count gone back, with why
    /// ([`Removal::Late`]), for the run's record.
    fn take_off_late(&mut self) -> Vec<(String, Removal)> {
        let mut late = Vec::new();
        for k in 0..self.jobs.len() {
            loop {
                let found = self.late_now(k);
                if found.is_empty() {
                    break;
                }
                for (p, d, removal) in found {
                    match copies_on(&self.jobs[k], p, &d) {
                        0 | 1 => take_off(&mut self.jobs[k], p, &d),
                        _ => self.count_back(k, p, &d),
                    }
                    late.push((self.jobs[k].graph.parts[p].name.clone(), removal));
                }
            }
        }
        late
    }

    /// Sets the copies of part `p` of job `jobs[k]` on `d`, more than one, back to the count
    /// before (J11). As where a raise's trial sends it back ([`Pool::end_raise_trial`]), the count
    /// is tried there, measured as it is, and not raised to again.
    fn count_back(&mut self, k: usize, p: usize, d: &DeviceId) {
        self.judged_on(k, d);
        let now = copies_on(&self.jobs[k], p, d);
        let before = (RAISED.into_iter().rev()).find(|&n| n < now).unwrap_or(1);
        set_count(&mut self.jobs[k].arrangement, p, d, before);
    }

    /// The seconds an item of job `jobs[k]` takes on device `d` as the rate model has it, with its
    /// band: measured beside the same parts of other jobs, or at a count of copies the sum gives
    /// from one measured, what it was there ([`Pool::shared_seconds`], [`Pool::copies_summed`]),
    /// once it has `least` steps; else the device's load, `load` as [`Pool::loads_by`] gives it
    /// with the costs of `over`. On the devices `fresh`, for the job `over` gives costs of, its
    /// load alone.
    fn device_seconds(
        &self,
        jobs: &[Live],
        k: usize,
        d: &DeviceId,
        (load, over): Loaded<'_, '_>,
        (fresh, least): (&[&DeviceId], u64),
    ) -> (f64, f64) {
        let given = over.is_some_and(|(o, _)| o == k);
        let measured = match given && fresh.contains(&d) {
            true => None,
            false => (self.shared_seconds(jobs, k, d, least))
                .or_else(|| self.copies_summed(jobs, k, d, least)),
        };
        measured
            .map(|(seconds, band, _)| (seconds, band))
            .or_else(|| load.get(d).copied())
            .unwrap_or((0.0, 0.0))
    }

    /// Each learner's take of job `jobs[k]` as it is placed (M-2): for each edge with a `take`
    /// ([`mag_by::Edge::take`]) whose learner is placed and whose source is in copies, the
    /// learner's device and step, and each copy's item and its version's lag, from each device's
    /// seconds as the rate model has them ([`Pool::device_seconds`]), or the part's settled
    /// figure where the pool has one and no other job's part is on the device ([`Pool::settled`]).
    /// Of more copies than one there, or beside another job's part, that figure stands in the
    /// device's load for the cost stated until what they take there is measured, as on a trial.
    /// A device runs a step of each part on it in turn; the learner steps once a version, not
    /// every turn, so of its device's time it takes its own cost's share, the rest the copies'.
    /// Another job's part there takes its turns beside either: its share is in both's seconds,
    /// each part's as it was measured beside it, once it was ([`Pool::shared_tally`]).
    fn takings(
        &self,
        jobs: &[Live],
        k: usize,
        (load, over): Loaded<'_, '_>,
        (fresh, least): (&[&DeviceId], u64),
    ) -> Vec<Taking> {
        let j = &jobs[k];
        let g = &j.graph;
        let places = &j.arrangement.places;
        let mut out = Vec::new();
        if !g.edges.iter().any(|e| e.take.is_some()) {
            return out;
        }
        let index = |name: &str| g.parts.iter().position(|p| p.name == name);
        // The seconds a step of each copy of part `p` adds to its device's load, by the pool's
        // settled figure there, unless the pool has none or `over` gives a cost of its own; and
        // as `load` has them.
        let costs = |p: usize| {
            let unit = &g.parts[p].unit;
            (self.part_costs(j, k, p, &places[p], over).into_iter()).map(move |(d, c)| {
                let stated = self.offer(d).is_some_and(|o| self.cost(o, unit) == c);
                let settled = stated.then(|| self.settled(d, unit)).flatten();
                (d, settled.unwrap_or(c.seconds_per_step), c.seconds_per_step)
            })
        };
        let mut load = load.clone();
        for (d, cost, was) in (0..g.parts.len()).flat_map(costs) {
            load.entry(d.clone()).or_default().0 += cost - was;
        }
        let load = &load;
        let seconds = |d: &DeviceId| {
            self.device_seconds(jobs, k, d, (load, over), (fresh, least))
                .0
        };
        for e in &g.edges {
            let (Some(take), Some(source)) = (e.take, index(&e.from)) else {
                continue;
            };
            let Some(learner) = e.to.as_deref().and_then(index) else {
                continue;
            };
            let (Place::On(device), Place::Copies(on)) = (&places[learner], &places[source]) else {
                continue;
            };
            let Some(cost) = costs(learner).next().map(|(_, cost, _)| cost) else {
                continue;
            };
            let (whole, round) = (load.get(device).map_or(0.0, |l| l.0), seconds(device));
            // The learner's own share of its device's time, and that of other jobs' parts there.
            let of = |cost: f64| match whole > 0.0 {
                true => round * cost.clamp(0.0, whole) / whole,
                false => round,
            };
            // What its steps were measured to take beside another job's part, where that is what
            // its device's seconds are of: the rest of them is then the copy's.
            let given = over.is_some_and(|(o, _)| o == k);
            let told = (self.shared_seconds(jobs, k, device, least))
                .filter(|_| !(given && fresh.contains(&device)))
                .and_then(|_| {
                    let beside = (&own_on(j, device), &sharing_on(jobs, k, device));
                    self.shared_tally((j, learner), device, beside, least)
                })
                .map(Tally::mean);
            let learner_own = told.unwrap_or_else(|| of(cost));
            // A figure of the part alone on `d`, or, beside another job, whether what the two take
            // together there was measured.
            let alone = |p: usize, d: &DeviceId| match others_on(jobs, k, d) {
                true => Err(self.shared_seconds(jobs, k, d, least).is_some()),
                false => self.settled(d, &g.parts[p].unit).ok_or(false),
            };
            let (learner_seconds, learner_settled) = match (alone(learner, device), told) {
                (Ok(settled), _) => (settled, true),
                (_, Some(told)) => (told, true),
                _ if others_on(jobs, k, device) => {
                    let own: f64 = (0..g.parts.len())
                        .flat_map(costs)
                        .filter(|(d, ..)| *d == device)
                        .map(|(_, cost, _)| cost)
                        .sum();
                    (of(cost + whole - own), false)
                }
                _ => (learner_own, false),
            };
            // The bytes of a version of the source's blob the learner gives, through the
            // coordinator: the hop from the learner's member to it at that member's rate.
            let bytes = (g.edges.iter())
                .filter(|v| v.from == g.parts[learner].name)
                .find_map(|v| v.version_of.as_ref().filter(|of| of.part == e.from))
                .and_then(|of| g.parts[source].weights.get(of.blob))
                .map_or(0, |b| b.bytes) as f64;
            let hop = bytes / self.fetch_rate(&device.member).0;
            let source_costs = self.part_costs(j, k, source, &places[source], over);
            let copies = (on.iter())
                .map(|d| {
                    let count = copies_on(j, source, d);
                    let estimated = |(on, cost): &(&DeviceId, Cost)| *on == d && cost.estimate;
                    // The pool's figure is of one copy; that of more there is the count's own, once
                    // measured, which is then what the rate model has.
                    let settled = match count {
                        1 => alone(source, d),
                        _ => Err(self.shared_seconds(jobs, k, d, SHARE_STEPS).is_some()),
                    };
                    let learnt = if d == device { learner_own } else { 0.0 };
                    CopyOn {
                        device: d.clone(),
                        count: f64::from(count),
                        seconds: settled.unwrap_or(seconds(d) - learnt),
                        settled: settled.map_or_else(|measured| measured, |_| true),
                        guessed: settled == Err(false)
                            && self.settled(d, &g.parts[source].unit).is_none()
                            && source_costs.iter().any(estimated),
                        lag: if bytes > 0.0 {
                            bytes / self.fetch_rate(&d.member).0 + hop
                        } else {
                            0.0
                        },
                    }
                })
                .collect();
            out.push(Taking {
                source,
                learner,
                k: f64::from(take),
                stale: e.stale.map(f64::from),
                device: device.clone(),
                learner_seconds,
                learner_settled,
                copies,
            });
        }
        out
    }

    /// The seconds an item of job `jobs[k]` takes on device `d` beside the parts of other jobs
    /// that run there under `jobs`, with their band, as measured while those same parts stepped
    /// beside its own ([`Sharing`]): each of its parts' steps there past its runner's settled
    /// window under that set, their mean summed over its parts on the device, and their widest
    /// spread. A part whose step leaves its work queued for the next is timed as the member runs
    /// it, so the sum is the device's time an item as `Traced::after` gives it alone.
    ///
    /// A part's copies on `d` share it with each other (J11): where the job holds more than one
    /// copy of a part there, the set of other jobs' parts may be empty, and the seconds are a
    /// copy's, each copy running an item in them.
    ///
    /// None where no other job's part runs on `d` and the job holds one copy of each part there, or
    /// where a part of it there has fewer than `least` such steps of each of its copies there, told
    /// with the job's own parts on `d` as the candidate has them, their counts among them
    /// ([`Beside`]): the device's load, summed, stands for it.
    fn shared_seconds(
        &self,
        jobs: &[Live],
        k: usize,
        d: &DeviceId,
        least: u64,
    ) -> Option<(f64, f64, u64)> {
        let j = &jobs[k];
        let sharing = sharing_on(jobs, k, d);
        if sharing.is_empty() {
            return None;
        }
        let own = own_on(j, d);
        let (mut seconds, mut band, mut count) = (0.0, 0.0_f64, u64::MAX);
        let on = (j.arrangement.places.iter().enumerate())
            .filter(|(i, place)| runs_on(j, *i, place).contains(&d));
        for (p, _) in on {
            let tally = self.shared_tally((j, p), d, (&own, &sharing), least)?;
            seconds += tally.mean();
            band = band.max(tally.band());
            count = count.min(tally.count);
        }
        (seconds > 0.0).then_some((seconds, band, count))
    }

    /// The steps of part `p` of `j` on `d` while the parts `sharing` stepped beside its own,
    /// `own` ([`Beside`]), once each copy of it there has `least` of them, or that set was judged
    /// on a trial ([`Tried`]).
    fn shared_tally(
        &self,
        (j, p): (&Live, usize),
        d: &DeviceId,
        (own, sharing): (&BTreeSet<String>, &Sharing),
        least: u64,
    ) -> Option<&Tally> {
        let key = (
            d.clone(),
            j.graph.job.name.clone(),
            j.graph.parts[p].name.clone(),
            own.clone(),
        );
        let tally = self.beside.get(&key)?.get(sharing)?;
        let tried = self.tried.get(&key).is_some_and(|by| by.contains(sharing));
        // `least` steps of each copy there: its copies' steps are kept together.
        let least = least.max(1) * u64::from(copies_on(j, p, d));
        (tally.count >= if tried { 1 } else { least }).then_some(tally)
    }

    /// The seconds of an item of a copy of job `jobs[k]`'s one part on `d`, alone there, at a count
    /// of copies not measured, that the sum gives from a count of more than one measured there
    /// alone, with `least` steps of each copy (the one with the most steps): k copies take k turns
    /// of the device a round, so each copy's item takes the seconds measured times the ratio of the
    /// counts, and they run what the count measured ran, with [`ESTIMATE_BAND`]. One copy alone is
    /// priced at its cost, as any part alone is, so a raise from one is not priced from it.
    fn copies_summed(
        &self,
        jobs: &[Live],
        k: usize,
        d: &DeviceId,
        least: u64,
    ) -> Option<(f64, f64, u64)> {
        let j = &jobs[k];
        if others_on(jobs, k, d) {
            return None;
        }
        let parts: Vec<usize> = (j.arrangement.places.iter().enumerate())
            .filter(|(i, place)| runs_on(j, *i, place).contains(&d))
            .map(|(i, _)| i)
            .collect();
        let [p] = parts[..] else { return None };
        let now = copies_on(j, p, d);
        let name = &j.graph.parts[p].name;
        // Alone, m copies share the device with each other only.
        let by = |m: u32| {
            let own = BTreeSet::from([format!("{name}×{m}")]);
            let copies = Sharing::from([(j.graph.job.name.clone(), format!("{name}×{m}"))]);
            let key = (d.clone(), j.graph.job.name.clone(), name.clone(), own);
            (self.beside.get(&key)?.get(&copies))
                .filter(|t| t.count >= least.max(1) * u64::from(m) && t.mean() > 0.0)
                .map(|t| (m, t))
        };
        let (m, tally) = (RAISED.into_iter())
            .filter(|&m| now > 1 && m != now)
            .filter_map(by)
            .max_by_key(|(_, t)| t.count)?;
        let seconds = tally.mean() * f64::from(now) / f64::from(m);
        Some((seconds, tally.band().max(ESTIMATE_BAND), tally.count))
    }

    /// Marks the sets job `jobs[k]`'s parts on `d` are beside under `jobs` as a share's trial,
    /// or a raise's, judged on them ([`Tried`]).
    fn judged_on(&mut self, k: usize, d: &DeviceId) {
        let j = &self.jobs[k];
        let sharing = sharing_on(&self.jobs, k, d);
        if sharing.is_empty() {
            return;
        }
        let own = own_on(j, d);
        for part in parts_on(j, d) {
            let key = (
                d.clone(),
                j.graph.job.name.clone(),
                part.clone(),
                own.clone(),
            );
            self.tried.entry(key).or_default().insert(sharing.clone());
        }
    }

    /// Under `jobs`, each job with parts on a device that parts of another job run on too, and
    /// the figure the rate model took for its parts there ([`Candidate::shares`]): in the order of
    /// the devices, then of the jobs' names.
    fn shares(&self, jobs: &[Live]) -> Vec<Share> {
        let mut on: BTreeMap<&DeviceId, BTreeMap<&str, usize>> = BTreeMap::new();
        for (k, j) in jobs.iter().enumerate() {
            for (i, place) in j.arrangement.places.iter().enumerate() {
                for (d, _) in self.part_costs(j, k, i, place, None) {
                    on.entry(d)
                        .or_default()
                        .insert(j.graph.job.name.as_str(), k);
                }
            }
        }
        let load = self.loads_by(jobs, None);
        let mut shares = Vec::new();
        for (d, here) in on.into_iter().filter(|(_, here)| here.len() > 1) {
            for (job, k) in here {
                let (figure, (seconds, band)) = match self.shared_seconds(jobs, k, d, SHARE_STEPS) {
                    Some((seconds, band, _)) => (Figure::Measured, (seconds, band)),
                    None => (Figure::Summed, load[d]),
                };
                shares.push(Share {
                    job: job.into(),
                    device: d.clone(),
                    figure,
                    seconds,
                    band,
                });
            }
        }
        shares
    }

    fn priority(&self, j: &Live) -> f64 {
        j.priority() as f64 * (1.0 + j.waited / AGING_SECONDS)
    }

    /// The candidate's score and its band: the sum over jobs of priority times rate, each rate
    /// over the job's best alone.
    fn score(&self, jobs: &[Live]) -> (f64, f64) {
        let (score, band, _) = self.score_moved(jobs, &[]);
        (score, band)
    }

    /// [`Pool::score`], each job in `moved` at its rate over what it has left: its items left
    /// over the seconds it stops and the seconds they take at its rate under the candidate. With
    /// it, each placed job's rate and band as the rate model gave them to it, before a move's
    /// stop is charged: what the candidate promises ([`mag_by::Candidate::rates`]).
    fn score_moved(&self, jobs: &[Live], moved: &[Moved]) -> (f64, f64, Vec<mag_by::Predicted>) {
        let rates = self.rates(jobs);
        let mut score = 0.0;
        let mut band: f64 = 0.0;
        let mut promised = Vec::new();
        for j in jobs {
            let name = j.graph.job.name.as_str();
            let (mut rate, b) = rates[name];
            if !j.waiting() {
                promised.push(mag_by::Predicted {
                    job: name.into(),
                    rate,
                    band: b,
                });
            }
            if let Some(m) = moved.iter().find(|m| m.job == name) {
                rate = if j.items_left().is_none() {
                    // With no end there are no seconds saved: its rate under the candidate,
                    // charged its stop as a share of the aging time. The charge only orders
                    // candidates.
                    m.rate * (1.0 - m.stop_seconds / AGING_SECONDS)
                } else {
                    let left = m.items_left as f64;
                    left / (m.stop_seconds + left / m.rate)
                };
            }
            if j.best_alone > 0.0 {
                score += self.priority(j) * rate / j.best_alone;
            }
            band = band.max(b);
        }
        (score, band, promised)
    }

    /// The job's best rate alone on the pool as it now is, among the arrangements a run would list
    /// for it alone: every one where its placements on the devices each group may go on are within
    /// [`EXHAUSTIVE`], the greedy one past it.
    /// Where `j`'s chains are divided, as [`Live::cuts`] holds it: a chain some device in the
    /// pool holds whole, its memory and every part eligible there, is not; one no device does is
    /// divided fastest filled first. The devices every part of the chain may go on are taken in
    /// order of the chain's stated or estimated seconds a step there, all its parts summed, the
    /// fastest first, the pool's order among equals; each is given the chain's next parts, in
    /// order, while their memory fits in what it offers, and a group ends where the next part
    /// does not fit. A chain whose parts outrun those devices, or one of whose parts fits on none,
    /// is not divided: it waits, as before, kept off every device ([`Removal::Alone`]).
    ///
    /// This divides by what each device offers whole, not what it has free beside other jobs, and
    /// builds one division; the candidates place its groups as any groups are placed, a group on
    /// any device that holds it, so two may share a device, and the score, with the time of each
    /// edge that crosses between members ([`Pool::crossing_seconds`]), chooses among them.
    fn division(&self, j: &Live) -> BTreeMap<usize, Vec<usize>> {
        let g = &j.graph;
        let mut cuts = BTreeMap::new();
        for c in 0..g.chains.len() {
            // A device holds the chain whole only if it may take its back parts too, which go
            // where their forward parts go.
            let parts = with_backs(g, &chain_parts(g, c));
            let whole =
                (self.offers.iter()).any(|o| self.group_kept_off(j, &parts, &o.device).is_empty());
            if whole {
                continue;
            }
            if let Some((at, _)) = self.divide(j, c, |_| true) {
                cuts.insert(c, at);
            }
        }
        cuts
    }

    /// Chain `c` of `j` divided fastest filled first, as [`Pool::division`] divides it, over the
    /// devices, by their index among the offers, that `on` allows: where each group after the
    /// first begins, and each group's device, by its index, each group on one of its own. None
    /// where the chain's parts outrun those devices, or one of its parts fits on none.
    fn divide(
        &self,
        j: &Live,
        c: usize,
        on: impl Fn(usize) -> bool,
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let g = &j.graph;
        let parts = chain_parts(g, c);
        // A device takes a forward part's back part with it: it must be eligible for both, and
        // is ranked by both their costs. A back part needs no memory.
        let paired = with_backs(g, &parts);
        let mut devices: Vec<(f64, usize)> = (self.offers.iter().enumerate())
            .filter(|&(d, o)| {
                on(d) && (paired.iter()).all(|&p| self.eligibility(j, p, &o.device).is_none())
            })
            .map(|(d, o)| {
                let seconds = (paired.iter())
                    .map(|&p| self.cost(o, &g.parts[p].unit).seconds_per_step)
                    .sum::<f64>();
                (seconds, d)
            })
            .collect();
        devices.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut at, mut on_devices) = (Vec::new(), Vec::new());
        let mut next = 0;
        for (_, d) in devices {
            if next == parts.len() {
                break;
            }
            let room = self.offers[d].memory_bytes;
            let (begin, mut used) = (next, 0u64);
            while next < parts.len() && used + g.parts[parts[next]].memory_bytes <= room {
                used += g.parts[parts[next]].memory_bytes;
                next += 1;
            }
            if next > begin {
                if begin > 0 {
                    at.push(begin);
                }
                on_devices.push(d);
            }
        }
        (next == parts.len()).then_some((at, on_devices))
    }

    /// The seconds an item of `j`, placed at `places`, spends on the edges between two parts of
    /// one chain that cross between members, the edges a division makes: each timed as J6 times
    /// an edge ([`crossings`]), its bytes at the rate the member taking them fetches at, as it
    /// stated it or as [`FETCH_BYTES_PER_SECOND`] stands in, and [`CROSSING_SECONDS`]; summed, as
    /// an item crosses each in turn. 0 where none crosses. Every other edge is timed only where a
    /// move changes it, as before: the rate model times none.
    fn crossing_seconds(&self, j: &Live, places: &[Place]) -> f64 {
        self.chain_crossings(j, places).0
    }

    /// [`Pool::crossing_seconds`], with the members that take those edges.
    fn chain_crossings<'a>(&self, j: &Live, places: &'a [Place]) -> (f64, BTreeSet<&'a str>) {
        let g = &j.graph;
        let on = |p: usize| devices_of(&places[p]).first().map(|d| d.member.as_str());
        let mut takers = BTreeSet::new();
        let seconds = (g.edges.iter())
            .filter_map(|e| {
                let (a, b) = chained(j, e)?;
                let (from, to) = (on(a)?, on(b)?);
                (from != to).then(|| {
                    takers.insert(to);
                    e.bytes as f64 / self.fetch_rate(to).0 + CROSSING_SECONDS
                })
            })
            .fold(0.0, |a, b| a + b);
        (seconds, takers)
    }

    fn best_alone(&self, job: &Live) -> f64 {
        let mut alone = Pool {
            members: self.members.clone(),
            offers: self.offers.clone(),
            jobs: vec![job.clone()],
            ledger: Ledger::default(),
            now: 0.0,
            held: BTreeMap::new(),
            unnamed_backend: None,
            holds: BTreeMap::new(),
            measured: BTreeMap::new(),
            alone: BTreeMap::new(),
            offered: BTreeMap::new(),
            turns: BTreeMap::new(),
            beside: BTreeMap::new(),
            tried: BTreeMap::new(),
            ahead: BTreeMap::new(),
            placed: BTreeMap::new(),
            freed: BTreeSet::new(),
            unlisted: false,
            kept: BTreeMap::new(),
            losing: Vec::new(),
        };
        let a = &mut alone.jobs[0].arrangement;
        a.places.iter_mut().for_each(|p| *p = Place::Waiting);
        a.counts.clear();
        alone.jobs[0].cuts = alone.division(&alone.jobs[0]);
        let lists = vec![alone.group_devices(&alone.jobs[0])];
        let built = if placements(&lists[0]) > EXHAUSTIVE as f64 {
            vec![alone.greedy(&[0])]
        } else {
            alone.every_candidate(&[0], &lists, &[], true)
        };
        let name = job.graph.job.name.as_str();
        built
            .into_iter()
            .filter(|b| !b.jobs[0].waiting() && b.no_copy.is_none())
            .filter(|b| matches!(alone.removal(&b.jobs), None | Some(Removal::Need { .. })))
            .map(|b| alone.rates(&b.jobs)[name].0)
            .fold(0.0, f64::max)
    }
}

/// Whether part `p` of `graph` is placed as copies: replicable, and its copies would share the
/// job's items ([`mag_by::Graph::shares_items`]). A replicable part that cannot share is placed as
/// an atomic part is, on one device.
fn copied(graph: &Graph, p: usize) -> bool {
    graph.parts[p].mark == Mark::Replicable && graph.shares_items(p)
}

/// A part's cost on a device, by its index and the device, from the cost stated or estimated.
type CostBy<'a> = dyn Fn(usize, &DeviceId, Cost) -> Cost + 'a;

/// What the rate model rates the jobs on: each device's load ([`Pool::loads_by`]), with the
/// costs of one job, by its index, given by a function where it is so rated.
type Loaded<'a, 'c> = (
    &'a BTreeMap<DeviceId, (f64, f64)>,
    Option<(usize, &'a CostBy<'c>)>,
);

/// The members a place's devices are of.
fn members_of(place: &Place) -> BTreeSet<&str> {
    devices_of(place)
        .into_iter()
        .map(|d| d.member.as_str())
        .collect()
}

/// The seconds an item of job `j` spends on the edges between its parts that begin to cross from
/// one member to another with its parts at `places`, and on those that cross now and would stop,
/// and the members that take those edges' tensors: each edge's bytes at the `rate` of the member
/// its tensors go to, where it crosses, and [`CROSSING_SECONDS`]. Only the edges that change: the
/// rate model times no edge.
fn crossings<'a>(
    j: &'a Live,
    places: &'a [Place],
    rate: &dyn Fn(&str) -> f64,
) -> (f64, f64, BTreeSet<&'a str>) {
    // An edge within a chain is in the rate model already ([`Pool::crossing_seconds`]).
    let chained = |e: &mag_by::Edge| chained(j, e).is_some();
    let index = |name: &str| j.graph.parts.iter().position(|p| p.name == name);
    let local = |places: &[Place], a: usize, b: usize| {
        let (ma, mb) = (members_of(&places[a]), members_of(&places[b]));
        ma.len() == 1 && ma == mb
    };
    let (mut begins, mut stops, mut takers) = (0.0, 0.0, BTreeSet::new());
    let mut crossing = |places: &'a [Place], b: usize, bytes: u64| {
        let to = members_of(&places[b]);
        // Since loop 9 `to` holds at most one member: only a part whose copies share the items is
        // placed as copies, and no edge from another part goes into one. The slowest of several
        // is kept for a place that would hold more. A part waiting takes on no member: the
        // estimate.
        let slowest = (to.iter())
            .map(|m| rate(m))
            .reduce(f64::min)
            .unwrap_or(FETCH_BYTES_PER_SECOND);
        takers.extend(to);
        bytes as f64 / slowest + CROSSING_SECONDS
    };
    for e in j.graph.edges.iter().filter(|e| !chained(e)) {
        let (Some(a), Some(b)) = (index(&e.from), e.to.as_deref().and_then(index)) else {
            continue;
        };
        match (local(&j.arrangement.places, a, b), local(places, a, b)) {
            (true, false) => begins += crossing(places, b, e.bytes),
            (false, true) => stops += crossing(&j.arrangement.places, b, e.bytes),
            _ => {}
        }
    }
    (begins, stops, takers)
}

/// The parts at the ends of edge `e` of `j`, by index, where both are parts of one chain of its
/// graph.
fn chained(j: &Live, e: &mag_by::Edge) -> Option<(usize, usize)> {
    let g = &j.graph;
    let to = e.to.as_deref()?;
    g.chains
        .iter()
        .any(|c| c.parts.iter().any(|p| p == &e.from) && c.parts.iter().any(|p| p == to))
        .then_some(())?;
    let index = |name: &str| g.parts.iter().position(|p| p.name == name);
    Some((index(&e.from)?, index(to)?))
}

/// The kind of device that takes the parts `set` of job `j` together: see [`Pool::wants`].
fn kind_for(j: &Live, set: &[usize]) -> DeviceKind {
    let parts = &j.graph.parts;
    let backend = set.iter().find_map(|&p| match &parts[p].pin {
        Some(Pin::Backend(b)) => Some(*b),
        _ => None,
    });
    let trust = set
        .iter()
        .map(|&p| j.keeps.parts[p])
        .max()
        .filter(|&t| t > Trust::Outside);
    let mut tolerances: Vec<_> = set.iter().map(|&p| parts[p].tolerance).collect();
    tolerances.sort_by_key(|&t| t as u8);
    tolerances.dedup();
    let names: Vec<&str> = set.iter().map(|&p| parts[p].name.as_str()).collect();
    let mut dtypes: Vec<Dtype> = j
        .graph
        .edges
        .iter()
        .filter(|e| {
            names.contains(&e.from.as_str()) || e.to.as_deref().is_some_and(|t| names.contains(&t))
        })
        .map(|e| e.dtype)
        .filter(|&d| d != Dtype::Bytes)
        .collect();
    dtypes.sort_by_key(|&d| d as u8);
    dtypes.dedup();
    DeviceKind {
        backend,
        memory_bytes: Some(set.iter().map(|&p| parts[p].memory_bytes).sum()),
        trust,
        tolerances,
        dtypes,
    }
}

/// A kind's place in the order: its memory, trust, backend, tolerance classes and dtypes.
type KindKey = (Option<u64>, Option<Trust>, Option<u8>, Vec<u8>, Vec<u8>);

/// The order kinds are tried in, so that of equal gains the smaller wins: see [`Pool::wants`].
fn kind_order(k: &DeviceKind) -> KindKey {
    (
        k.memory_bytes,
        k.trust,
        k.backend.map(|b| b as u8),
        k.tolerances.iter().map(|&t| t as u8).collect(),
        k.dtypes.iter().map(|&d| d as u8).collect(),
    )
}

/// Whether a spread of running job `j` may add a copy of its part `p`: any part in copies for a
/// job with an end; for one with no end (loop 11), only a part whose copies share the items
/// ([`Graph::shares`]), since a part in copies that do not share runs on its first copy alone.
/// The devices part `i` of `j`, placed at `place`, runs on: every copy where its copies share the
/// job's items, else its device or first copy alone.
fn runs_on<'d>(j: &Live, i: usize, place: &'d Place) -> Vec<&'d DeviceId> {
    let mut on = devices_of(place);
    if !j.graph.shares(i, place) {
        on.truncate(1);
        return on;
    }
    (on.into_iter())
        .flat_map(|d| std::iter::repeat_n(d, copies_on(j, i, d) as usize))
        .collect()
}

/// How many copies of part `i` of `j` its arrangement counts on `d`: one where it says none
/// ([`Arrangement::counts`]).
fn copies_on(j: &Live, i: usize, d: &DeviceId) -> u32 {
    copies_counted(&j.arrangement.counts, i, d)
}

/// How many copies of part `p` on `d` the counts `counts` say: one where they say none.
fn copies_counted(counts: &[CopyCount], p: usize, d: &DeviceId) -> u32 {
    (counts.iter())
        .find(|c| c.part == p && &c.device == d)
        .map_or(1, |c| c.copies)
}

/// The copies counts `after` raised from `before` (J11): each part with the device it holds
/// more copies on than `before` said.
fn raised(before: &[CopyCount], after: &[CopyCount]) -> Vec<(usize, DeviceId)> {
    (after.iter())
        .filter(|c| c.copies > copies_counted(before, c.part, &c.device))
        .map(|c| (c.part, c.device.clone()))
        .collect()
}

/// Sets the count of part `part`'s copies on `d` in `a` to `copies`: written only above one.
fn set_count(a: &mut Arrangement, part: usize, d: &DeviceId, copies: u32) {
    a.counts.retain(|c| !(c.part == part && &c.device == d));
    if copies > 1 {
        a.counts.push(CopyCount {
            part,
            device: d.clone(),
            copies,
        });
        a.counts.sort();
    }
}

fn spreadable(j: &Live, p: usize) -> bool {
    j.items_left().is_some() || j.graph.shares(p, &j.arrangement.places[p])
}

/// How moving running job `j` to `places` changes it: only copies taken off is a squeeze, with
/// the copies it takes; only copies added, a spread; a group moved, a migration.
fn how(j: &Live, places: &[Place]) -> Move {
    let was = &j.arrangement.places;
    if !j.waiting() && places.iter().all(|p| *p == Place::Waiting) {
        return Move::Stop;
    }
    let taken: Option<Vec<(String, DeviceId)>> = (was.iter().zip(places))
        .enumerate()
        .map(|(p, (was, will))| match (was, will) {
            (Place::Copies(a), Place::Copies(b)) if b.iter().all(|d| a.contains(d)) => Some(
                (a.iter().filter(|d| !b.contains(d)))
                    .map(|d| (j.graph.parts[p].name.clone(), d.clone()))
                    .collect::<Vec<_>>(),
            ),
            _ if was == will => Some(Vec::new()),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(|v| v.into_iter().flatten().collect());
    let regrouped = (was.iter().zip(places))
        .any(|(was, will)| was != will && !matches!(will, Place::Copies(_)));
    // A job with no end divided again among devices (M-6): onto fewer, a squeeze, with the parts
    // taken off the devices it leaves; onto more, a spread.
    let on_only = (was.iter().zip(places))
        .all(|(was, will)| was == will || matches!((was, will), (Place::On(_), Place::On(_))));
    if taken.is_none() && regrouped && on_only && j.items_left().is_none() {
        let before: BTreeSet<&DeviceId> = was.iter().flat_map(devices_of).collect();
        let after: BTreeSet<&DeviceId> = places.iter().flat_map(devices_of).collect();
        if after.is_subset(&before) && after != before {
            let taken = (was.iter().enumerate())
                .flat_map(|(p, place)| devices_of(place).into_iter().map(move |d| (p, d)))
                .filter(|(_, d)| !after.contains(d))
                .map(|(p, d)| (j.graph.parts[p].name.clone(), d.clone()))
                .collect();
            return Move::Squeeze { taken };
        }
        if before.is_subset(&after) && after != before {
            return Move::Spread;
        }
    }
    match taken {
        Some(taken) => Move::Squeeze { taken },
        None if regrouped => Move::Migrate,
        None => Move::Spread,
    }
}

/// A candidate as the record lists it, with the jobs it moves and their rates and bands as
/// predicted.
type Listed = (Candidate, Vec<usize>, Vec<(f64, f64)>, Option<f64>);

/// When the floor of a job placed by `chosen`, a candidate with a stop chosen at `at`, ends: `at`
/// plus the longer of [`AGING_SECONDS`] and [`STOP_FLOOR_TIMES`] the summed `stop_seconds` of the
/// jobs it stops. Each figure is in the record, so the floor is too.
fn floor_ends(at: f64, chosen: &Candidate) -> f64 {
    let cost: f64 = (chosen.moved.iter())
        .filter(|m| {
            (chosen.arrangements.iter().zip(&chosen.moves))
                .any(|(a, how)| a.job == m.job && *how == Move::Stop)
        })
        .map(|m| m.stop_seconds)
        .fold(0.0, |a, b| a + b);
    at + AGING_SECONDS.max(STOP_FLOOR_TIMES * cost)
}

/// Whether each device a squeeze in `built` takes has a part of one of the `starved` jobs placed
/// on it: a squeeze that leaves the job it is for waiting, or takes a device that job does not
/// use, is not listed.
fn squeezes_used(built: &Built, starved: &[usize]) -> bool {
    built.migrated.iter().all(|(_, m)| match m {
        Move::Squeeze { taken } => taken.iter().all(|(_, d)| {
            starved.iter().any(|&k| {
                (built.jobs[k].arrangement.places.iter()).any(|p| devices_of(p).contains(&d))
            })
        }),
        _ => true,
    })
}

/// Sets `j`'s places to `places` and, for a job with no end, where they move a part of a chain
/// from one device to another, its cuts to where the chain's device changes: a chain divided
/// again by a squeeze or a spread back puts each group on a device of its own
/// ([`Pool::divide`]), so its places say its cuts, and a replay, which takes the places from the
/// record, finds the same. A chain its places put on one device has no cuts: it is whole there,
/// and is not spread back ([`Pool::chain_spreads`] spreads only a divided chain).
fn redivide(j: &mut Live, places: &[Place]) {
    let g = &j.graph;
    // A job with an end moves its groups whole (J6), its cuts as they were.
    let chains = if j.items_left().is_none() {
        g.chains.len()
    } else {
        0
    };
    for c in 0..chains {
        let parts = chain_parts(g, c);
        let moved = parts.iter().any(|&p| {
            matches!((&j.arrangement.places[p], &places[p]),
                (Place::On(a), Place::On(b)) if a != b)
        });
        if !moved {
            continue;
        }
        let on: Vec<&DeviceId> = parts.iter().flat_map(|&p| devices_of(&places[p])).collect();
        let at: Vec<usize> = (1..on.len()).filter(|&k| on[k] != on[k - 1]).collect();
        if at.is_empty() {
            j.cuts.remove(&c);
        } else {
            j.cuts.insert(c, at);
        }
    }
    j.arrangement.places = places.to_vec();
    // A count stands while its device holds the part's copies.
    j.arrangement.counts.retain(
        |c| matches!(places.get(c.part), Some(Place::Copies(on)) if on.contains(&c.device)),
    );
}

/// The parts of chain `c` of `g`, by their index among its parts, in the chain's order.
fn chain_parts(g: &Graph, c: usize) -> Vec<usize> {
    (g.chains[c].parts.iter())
        .filter_map(|n| g.parts.iter().position(|p| &p.name == n))
        .collect()
}

/// The devices a place uses.
fn devices_of(place: &Place) -> Vec<&DeviceId> {
    match place {
        Place::Waiting => Vec::new(),
        Place::On(d) => vec![d],
        Place::Copies(ds) => ds.iter().collect(),
    }
}

/// The ways a replicable part's copies may leave out the devices in `contended`: none, each one
/// alone, and, for two or more, all of them at once.
fn leave_outs(contended: &[DeviceId]) -> Vec<Vec<DeviceId>> {
    let mut ways = vec![Vec::new()];
    ways.extend(contended.iter().map(|d| vec![d.clone()]));
    if contended.len() >= 2 {
        ways.push(contended.to_vec());
    }
    ways
}

/// The back parts of part `p` of `g`: each part whose `with` names it ([`mag_by::Part::with`]).
fn backs_of<'g>(g: &'g Graph, p: usize) -> impl Iterator<Item = usize> + 'g {
    let name = &g.parts[p].name;
    (g.parts.iter().enumerate())
        .filter_map(move |(b, part)| (part.with.as_ref() == Some(name)).then_some(b))
}

/// `parts` of `g`, each followed by its back parts ([`backs_of`]).
fn with_backs(g: &Graph, parts: &[usize]) -> Vec<usize> {
    (parts.iter())
        .flat_map(|&p| std::iter::once(p).chain(backs_of(g, p)))
        .collect()
}

/// Whether a job of graph `g` has state: a part of it holds state ([`Graph::holds_state`]), both
/// parts of a `with` pair (M-6.4) or a learner that takes a replicable part's results (M-2). What
/// is the job's and not a part's is so for such a job whole: it is submitted with its items, as
/// no service, so that it has an end, where its state is written. Every other rule of a job with
/// state holds for the places of the parts that hold it ([`Live::state`]).
fn has_state(g: &Graph) -> bool {
    (0..g.parts.len()).any(|p| g.holds_state(p))
}

/// Whether part `p` of `j` holds state and is placed: its state is on its device, and is not
/// moved.
fn state_placed(j: &Live, p: usize) -> bool {
    j.state[p] && j.arrangement.places[p] != Place::Waiting
}

/// Whether a part of `j` that holds state is placed on device `d`.
fn state_on(j: &Live, d: &DeviceId) -> bool {
    (j.arrangement.places.iter().enumerate())
        .any(|(p, place)| j.state[p] && devices_of(place).contains(&d))
}

/// The part job `j` with state fails at where it loses the places of the parts `lost` says, if
/// it ends for them: none unless one of them holds state, whose state goes with its place. The
/// part named is the first of them placed on one device, as M-6.4 named the first of its places
/// lost, a part that holds state among them; a copy of a part, which runs on elsewhere, is not.
fn failed_at(j: &Live, lost: impl Fn(usize) -> bool) -> Option<usize> {
    let n = j.arrangement.places.len();
    (0..n).any(|p| j.state[p] && lost(p)).then(|| {
        (0..n)
            .find(|&p| lost(p) && matches!(j.arrangement.places[p], Place::On(_)))
            .expect("a part that holds state is placed on one device")
    })
}

/// Takes part `p` of `j` off device `d`, its other places as they are: a copy there, the part
/// keeping its copies elsewhere, or its place there, the part to wait, as it does where its last
/// copy goes. The count of its copies there goes with it (J11). For a part with no state of a job
/// with state, whose parts that hold state are not moved: a waiting part is placed again around
/// them ([`Pool::group_devices`]).
fn take_off(j: &mut Live, p: usize, d: &DeviceId) {
    let a = &mut j.arrangement;
    a.places[p] = match std::mem::replace(&mut a.places[p], Place::Waiting) {
        Place::Copies(on) => {
            let on: Vec<DeviceId> = on.into_iter().filter(|e| e != d).collect();
            match on.is_empty() {
                true => Place::Waiting,
                false => Place::Copies(on),
            }
        }
        Place::On(e) if &e != d => Place::On(e),
        _ => Place::Waiting,
    };
    match a.places[p] {
        Place::Waiting => a.counts.retain(|c| c.part != p),
        _ => a.counts.retain(|c| !(c.part == p && &c.device == d)),
    }
}

/// Whether job `j` runs one item at a time, priced as serial: every part of it is in a `with`
/// pair, a back part ([`mag_by::Part::with`]) or the forward part one names, so that each item
/// runs forward through every pair and back and its stages overlap nothing (M-6.4). A job whose
/// state is a learner's (M-2) is not: its copies run their items at once, and it is rated as any
/// job is, at its slowest part's rate ([`Pool::rates_by`]).
fn serial(j: &Live) -> bool {
    let g = &j.graph;
    let paired = |p: &mag_by::Part| {
        p.with.is_some() || (g.parts.iter()).any(|b| b.with.as_deref() == Some(p.name.as_str()))
    };
    !g.parts.is_empty() && g.parts.iter().all(paired)
}

/// The memory the placed parts of `jobs` use on `device`.
fn memory_used(jobs: &[Live], device: &DeviceId) -> u64 {
    jobs.iter()
        .flat_map(|j| {
            j.arrangement
                .places
                .iter()
                .enumerate()
                .filter(|(_, p)| devices_of(p).contains(&device))
                .map(|(i, _)| j.graph.parts[i].memory_bytes * u64::from(copies_on(j, i, device)))
        })
        .sum()
}

/// Every way to give each of `groups` groups one of `devices` devices, in order.
fn device_tuples(lists: &[Vec<usize>]) -> Vec<Vec<usize>> {
    // A group that may go nowhere: no placement, and no prefix built before finding so.
    if lists.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    let mut out = vec![Vec::new()];
    for list in lists {
        let mut next = Vec::new();
        for prefix in &out {
            for &d in list {
                let mut p: Vec<usize> = prefix.clone();
                p.push(d);
                next.push(p);
            }
        }
        out = next;
    }
    out
}

/// How many placements the lists of a job's groups make: the product of their lengths.
fn placements(lists: &[Vec<usize>]) -> f64 {
    lists.iter().map(|l| l.len() as f64).product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mag_by::Tolerance;

    #[test]
    fn kinds_are_tried_smallest_first_memory_then_trust_then_backend_then_classes() {
        let k = |memory: u64, trust: Option<Trust>, backend: Option<Backend>| DeviceKind {
            memory_bytes: Some(memory),
            trust,
            backend,
            ..DeviceKind::default()
        };
        let mut kinds = vec![
            k(2, None, None),
            k(1, Some(Trust::Owner), None),
            k(1, Some(Trust::Site), None),
            k(1, None, Some(Backend::Flex)),
            k(1, None, Some(Backend::Cuda)),
            k(1, None, None),
            DeviceKind {
                tolerances: vec![Tolerance::Bf16],
                ..k(1, None, None)
            },
            DeviceKind {
                tolerances: vec![Tolerance::Exact],
                ..k(1, None, None)
            },
            DeviceKind {
                dtypes: vec![Dtype::F64],
                ..k(1, None, None)
            },
        ];
        kinds.sort_by_key(kind_order);
        assert_eq!(
            kinds,
            [
                k(1, None, None),
                DeviceKind {
                    dtypes: vec![Dtype::F64],
                    ..k(1, None, None)
                },
                DeviceKind {
                    tolerances: vec![Tolerance::Exact],
                    ..k(1, None, None)
                },
                DeviceKind {
                    tolerances: vec![Tolerance::Bf16],
                    ..k(1, None, None)
                },
                k(1, None, Some(Backend::Cuda)),
                k(1, None, Some(Backend::Flex)),
                k(1, Some(Trust::Site), None),
                k(1, Some(Trust::Owner), None),
                k(2, None, None),
            ]
        );
    }

    #[test]
    fn a_pool_begins_with_each_member_with_a_device_idle_from_its_time() {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 1.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let offer = Offer {
            device: DeviceId {
                member: "a".into(),
                index: 0,
            },
            backend: Backend::Flex,
            memory_bytes: 1,
            tolerances: vec![],
            dtypes: vec![],
            costs: vec![],
        };
        let pool = Pool::from_description(&Description {
            at: 7.0,
            members: vec![member("a"), member("none")],
            offers: vec![offer],
            jobs: vec![],
            formats: vec![],
        })
        .unwrap();
        assert_eq!(pool.held, BTreeMap::from([("a".to_string(), 7.0)]));
        assert!(pool.holders().is_empty());
    }

    /// The devices of [`three_copies`]: two of the member `a`, one of `b`.
    const A0: (&str, u32) = ("a", 0);
    const A1: (&str, u32) = ("a", 1);
    const B0: (&str, u32) = ("b", 0);

    fn at((member, index): (&str, u32)) -> DeviceId {
        DeviceId {
            member: member.into(),
            index,
        }
    }

    /// A pool of [`A0`], [`A1`] and [`B0`], where an item takes 0.1, 0.2 and 0.4 s, and of `map`,
    /// whose one part shares its 1000 items between a copy on each.
    fn three_copies() -> Pool {
        let members = ["a", "b"].map(|name| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 5.0,
            units: None,
            fetch_bytes_per_second: None,
        });
        let offers = [(A0, 0.1), (A1, 0.2), (B0, 0.4)].map(|(device, seconds)| Offer {
            device: at(device),
            backend: Backend::Cuda,
            memory_bytes: 8 << 30,
            tolerances: vec![Tolerance::F32],
            dtypes: vec![Dtype::F32],
            costs: vec![Cost {
                unit: Unit {
                    name: "u".into(),
                    version: 1,
                },
                seconds_per_step: seconds,
                band: 0.05,
                estimate: false,
            }],
        });
        let graph = Graph::from_json(
            r#"{
                "format": "mag-graph",
                "version": 4,
                "job": { "name": "map", "priority": 1 },
                "inputs": [{ "name": "x", "bytes": 4, "keep": "owner" }],
                "parts": [{
                    "name": "f",
                    "unit": { "name": "u", "version": 1 },
                    "mark": "replicable",
                    "step": "item",
                    "memory_bytes": 1073741824,
                    "weights": [],
                    "tolerance": "f32"
                }],
                "chains": [],
                "edges": [
                    { "from": "x", "to": "f", "dtype": "f32", "bytes": 4 },
                    { "from": "f", "dtype": "f32", "bytes": 4 }
                ]
            }"#,
        )
        .unwrap();
        let mut pool = Pool::new(members.into(), offers.into());
        let submit = Change::Submit {
            service: false,
            graph,
            stamp: Stamp::default(),
            items: vec![InputItems {
                input: "x".into(),
                dtype: Dtype::F32,
                shape: vec![1],
                items: (0..1000).map(|k| format!("sha256:{k:05}")).collect(),
            }],
        };
        pool.apply(submit, 1.0).unwrap();
        let all = Place::Copies(vec![at(A0), at(A1), at(B0)]);
        assert_eq!(pool.jobs[0].arrangement.places, [all]);
        pool
    }

    /// The step of copy `copy` on `device` on item `item` in `seconds`, said under the arrangement
    /// `pool` has.
    fn said((device, copy): ((&str, u32), u32), item: u64, seconds: f64, pool: &Pool) -> Change {
        Change::Step {
            job: "map".into(),
            part: "f".into(),
            item,
            device: at(device),
            arrangement: pool.jobs[0].arranged,
            seconds,
            settled: true,
            copy,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        }
    }

    /// Copy `copy` on `device` ran item `item` in `seconds`, its result not in.
    fn ran(pool: &mut Pool, of: ((&str, u32), u32), item: u64, seconds: f64) {
        let step = said(of, item, seconds, pool);
        pool.apply(step, pool.now + 0.001).unwrap();
    }

    /// The seconds a move of `map` to a copy on each of `devices`, `on_a0` of them on [`A0`], is
    /// charged for steps that ran and for steps in flight.
    fn charged(pool: &Pool, devices: &[(&str, u32)], on_a0: u32) -> (f64, f64) {
        let mut jobs = pool.jobs.clone();
        let to = &mut jobs[0].arrangement;
        to.places = vec![Place::Copies(devices.iter().copied().map(at).collect())];
        set_count(to, 0, &at(A0), on_a0);
        let (moved, _) = pool.moved(0, &jobs, &pool.rates(&pool.jobs));
        assert_eq!(
            moved.stop_seconds,
            moved.rerun_seconds + moved.in_flight_seconds
        );
        (moved.rerun_seconds, moved.in_flight_seconds)
    }

    fn is(got: (f64, f64), want: (f64, f64)) {
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(
            close(got.0, want.0) && close(got.1, want.1),
            "{got:?}, {want:?}"
        );
    }

    /// A move is charged what the copies that do not stay through it ran and run, each its own,
    /// those of one member too, and nothing for those that do: a copy is told by its device and
    /// its number there.
    #[test]
    fn a_move_is_charged_for_the_copies_that_do_not_stay_alone() {
        let mut pool = three_copies();
        ran(&mut pool, (A0, 0), 0, 0.5);
        ran(&mut pool, (A1, 0), 1, 0.25);
        ran(&mut pool, (B0, 0), 2, 0.125);
        is(charged(&pool, &[A0, A1, B0], 2), (0.0, 0.0));
        is(charged(&pool, &[A1, B0], 1), (0.5, 0.05));
        is(charged(&pool, &[B0], 1), (0.75, 0.15));
        is(charged(&pool, &[A0], 1), (0.375, 0.3));
        // Two copies on one device: a count gone back stops the second.
        set_count(&mut pool.jobs[0].arrangement, 0, &at(A0), 2);
        ran(&mut pool, (A0, 1), 3, 1.0);
        is(charged(&pool, &[A0, A1, B0], 2), (0.0, 0.0));
        is(charged(&pool, &[A0, A1, B0], 1), (1.0, 0.05));
        is(charged(&pool, &[A1, B0], 1), (1.5, 0.1));
    }

    /// The steps of the copies that stay are kept through an arrangement: one of them taken off
    /// later loses what it ran before too. Those of one that went are lost already, and are
    /// charged no more, though its device comes back.
    #[test]
    fn the_steps_of_copies_that_stay_are_kept_through_an_arrangement() {
        let mut pool = three_copies();
        ran(&mut pool, (A0, 0), 0, 0.5);
        ran(&mut pool, (A1, 0), 1, 0.25);
        ran(&mut pool, (B0, 0), 2, 0.125);
        let offer = pool.offer(&at(B0)).unwrap().clone();
        let leave = Change::Leave { device: at(B0) };
        pool.apply(leave, pool.now + 1.0).unwrap();
        is(charged(&pool, &[A1], 1), (0.5, 0.05));
        is(charged(&pool, &[A0], 1), (0.25, 0.1));
        let back = Change::Join {
            member: None,
            offer,
        };
        pool.apply(back, pool.now + 1.0).unwrap();
        assert_eq!(devices_of(&pool.jobs[0].arrangement.places[0]).len(), 3);
        is(charged(&pool, &[A1, B0], 1), (0.5, 0.05));
        is(charged(&pool, &[A0, A1], 1), (0.0, 0.2));
    }

    /// The settled figure of a copy that stays is kept through an arrangement in both of the pool's
    /// tallies of its unit there: of every settled step, and of those with no other job's part
    /// beside it, by which its device is judged late. Its settled steps after it are added to both,
    /// and one it said under the arrangement before to neither.
    #[test]
    fn a_copy_that_stays_keeps_its_settled_figure_in_both_tallies() {
        let mut pool = three_copies();
        let unit = pool.jobs[0].graph.parts[0].unit.clone();
        let key = (at(A0), unit.name.clone(), unit.version);
        let both =
            |pool: &Pool| [&pool.measured, &pool.alone].map(|by| (by[&key].count, by[&key].mean()));
        for item in 0..TRIAL_STEPS {
            ran(&mut pool, (A0, 0), item, 0.5);
        }
        assert_eq!(both(&pool), [(TRIAL_STEPS, 0.5); 2]);
        let mut late = said((A0, 0), TRIAL_STEPS, 4.0, &pool);
        let before = pool.jobs[0].arranged;
        let leave = Change::Leave { device: at(B0) };
        pool.apply(leave, pool.now + 1.0).unwrap();
        let now = pool.jobs[0].arranged;
        assert_ne!(now, before);
        assert_eq!(both(&pool), [(TRIAL_STEPS, 0.5); 2]);
        assert_eq!(pool.settled(&at(A0), &unit), Some(0.5));
        // Said before it was told the change, and heard after.
        pool.apply(late.clone(), pool.now + 0.001).unwrap();
        assert_eq!(both(&pool), [(TRIAL_STEPS, 0.5); 2]);
        if let Change::Step { arrangement, .. } = &mut late {
            *arrangement = now;
        }
        pool.apply(late, pool.now + 0.001).unwrap();
        let n = TRIAL_STEPS as f64;
        assert_eq!(
            both(&pool),
            [(TRIAL_STEPS + 1, (n * 0.5 + 4.0) / (n + 1.0)); 2]
        );
    }

    /// `a`'s program was started again, and its copies with it, no part moving: what those ran is
    /// lost, and what `b`'s ran is not.
    #[test]
    fn a_member_begun_again_loses_the_steps_of_its_own_copies_alone() {
        let mut pool = three_copies();
        ran(&mut pool, (A0, 0), 0, 0.5);
        ran(&mut pool, (A1, 0), 1, 0.25);
        ran(&mut pool, (B0, 0), 2, 0.125);
        let arrangement = pool.jobs[0].arranged;
        let differs = Change::Differs {
            member: "a".into(),
            placed: vec![mag_by::Runs {
                job: "map".into(),
                submission: 1,
                arrangement,
                parts: vec!["f".into()],
            }],
            said: vec![],
        };
        pool.apply(differs, pool.now + 1.0).unwrap();
        assert_ne!(pool.jobs[0].arranged, arrangement);
        is(charged(&pool, &[B0], 1), (0.0, 0.15));
        is(charged(&pool, &[A0, A1], 1), (0.125, 0.2));
    }
}
