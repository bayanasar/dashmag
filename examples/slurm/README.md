# The pool under Slurm, in Docker on CPU

The second recipe, after the [list of machines](../machine-list): a Slurm cluster gives the pool
its machines, one Slurm job for each member, and takes one back by preempting its job. mag does
the rest as it does on a list of machines: a job is submitted at the coordinator's door, and the
pool places it against the other jobs on the members it has. Slurm never reads a graph, and the
pool never touches a node Slurm has not given it.

Run here only in Docker, on CPU: a controller and four compute nodes, each a container. GPUs under
Slurm (GRES) are next, and not claimed.

## The files

- [`Dockerfile`](Dockerfile): one image for every node. It has Slurm 24.11.5 and munge from Debian
  trixie, `mag-mar` built with `flex`, and the `certs` command.
- [`slurm.conf`](slurm.conf) and [`cgroup.conf`](cgroup.conf): the cluster. It has three
  partitions:
  - `coordinator`: the node `coord`, never preempted.
  - `lease`: `node1` to `node3`, for the members' leases, with `GraceTime=10`.
  - `urgent`: the same nodes, a tier higher; a job here takes a lease's node.
- [`compose.yaml`](compose.yaml): the containers, and a volume `shared` that stands for the
  cluster's shared storage.
- [`lease.sh`](lease.sh): the batch script of a lease. Each time it starts, it issues its member a
  new certificate from the pool's authority, writes the member's start file, and runs `mag-mar` in
  a job step.
- [`pool.py`](pool.py): the pool's description, the graphs, the items, the start files and the
  checks.
- [`run.sh`](run.sh): all of it, from building the image to the checks.
- [`contend.sh`](contend.sh): the second scenario, jobs that contend for the same devices
  ([below](#the-second-scenario-jobs-that-contend)), on the same image and cluster.

## Running it

From the repository's root, with Docker, Compose and bash:

    examples/slurm/run.sh

It builds the image, brings the cluster up and runs the steps below. It exits 0 when every check
holds, and removes the cluster (`KEEP=1` keeps it when a check fails). It takes about six
minutes, two of them waiting for the preempted lease to start again.

1. **The pool's files, on the shared storage.**
   - The pool's certificate authority, with `certs new`.
   - The pool's description. It names the members a person chose: `coordinator`, which offers no
     device, and `member-1` to `member-3`, each one Flex device, with costs written as on a list of
     machines.
   - Two jobs' graphs, `tally-a` and `tally-b`, each `split` then `sum`, and 3000 items of 64 KiB
     for each.
2. **The leases.**
   - The coordinator is `sbatch -p coordinator lease.sh coordinator`.
   - The members are `sbatch -p lease --array=1-3 --exclusive lease.sh`: task *i* is the lease of
     `member-i`, on whichever node Slurm gives it. Slurm chooses the nodes; the names are the
     pool's.
   - Each member dials the coordinator on its node, `coord`, and joins.
3. **The door** is a step of the coordinator's job, on its node:

       srun --jobid=COORDINATOR_JOB --overlap env MAG_START=/shared/pool/coordinator.json \
           mag-mar door status

   Both jobs are submitted at it, `tally-b` while `tally-a` runs, and the pool places each against
   the other.
4. **Preemption.** A job of the partition `urgent` is submitted on the node of a member that runs
   the `sum` of a job still running.
   - Slurm preempts the lease and sends its step SIGTERM.
   - The member stops its part at a step boundary, gives its device back, leaves, and exits 0, all
     within its `give_back_seconds`, 5 s, inside the partition's `GraceTime`, 10 s.
   - The pool runs the rest of that `sum` on another member.
5. **The checks.**
   - Each result is checked bit for bit against the sum worked out in `pool.py`.
   - The ledger holds one result for each part and item.
   - The member's leave is in the ledger, and until both jobs are done no other member's is:
     Slurm may preempt more than a job asks for.
   - Its lease's log has each line its program said, with the time, from its notice to its end,
     and that end's status.
6. **The lease comes back.** Slurm queued it again. Once the urgent job ends, and once the
   BeginTime Slurm gives a job it queues again has passed, the lease starts again. It issues its
   member a new certificate and joins again.

## The second scenario: jobs that contend

    examples/slurm/contend.sh

In `run.sh` the second job goes on an idle member, so nothing waits. Here jobs want the same
devices. The pool has two members, `member-1` and `member-2`, on the nodes Slurm gives their array
of two leases; the third node stays idle, since the pool names no third member. Each offers one
Flex device, which the description says has 24 MiB, and each part says it needs 16 MiB. **The
contention is over what the description declares**: nothing allocates near either figure, an
item being 64 KiB. So a device holds one part, a job of two parts wants both devices, and no two
jobs run at once, beside each other or sharing a device.

1. **Three jobs of 1000 items.** `tally-a`, priority 1, is submitted and placed on both devices.
   While it runs, `tally-b`, priority 1, then `tally-c`, priority 2, are submitted; the door
   answers each that it waits (exit 3). Aging takes no device from a running job with an end.
2. **When `tally-a` is done**, the run of the loop that takes its `Done` places `tally-c`, which
   came later, and `tally-b` waits on; at `tally-c`'s `Done`, `tally-b` is placed. This is J14's
   order: of two jobs waiting for the same devices, the one of priority p that has waited w goes
   first when `p × (60 + w)` is the greater. With `tally-b` submitted `d` seconds before
   `tally-c`, and `v` the wait of `tally-c` when `tally-a` is done, `tally-c` goes first exactly
   when `2 × (60 + v) > 60 + v + d`, that is when `d < 60 + v`. Submissions less than 60 s apart
   are enough for it, whenever `tally-a` ends; they are not the condition.
3. **A job with no end, stopped.** `holder`, priority 1, is submitted with no items: the door
   places it, it holds both devices and runs nothing, and the pool knows no end for it. Then
   `tally-d`, priority 2, with 1000 items. A stop takes two conditions, and both hold: `tally-d`
   is starved, since no placement without a stop has room for it and no squeeze frees a device
   (its parts are atomic and `holder` has no copies to give up); and its aged priority, 2, is at
   least `STOP_BAR` (2) times `holder`'s 1. So the run of its arrival stops `holder` whole and
   places `tally-d`. When `tally-d` is done, `holder` is placed again in that run, and the script
   ends it at the door.

The checks, in `pool.py contended`: each job's results bit for bit, and each in the ledger once;
`tally-b` and `tally-c` answered that they wait, so the script fails if `tally-a` has already
ended; the order the jobs are done in, and that the `Done` of `tally-a` placed `tally-c` and left
`tally-b` waiting, and that of `tally-c` placed `tally-b`; no step of one job between another's
first step and its `Done`; the inequality above, from the times in the ledger; no squeeze or stop
in any record before `holder`'s submission; `holder` running no step; `tally-d`'s arrival choosing
a candidate with a stop, `holder` waiting and `tally-d` placed; and `tally-d`'s `Done` placing
`holder` again.

On 2026-12-16, on one x86-64 machine under Docker 26.1.5, Slurm 24.11.5, each member's node held
to a tenth of a CPU, every check held:

- `tally-a` was placed with `split` on member-1 and `sum` on member-2; `tally-b` and `tally-c`
  were answered that they wait, with 123 of `tally-a`'s 1000 results in.
- Times from `tally-a`'s submission: `tally-b` was submitted at 2.2 s and `tally-c` at 3.1 s;
  `tally-a` was done at 22.1 s, `tally-c` at 43.1 s and `tally-b` at 66.6 s. At `tally-a`'s
  `Done`, `tally-c` had waited 19.0 s and `tally-b` 19.9 s, both rounded to a tenth: `2 × (60 +
  19.0)`, about 158, against `1 × (60 + 19.9)`, about 80. (`pool.py` now prints the waits and
  the products to a hundredth.)
- `tally-d` was submitted 0.9 s after `holder`, and the record of its arrival chose `fit` for
  `tally-d` and `stop` for `holder`. It was done 23.5 s after `holder`'s submission, `holder`
  placed again in that run, and ended at 24.1 s.
- 4000 results, each the sum worked out here bit for bit and each in the ledger once.

What it does not show: a job with no end at the door runs nothing (a submission that hands in no
data, as [`mag-mar`'s README](../../crates/mag-mar/README.md) says under the door), so a stopped
service losing its steps in flight, and its runners started again, are not shown; nor a squeeze,
which needs a part in copies whose copies share the items.

## Two things Slurm does that the recipe is built around

- **SIGTERM reaches a step at once, but the batch script late.** On preemption, Slurm sends the
  processes of a job's steps SIGTERM at once. The batch script gets it only when the partition's
  `GraceTime` is over, and then at the controller's next periodic check. With `mag-mar` in the
  batch script, the member was told 25 to 31 s after the urgent job was submitted, and the job
  then had no grace time left. So `lease.sh` runs `mag-mar` in a step, with `srun`.
- **QOS preemption needs accounting.** Preempting by QOS needs `slurmdbd` and its database. The
  recipe preempts by partition tiers instead, which need neither. A cluster that has accounting
  can do the same with a QOS, its `GraceTime` at least the members' `give_back_seconds`.

## Measured

On 2026-12-07, on one x86-64 machine under Docker 26.1.5, Slurm 24.11.5, each member's node held to
a tenth of a CPU (so that a part is still running when its lease is preempted):

- **The placement.** `tally-a` was placed with `split` on member-3 and `sum` on member-2.
  `tally-b`, submitted while it ran, was placed with both parts on member-1.
- **The preemption.** member-2's lease was preempted with 356 of `tally-a`'s 3000 results in.
  - Its program had its notice, SIGTERM from Slurm, 0.7 s after the urgent job was submitted.
  - It exited 0 0.06 s after its notice, its leave in the ledger.
  - The other 2538 of `tally-a`'s `sum` steps ran on member-3.
- **The results.** 6000 results, each the sum worked out here bit for bit, and each in the ledger
  once. One of `split`'s steps ran a second time.
- **The lease came back.** Queued again, it started again 147 s after its program exited, and
  joined again with a new certificate.

Run again on 2026-12-14, on main `12e51b98`, every check held: `tally-a` was placed with `split`
on member-3 and `sum` on member-2, `tally-b` both on member-1; member-2 had its notice 1.04 s
after the urgent job was submitted, stopped its part at a step boundary, and exited 0 0.09 s after
its notice, 432 of `tally-a`'s `sum` steps run on it and 2568 on member-3 after it left; 6000
results, each once; the lease started again once the urgent job ended, and joined again.

Run again on 2026-12-16, after `pool.py` gained the second scenario, every check held:
`tally-a` was placed with `split` on member-3 and `sum` on member-2, `tally-b` both on member-1;
member-2's lease was preempted with 339 of `tally-a`'s results in, its program told 0.9 s after
the urgent job was submitted and exiting 0 0.06 s after its notice; 6000 results, each once; the
lease started again 124 s after its program exited and joined again.

## What it does not do

- **The members' names are written by a person**, in the pool's description, as on a list of
  machines. A member the coordinator's description does not name is taken at `outside`.
- **Costs are written, not measured.**
- **The pool's authority key is on the shared storage**, readable by the user who submits the
  leases, so that each lease can issue its member a certificate as it starts. Anyone with that
  account, or root on any node that mounts the storage, can make a member of the pool. In Docker
  that is fine. On a shared cluster, where to keep the key and who issues the certificates are
  the operator's to decide, beside GPUs under Slurm; this recipe is not the way to do it there.
- **GPUs under Slurm are not tried**: GRES, and a device plugin's view of a node.
- **The door's take-back by need is not tried here.** It is the same command as on a list of
  machines.
- **The ledger's storage bounds how fast the coordinator answers.** It writes its ledger on a
  thread of its own and goes on taking changes while a line syncs, but every word that rests on a
  line (a member told it joined or what is placed on it, a result counted, a submission answered)
  waits for that line's sync: on shared storage a slow sync holds every word that waits on it.
  Keep the coordinator's state directory on its node's local disk.
- **It does not run in CI.** It is run by hand, and the figures above are from one run each.
