#!/usr/bin/env bash
# The pool under Slurm, in Docker on CPU: a controller and four compute nodes; the coordinator in
# a Slurm job of its own and three members in a job array, one lease each; two jobs submitted at
# the coordinator's door and placed against each other; one member's lease preempted by a job of
# a higher partition while they run. Each job's results are checked bit for bit against the sums
# worked out here, and the ledger against one result for each part and item.
#
#   examples/slurm/run.sh
#
# Run it from the repository's root. It needs Docker with Compose and bash. It exits 0 when every
# check holds, and leaves no container, network or volume behind (KEEP=1 keeps them when a check
# fails, to read the logs; `docker compose -f examples/slurm/compose.yaml down -v` removes them).
set -euo pipefail

ITEMS=${ITEMS:-3000}        # items of each job
ELEMENTS=${ELEMENTS:-16384} # f32 elements of each item: 64 KiB
here=$(cd "$(dirname "$0")" && pwd)
compose=(docker compose -f "$here/compose.yaml")
dir=/shared/pool
lib=/usr/local/lib/mag-slurm

say() { printf '\n== %s\n' "$*"; }
# A command on the controller's node, as the user the pool runs as.
as_pool() { "${compose[@]}" exec -T -u pool -w /shared slurmctld "$@"; }
cleanup() { "${compose[@]}" down -v -t 2 >/dev/null 2>&1 || true; }
ended() {
    local code=$?
    if [ "$code" != 0 ] && [ -n "${KEEP:-}" ]; then echo "kept the cluster" >&2; else cleanup; fi
}
trap ended EXIT
cleanup

say "building mag-slurm"
docker build -q -f "$here/Dockerfile" -t mag-slurm . >/dev/null
"${compose[@]}" up -d --quiet-pull 2>/dev/null
# Up once the controller answers and every node is idle.
for _ in $(seq 60); do
    states=$(as_pool sinfo -h -o '%T' 2>/dev/null || true)
    [ -n "$states" ] && ! grep -qvx idle <<<"$states" && break
    sleep 1
done
as_pool sinfo
[ -n "$states" ] && ! grep -qvx idle <<<"$states"

say "the pool's authority, its description, the graphs and the items, in $dir"
as_pool mkdir -p "$dir/logs"
as_pool certs new "$dir/certs" coordinator
as_pool python3 -I "$lib/pool.py" write "$dir" "$ITEMS" "$ELEMENTS"

say "the leases: the coordinator, then member-1 to member-3"
coordinator=$(as_pool sbatch --parsable -p coordinator -J mag-coordinator \
    -o "$dir/logs/%x-%j.out" "$lib/lease.sh" coordinator)
# The members' logs are appended to: a lease preempted and started again writes to the same one.
members=$(as_pool sbatch --parsable -p lease --array=1-3 --exclusive -J mag-member \
    --open-mode=append -o "$dir/logs/%x-%A_%a.out" "$lib/lease.sh")
# The door is the coordinator's, on its node: a step of its job.
door() {
    as_pool srun --jobid="$coordinator" --overlap --quiet \
        env MAG_START="$dir/coordinator.json" mag-mar door "$@"
}
# The coordinator and the three members, each member's device offered.
for _ in $(seq 120); do
    said=$(door status 2>&1 >/dev/null || true)
    case $said in *'4 members, 3 devices'*) break ;; esac
    sleep 1
done
echo "$said" | head -1
case $said in *'4 members, 3 devices'*) ;; *) exit 1 ;; esac
as_pool squeue -o '%.12i %.12P %.12j %.8T %N'

# Submits the job tally-JOB with its items. A job the pool has no device for now waits (exit 3).
submit() {
    local job=$1 code=0
    as_pool bash -c "args=(); for f in $dir/items/$job-*; do args+=(--item numbers \"\$f\"); done
        srun --jobid=$coordinator --overlap --quiet env MAG_START=$dir/coordinator.json \
            mag-mar door submit $dir/tally-$job.json \"\${args[@]}\" > $dir/submitted-$job.json" \
        || code=$?
    [ "$code" = 0 ] || [ "$code" = 3 ] || return "$code"
    as_pool python3 -I "$lib/pool.py" placed "$dir/submitted-$job.json" "$dir/tally-$job.json"
}

say "submitting tally-a, then tally-b while tally-a runs"
submit a
submit b &
second=$!

# The member to preempt: one with the `sum` of a job that has a tenth of its results in or more.
back=
for _ in $(seq 300); do
    status=$(door status 2>/dev/null || true)
    printf '%s\n' "$status" | as_pool tee "$dir/status-before.json" >/dev/null
    back=$(as_pool python3 -I "$lib/pool.py" back "$dir/status-before.json" 2>/dev/null || true)
    [ -n "$back" ] && break
    sleep 0.2
done
[ -n "$back" ] || { echo "no member holds a part of a running job" >&2; exit 1; }
task=${back#member-}
node=$(as_pool squeue -h -j "${members}_$task" -o %N)

say "preempting $back's lease on $node with a job of the partition urgent"
as_pool python3 -I "$lib/pool.py" progress "$dir/status-before.json"
date -u +%H:%M:%S.%3N
as_pool sbatch --parsable -p urgent -w "$node" --exclusive -J urgent -o /dev/null \
    --wrap 'sleep 30' >/dev/null
log="$dir/logs/mag-member-${members}_$task.out"
for _ in $(seq 120); do
    as_pool grep -q "mag-mar exited" "$log" && break
    sleep 0.5
done
as_pool tail -n 4 "$log"
as_pool grep -q "$back: mag-mar exited 0" "$log"
wait "$second"

say "waiting for both jobs to be done"
for _ in $(seq 600); do
    said=$(door status 2>&1 >/dev/null || true)
    case $said in *'`tally-a` done'*) ;; *) sleep 0.2; continue ;; esac
    case $said in *'`tally-b` done'*) break ;; esac
    sleep 0.2
done
echo "$said"
for job in a b; do door result "tally-$job" "$dir/results-$job" >/dev/null 2>&1; done

say "checking the results and the ledger"
as_pool python3 -I "$lib/pool.py" check "$dir" "$ITEMS" "$back"
as_pool python3 -I "$lib/pool.py" gave "$dir" "$log" "$back"
# Every file the run wrote that has a schema: the ledger, each start file and each graph. (Its
# `pool.json` is the pool each start file holds, not a pool file, and is checked there.)
as_pool validate "$dir/ledger.jsonl" "$dir"/{coordinator,member-1,member-2,member-3}.json \
    "$dir"/tally-{a,b}.json

# A job queued again is held for its BeginTime, which Slurm sets about two minutes on.
say "$back's lease, queued again, starts once the urgent job ends, and joins again"
as_pool squeue -o '%.12i %.12P %.12j %.8T %N'
for _ in $(seq 300); do
    said=$(door status 2>&1 >/dev/null || true)
    case $said in *'4 members, 3 devices'*) break ;; esac
    sleep 1
done
echo "$said" | head -1
case $said in *'4 members, 3 devices'*) ;; *) exit 1 ;; esac
as_pool grep -E "lease of|exited" "$log"
