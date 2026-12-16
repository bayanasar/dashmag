#!/usr/bin/env bash
# The pool under Slurm, its second scenario: jobs that contend for the same devices. The cluster
# of run.sh, with two members whose devices hold one part each, so that a job of two parts wants
# both and no two jobs run at once. `tally-a` is submitted and placed; `tally-b`, of the same
# priority, then `tally-c`, of twice it, are submitted while it runs, and each waits. When
# `tally-a` is done the pool places `tally-c`, which came later, and `tally-b` waits on until
# `tally-c` is done. Then `holder`, submitted with no items, so with no end the pool knows, holds
# both devices and runs nothing, and `tally-d`, of twice its priority, stops it on arrival; when
# `tally-d` is done, `holder` is placed again, and is ended. Each job's results are checked bit for
# bit against the sums worked out here, the ledger for the order the jobs ran in, for no squeeze
# or stop before `holder`, and for the stop that `tally-d`'s arrival chose.
#
#   examples/slurm/contend.sh
#
# Run it from the repository's root. It needs Docker with Compose and bash. It exits 0 when every
# check holds, and leaves no container, network or volume behind (KEEP=1 keeps them when a check
# fails, to read the logs; `docker compose -f examples/slurm/compose.yaml down -v` removes them).
set -euo pipefail

ITEMS=${ITEMS:-1000}        # items of each job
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
as_pool python3 -I "$lib/pool.py" write "$dir" "$ITEMS" "$ELEMENTS" contend

say "the leases: the coordinator, then member-1 and member-2"
coordinator=$(as_pool sbatch --parsable -p coordinator -J mag-coordinator \
    -o "$dir/logs/%x-%j.out" "$lib/lease.sh" coordinator)
as_pool sbatch --parsable -p lease --array=1-2 --exclusive -J mag-member \
    --open-mode=append -o "$dir/logs/%x-%A_%a.out" "$lib/lease.sh" >/dev/null
# The door is the coordinator's, on its node: a step of its job.
door() {
    as_pool srun --jobid="$coordinator" --overlap --quiet \
        env MAG_START="$dir/coordinator.json" mag-mar door "$@"
}
# The coordinator and the two members, each member's device offered.
for _ in $(seq 120); do
    said=$(door status 2>&1 >/dev/null || true)
    case $said in *'3 members, 2 devices'*) break ;; esac
    sleep 1
done
echo "$said" | head -1
case $said in *'3 members, 2 devices'*) ;; *) exit 1 ;; esac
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

say "submitting tally-a, then tally-b and tally-c while it runs"
submit a
submit b
submit c
status=$(door status 2>/dev/null || true)
printf '%s\n' "$status" | as_pool tee "$dir/status-submitted.json" >/dev/null
as_pool python3 -I "$lib/pool.py" progress "$dir/status-submitted.json"

say "waiting for the three jobs to be done"
for _ in $(seq 1800); do
    said=$(door status 2>&1 >/dev/null || true)
    n=0
    for job in a b c; do
        case $said in *"\`tally-$job\` done"*) n=$((n + 1)) ;; esac
    done
    [ "$n" = 3 ] && break
    sleep 0.5
done
echo "$said"

say "holder, with no items, then tally-d of twice its priority"
as_pool srun --jobid="$coordinator" --overlap --quiet env MAG_START="$dir/coordinator.json" \
    mag-mar door submit "$dir/holder.json" | as_pool tee "$dir/submitted-holder.json" >/dev/null
as_pool python3 -I "$lib/pool.py" placed "$dir/submitted-holder.json" "$dir/holder.json"
submit d
for _ in $(seq 1800); do
    said=$(door status 2>&1 >/dev/null || true)
    case $said in *'`tally-d` done'*) break ;; esac
    sleep 0.5
done
echo "$said" | head -1
door end holder >/dev/null
for job in a b c d; do door result "tally-$job" "$dir/results-$job" >/dev/null 2>&1; done

say "checking the results and the ledger"
as_pool python3 -I "$lib/pool.py" contended "$dir" "$ITEMS"
# Every file the run wrote that has a schema: the ledger, each start file and each graph. (Its
# `pool.json` is the pool each start file holds, not a pool file, and is checked there.)
as_pool validate "$dir/ledger.jsonl" "$dir"/{coordinator,member-1,member-2}.json \
    "$dir"/holder.json "$dir"/tally-{a,b,c,d}.json
