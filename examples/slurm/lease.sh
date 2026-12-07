#!/bin/bash
# A lease of the pool: one Slurm job, or one task of a job array, runs one member's program on
# the node Slurm gives it.
#
#   sbatch -p coordinator lease.sh coordinator          the coordinator, which offers no device
#   sbatch -p lease --array=1-3 --exclusive lease.sh    member-1 to member-3, one a task
#
# POOL is the pool's directory on the shared storage, /shared/pool by default. Each time the lease
# starts, Slurm's first start or after it was preempted and queued again, it issues its member a
# new certificate from the pool's authority and writes the member's start file; then it runs
# `mag-mar`, which joins the pool, in a job step. Preempted, Slurm sends a job step's processes
# SIGTERM at once, and the batch script only once the partition's GraceTime is over: so the
# program runs in a step, and has the whole GraceTime to give its device back and leave, which
# it does within its give_back_seconds. The lease says when it started, when its step was told,
# and how the program ended.
set -euo pipefail
dir=${POOL:-/shared/pool}
now() { date -u +%Y-%m-%dT%H:%M:%S.%3NZ; }

if [ "${1:-}" != --step ]; then
    member=${1:-member-${SLURM_ARRAY_TASK_ID:?a member name, or a task of a job array}}
    echo "$(now) lease of $member on $(hostname)," \
        "job ${SLURM_JOB_ID:-}, start ${SLURM_RESTART_COUNT:-0}"
    certs add "$dir/certs" "$member"
    python3 -I /usr/local/lib/mag-slurm/pool.py start "$dir" "$member"
    exec srun --ntasks=1 "$0" --step "$member"
fi

# The step: the program runs as a child, so that the step can say when it was told to stop and
# how the program ended. Slurm sends SIGTERM to every process of the step, the program among them.
member=$2
MAG_START="$dir/$member.json" mag-mar &
program=$!
trap 'echo "$(now) $member: SIGTERM"' TERM
code=0
wait "$program" || code=$?
# A wait the trap cut short returns past 128; waiting again gives the program's own status, which
# the shell keeps once the program has ended.
if [ "$code" -gt 128 ]; then
    code=0
    wait "$program" || code=$?
fi
echo "$(now) $member: mag-mar exited $code"
exit "$code"
