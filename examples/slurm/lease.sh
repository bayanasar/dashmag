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

# The step: each line the program says is written with the time it was said, so that its notice
# and its end can be timed, and its own status is the step's. Slurm sends SIGTERM to every process
# of the step: the program takes it as its notice, and the shell and the loop that times its lines
# ignore it, so that they last as long as the program does. A signal ignored here is ignored in
# the program too as it starts: `mag-mar` has its notice only because it sets its own handler for
# SIGTERM. A program run here in its place that keeps a SIGTERM it starts with ignored, as
# programs written for `nohup` do, would never have its notice.
member=$2
trap '' TERM
set +e
MAG_START="$dir/$member.json" mag-mar 2>&1 | while IFS= read -r line; do
    printf '%s %s\n' "$(now)" "$line"
done
code=${PIPESTATUS[0]}
set -e
echo "$(now) $member: mag-mar exited $code"
exit "$code"
