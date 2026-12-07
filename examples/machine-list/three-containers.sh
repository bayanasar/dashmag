#!/usr/bin/env bash
# Three containers on CPU, one for each machine of the list: three jobs submitted at the
# coordinator's door and placed against each other, two sums and a small MLP over dash-mag's
# Flex, and one machine taken back with SIGTERM while they run. Each job's results are checked
# bit for bit against the same results worked out here, and the ledger against one result for
# each part and item. Then a fourth machine, `rented`, trusted only at `outside`, joins: a job
# whose `split` reads `site` data releases its output to `outside`, and its `sum` runs on
# `rented`; another, naming the first tally's unreleased result as a weight, waits, pinned to it.
#
#   examples/machine-list/three-containers.sh [DIR]
#
# Run it from the repository's root. It needs Docker, bash and python3. DIR, made if it is not
# there and empty if it is, holds the pool's files: the certificates, the start files, the
# graphs, the items, the ledger and the results; a new directory under /tmp by default. It exits 0
# when every check holds, and leaves no container or network behind.
set -euo pipefail

ITEMS=${ITEMS:-3000}        # items of each job
ELEMENTS=${ELEMENTS:-16384} # f32 elements of each item: 64 KiB
RELEASE_ITEMS=200           # items of `release`, as three-containers.py writes them
IMAGE=mag-member
NET=mag-three-containers
MEMBERS=(workstation server laptop)

dir=${1:-$(mktemp -d /tmp/mag-three-XXXXXX)}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
if [ -n "$(ls -A "$dir")" ]; then
    echo "$dir is not empty" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)

say() { printf '\n== %s\n' "$*"; }

cleanup() {
    for m in "${MEMBERS[@]}" rented; do docker rm -f "mag-$m" >/dev/null 2>&1 || true; done
    docker network rm "$NET" >/dev/null 2>&1 || true
}
# KEEP=1 leaves the containers when a check fails, to read their logs.
trap 'code=$?; if [ "$code" != 0 ] && [ -n "${KEEP:-}" ]; then echo "kept the containers" >&2; else cleanup; fi' EXIT
cleanup

say "building $IMAGE"
docker build -q -f "$here/Dockerfile.member" -t "$IMAGE" . >/dev/null

run() { docker run --rm --user "$(id -u):$(id -g)" -v "$dir:/w" --entrypoint "$@"; }

say "the pool's authority and a certificate for each machine"
run certs "$IMAGE" new /w/certs "${MEMBERS[@]}" rented

say "start files, graphs and items in $dir"
python3 -I "$here/three-containers.py" write "$dir" "$ITEMS" "$ELEMENTS"

docker network create "$NET" >/dev/null
# The server is held to a tenth of a CPU: the units here take microseconds an item, and a part on
# a machine that fast has sent every result before it can be taken back. Held so, its part is
# still running when it is.
limit() { [ "$1" = server ] && echo "--cpus=${SERVER_CPUS:-0.1}"; }
for m in "${MEMBERS[@]}"; do
    # shellcheck disable=SC2046
    docker run -d --name "mag-$m" --hostname "$m" --network "$NET" --network-alias "$m" $(limit "$m") \
        --user "$(id -u):$(id -g)" -v "$dir:/w" -w /w -e "MAG_START=/w/$m.json" \
        "$IMAGE" >/dev/null
done

door() { docker exec -w /w -e MAG_START=/w/workstation.json mag-workstation mag-mar door "$@"; }

say "waiting for the server and the laptop to join"
# `grep` reads the whole log: `grep -q` would stop at the line, and `docker logs`, cut off,
# would fail the pipe under `pipefail`.
joined() { docker logs "mag-$1" 2>&1 | grep 'joined the pool' >/dev/null; }
for m in server laptop; do
    for _ in $(seq 100); do
        joined "$m" && break
        sleep 0.2
    done
    joined "$m" || { docker logs "mag-$m"; exit 1; }
done
door status 2>&1 >/dev/null

# Submits the job JOB, its graph JOB.json, with the items ITEMS-0000 on and the weights given
# after them. A job the pool has no device for now waits (exit 3), and is placed when one is.
submit() {
    local job=$1 items=$2 args=()
    shift 2
    for i in $(seq -f '%04g' 0 $((ITEMS - 1))); do args+=(--item numbers "/w/items/$items-$i"); done
    for w in "$@"; do args+=(--weight "/w/weights/$w"); done
    local started took code=0
    started=$(date +%s.%N)
    door submit "/w/$job.json" "${args[@]}" >"$dir/submitted-$job.json" || code=$?
    [ "$code" = 0 ] || [ "$code" = 3 ] || return "$code"
    took=$(python3 -c "import time; print(f'{time.time() - $started:.2f}')")
    echo "$job submitted with its $ITEMS items in $took s"
    python3 -I "$here/three-containers.py" placed "$dir/submitted-$job.json" "$dir/$job.json"
}

say "submitting tally-a, then tally-b and mlp while tally-a runs"
submit tally-a a
submit tally-b b &
second=$!
submit mlp mlp w1 b1 w2 b2 w3 b3 &
third=$!

# The machine to take back: a member other than the coordinator with the `sum` of a job that has
# a tenth of its results in, or more, and not all.
back=
for _ in $(seq 300); do
    door status >"$dir/status-before.json" 2>/dev/null
    back=$(python3 -I "$here/three-containers.py" back "$dir/status-before.json")
    [ -n "$back" ] && break
    sleep 0.1
done
[ -n "$back" ] || { echo "no member other than the coordinator holds a part of a running job" >&2; exit 1; }
python3 -I "$here/three-containers.py" progress "$dir/status-before.json"

say "taking $back back with SIGTERM"
started=$(date +%s.%N)
docker kill --signal TERM "mag-$back" >/dev/null
code=$(docker wait "mag-$back")
took=$(python3 -c "import time; print(f'{time.time() - $started:.2f}')")
echo "$back exited $code after ${took} s"
docker logs "mag-$back" 2>&1 | tail -3
[ "$code" = 0 ]
wait "$second"
wait "$third"

say "waiting for the three jobs to be done"
for _ in $(seq 600); do
    said=$(door status 2>&1 >/dev/null)
    case $said in *'`tally-a` done'*) ;; *) sleep 0.1; continue ;; esac
    case $said in *'`tally-b` done'*) ;; *) sleep 0.1; continue ;; esac
    case $said in *'`mlp` done'*) break ;; esac
    sleep 0.1
done
echo "$said"
for job in a b; do door result "tally-$job" "/w/results-$job" 2>&1 >/dev/null; done
door result mlp /w/results-mlp 2>&1 >/dev/null

say "checking the results and the ledger"
python3 -I "$here/three-containers.py" check "$dir" "$ITEMS" "$back"

say "rented, trusted only at outside, joins"
docker run -d --name mag-rented --hostname rented --network "$NET" --network-alias rented \
    --user "$(id -u):$(id -g)" -v "$dir:/w" -w /w -e MAG_START=/w/rented.json \
    "$IMAGE" >/dev/null
for _ in $(seq 100); do
    joined rented && break
    sleep 0.2
done
joined rented || { docker logs mag-rented; exit 1; }

say "release: split's output released to outside, sum pinned to rented"
args=()
for i in $(seq -f '%04g' 0 $((RELEASE_ITEMS - 1))); do
    args+=(--item numbers "/w/items/release-$i")
done
door submit /w/release.json "${args[@]}" >"$dir/submitted-release.json"
python3 -I "$here/three-containers.py" placed "$dir/submitted-release.json" "$dir/release.json"
for _ in $(seq 600); do
    said=$(door status 2>&1 >/dev/null)
    case $said in *'`release` done'*) break ;; esac
    sleep 0.1
done
door result release /w/results-release 2>&1 >/dev/null

say "reuse: tally-a's unreleased result as a weight, pinned to rented, waits"
code=0
door submit /w/reuse.json --item numbers /w/items/reuse-0000 >"$dir/submitted-reuse.json" || code=$?
[ "$code" = 3 ] || { echo "reuse: door submit exited $code, not 3 (waits)"; exit 1; }
door end reuse 2>&1 >/dev/null

python3 -I "$here/three-containers.py" released "$dir" "$RELEASE_ITEMS"
# Every file the run wrote that has a schema: the ledger, each start file and each graph.
run validate "$IMAGE" /w/ledger.jsonl /w/{workstation,server,laptop,rented}.json \
    /w/tally-{a,b}.json /w/mlp.json /w/release.json /w/reuse.json

for m in laptop server workstation rented; do
    [ "$m" = "$back" ] || docker kill --signal TERM "mag-$m" >/dev/null
done
for m in laptop server workstation rented; do
    [ "$m" = "$back" ] || echo "$m exited $(docker wait "mag-$m")"
done
docker logs mag-workstation >"$dir/workstation.log" 2>&1
echo "the pool's files are in $dir"
