#!/usr/bin/env bash
# Three containers on CPU, one for each machine of the list: two jobs submitted at the
# coordinator's door and placed against each other, and one machine taken back with SIGTERM while
# they run. Each job's results are checked bit for bit against the same sums worked out here, and
# the ledger against one result for each part and item.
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
    for m in "${MEMBERS[@]}"; do docker rm -f "mag-$m" >/dev/null 2>&1 || true; done
    docker network rm "$NET" >/dev/null 2>&1 || true
}
# KEEP=1 leaves the containers when a check fails, to read their logs.
trap 'code=$?; if [ "$code" != 0 ] && [ -n "${KEEP:-}" ]; then echo "kept the containers" >&2; else cleanup; fi' EXIT
cleanup

say "building $IMAGE"
docker build -q -f "$here/Dockerfile.member" -t "$IMAGE" . >/dev/null

run() { docker run --rm --user "$(id -u):$(id -g)" -v "$dir:/w" --entrypoint "$@"; }

say "the pool's authority and a certificate for each machine"
run certs "$IMAGE" new /w/certs "${MEMBERS[@]}"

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
for m in server laptop; do
    for _ in $(seq 100); do
        docker logs "mag-$m" 2>&1 | grep -q 'joined the pool' && break
        sleep 0.2
    done
    docker logs "mag-$m" 2>&1 | grep -q 'joined the pool' || { docker logs "mag-$m"; exit 1; }
done
door status 2>&1 >/dev/null

submit() {
    local job=$1 args=()
    for i in $(seq -f '%04g' 0 $((ITEMS - 1))); do args+=(--item numbers "/w/items/$job-$i"); done
    local started took
    started=$(date +%s.%N)
    door submit "/w/tally-$job.json" "${args[@]}" >"$dir/submitted-$job.json"
    took=$(python3 -c "import time; print(f'{time.time() - $started:.2f}')")
    echo "tally-$job submitted with its $ITEMS items in $took s"
    python3 -I "$here/three-containers.py" placed "$dir/submitted-$job.json"
}

say "submitting tally-a, then tally-b while tally-a runs"
submit a
submit b &
second=$!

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

say "waiting for both jobs to be done"
for _ in $(seq 600); do
    said=$(door status 2>&1 >/dev/null)
    case $said in *'`tally-a` done'*'`tally-b` done'*) break ;; esac
    sleep 0.1
done
echo "$said"
for job in a b; do door result "tally-$job" "/w/results-$job" 2>&1 >/dev/null; done

say "checking the results and the ledger"
python3 -I "$here/three-containers.py" check "$dir" "$ITEMS" "$back"

for m in laptop server workstation; do
    [ "$m" = "$back" ] || docker kill --signal TERM "mag-$m" >/dev/null
done
for m in laptop server workstation; do
    [ "$m" = "$back" ] || echo "$m exited $(docker wait "mag-$m")"
done
docker logs mag-workstation >"$dir/workstation.log" 2>&1
echo "the pool's files are in $dir"
