"""The files and the checks of the Slurm recipe: what `run.sh` and `lease.sh` cannot say in bash.

    pool.py write DIR ITEMS ELEMENTS [contend]
                                       the pool description, the graphs and the items in DIR, of
                                       run.sh's scenario or of contend.sh's
    pool.py start DIR MEMBER           MEMBER's start file in DIR, for the lease starting now
    pool.py placed SUBMITTED GRAPH     prints where the job's parts are placed
    pool.py back STATUS                the member to preempt, or nothing yet
    pool.py progress STATUS            prints each job's results in
    pool.py check DIR ITEMS MEMBER     the results and the ledger, or it fails
    pool.py gave DIR LOG MEMBER        MEMBER, preempted, left within its give_back_seconds
    pool.py contended DIR ITEMS        contend.sh's results, and the order its jobs ran in

The pool's members are named in its description, as a person writes it: the coordinator, which
offers no device, and `member-1` to `member-3`, each started by a task of one Slurm job array on
whichever node Slurm gives it. Slurm chooses the nodes, not the names.

contend.sh's pool has two members, `member-1` and `member-2`, whose devices hold one part each, and
jobs that each want both devices: `tally-a`, then `tally-b` of the same priority, then `tally-c` of
twice it; then `holder`, submitted with no items, so with no end the pool knows, and `tally-d` of
twice its priority, for which it is stopped.
"""

import json
import os
import struct
import sys
from collections import Counter, defaultdict

COORDINATOR = "coordinator"
# Each member's give_back_seconds: less than the lease partition's GraceTime, 10 s.
MEMBERS = {"member-1": 5.0, "member-2": 5.0, "member-3": 5.0}
JOBS = {"a": 7, "b": 11}
# contend.sh's members, and its jobs' priorities: a device that holds one part of 16 MiB, so a job
# of two parts wants both devices and no two jobs run at once.
CONTEND_MEMBERS = {"member-1": 5.0, "member-2": 5.0}
CONTEND_JOBS = {"a": 1, "b": 1, "c": 2}
# Its second phase: `holder`, handed no items, and `tally-d`, which stops it.
HOLDER = ("holder", 1)
STOPPING_JOBS = {"d": 2}
PART_BYTES = 1 << 24
DEVICE_BYTES = {"run": 1 << 30, "contend": 24 << 20}
# What each job's items are made of: every job of either scenario, its own numbers.
MULTIPLIERS = {**JOBS, "c": 5, "d": 3}
# Seconds a step of each unit takes on each member's CPU, as if timed: member-3 splits fastest
# and member-2 sums fastest, so each job's two parts are placed on two members.
COSTS = {
    "member-1": {"split": 0.002, "sum": 0.002},
    "member-2": {"split": 0.004, "sum": 0.001},
    "member-3": {"split": 0.001, "sum": 0.004},
}
PORT = 7340


def offer(member, scenario):
    return {
        "device": {"member": member, "index": 0},
        "backend": "flex",
        "memory_bytes": DEVICE_BYTES[scenario],
        "tolerances": ["exact", "f32"],
        "dtypes": ["f32"],
        "costs": [
            {
                "unit": {"name": unit, "version": 1},
                "seconds_per_step": s,
                "band": 0.05,
                "estimate": False,
            }
            for unit, s in COSTS[member].items()
        ],
    }


def item(job, i, elements):
    """Item `i` of `job`: multiples of 1/8, so every sum is exact."""
    m = MULTIPLIERS[job]
    return [((k * m + i * 13) % 1000) / 8.0 for k in range(elements)]


def safetensors(name, dtype, shape, data):
    """A safetensors file of the one tensor `name`, as the door takes an item."""
    header = json.dumps(
        {name: {"dtype": dtype, "shape": shape, "data_offsets": [0, len(data)]}},
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + data


def tensor(blob):
    """The one tensor of a safetensors file: its name, dtype, shape and bytes."""
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + n])
    header.pop("__metadata__", None)
    assert len(header) == 1, f"{len(header)} tensors in a file of one"
    [(name, info)] = header.items()
    begin, end = info["data_offsets"]
    return name, info["dtype"], info["shape"], blob[8 + n + begin : 8 + n + end]


def expected(job, i, elements):
    return struct.pack("<f", sum(item(job, i, elements)))


def pool(scenario):
    given = CONTEND_MEMBERS if scenario == "contend" else MEMBERS
    members = [{"name": COORDINATOR, "trust": "owner", "give_back_seconds": 30.0}]
    members += [{"name": m, "trust": "owner", "give_back_seconds": s} for m, s in given.items()]
    return {
        "at": 0.0,
        "members": members,
        "offers": [offer(m, scenario) for m in sorted(given)],
        "jobs": [],
        "formats": [],
    }


def graph(name, priority, bytes):
    """A job of `split` then `sum` over items of `bytes`."""
    part = lambda unit: {
        "name": unit,
        "unit": {"name": unit, "version": 1},
        "mark": "atomic",
        "step": "item",
        "memory_bytes": PART_BYTES,
        "weights": [],
        "tolerance": "exact",
    }
    return {
        "format": "mag-graph",
        "version": 2,
        "job": {"name": name, "priority": priority},
        "inputs": [{"name": "numbers", "bytes": bytes, "keep": "site"}],
        "parts": [part("split"), part("sum")],
        "chains": [],
        "edges": [
            {"from": "numbers", "to": "split", "dtype": "f32", "bytes": bytes},
            {"from": "split", "to": "sum", "dtype": "f32", "bytes": bytes},
            {"from": "sum", "dtype": "f32", "bytes": 4},
        ],
    }


def write(dir, items, elements, scenario="run"):
    with open(os.path.join(dir, "pool.json"), "w") as f:
        json.dump(pool(scenario), f, indent=2)
    bytes = elements * 4
    os.makedirs(os.path.join(dir, "items"), exist_ok=True)
    if scenario == "contend":
        priorities = {**CONTEND_JOBS, **STOPPING_JOBS}
        name, priority = HOLDER
        with open(os.path.join(dir, f"{name}.json"), "w") as f:
            json.dump(graph(name, priority, bytes), f, indent=2)
    else:
        priorities = {job: 1 for job in JOBS}
    for job, priority in priorities.items():
        with open(os.path.join(dir, f"tally-{job}.json"), "w") as f:
            json.dump(graph(f"tally-{job}", priority, bytes), f, indent=2)
        for i in range(items):
            with open(os.path.join(dir, "items", f"{job}-{i:04}"), "wb") as f:
                data = struct.pack(f"<{elements}f", *item(job, i, elements))
                f.write(safetensors("numbers", "F32", [elements], data))


def start(dir, member):
    """The start file of the lease starting now: the members dial the coordinator on its node,
    `coord`, the one node of the partition it runs in; each listens on its own node."""
    pool = json.load(open(os.path.join(dir, "pool.json")))
    names = [m["name"] for m in pool["members"]]
    assert member in names, f"{member} is not a member of the pool"
    start = {
        "format": "mag-start",
        "version": 1,
        "member": member,
        "listen": f"0.0.0.0:{PORT}",
        "pool": pool,
        "authority": open(os.path.join(dir, "certs", "authority.pem")).read(),
        "peers": [
            {"member": m, **({"address": f"coord:{PORT}"} if m == COORDINATOR else {})}
            for m in names
            if m != member
        ],
        "coordinator": COORDINATOR,
        "ledger": os.path.join(dir, "ledger.jsonl"),
        "door": os.path.join(dir, "door.sock"),
        "idle_seconds": 900.0,
        "certificate_file": os.path.join(dir, "certs", f"{member}.pem"),
        "key_file": os.path.join(dir, "certs", f"{member}.key"),
        "state_directory": os.path.join(dir, f"state-{member}"),
    }
    with open(os.path.join(dir, f"{member}.json"), "w") as f:
        json.dump(start, f, indent=2)


def where(place):
    if place == "waiting":
        return "waits"
    if "on" in place:
        d = place["on"]
        return f"on {d['member']}/{d['index']}"
    return "copies on " + ", ".join(f"{d['member']}/{d['index']}" for d in place["copies"])


def placed(path, graph):
    arrangement = json.load(open(path))["submitted"]["arrangement"]
    parts = [p["name"] for p in json.load(open(graph))["parts"]]
    places = ", ".join(f"{p} {where(at)}" for p, at in zip(parts, arrangement["places"]))
    print(f"{arrangement['job']}: {places}")


def back(path):
    """A member with the `sum` of a job that has a tenth of its results in, or more, and not all."""
    status = json.load(open(path))["status"]
    running = {
        p["job"]
        for p in status.get("progress", [])
        if p["of"] <= 10 * p["results"] and p["results"] < p["of"]
    }
    for job in status["pool"]["jobs"]:
        a = job["arrangement"]
        if a["job"] in running and a["places"][1] not in ("waiting",) and "on" in a["places"][1]:
            print(a["places"][1]["on"]["member"])
            return


def progress(path):
    status = json.load(open(path))["status"]
    for p in status.get("progress", []):
        print(f"{p['job']}: {p['results']} of {p['of']} results in")


def results(dir, jobs, items):
    """Each job's result files: one for each item, each the sum worked out here, bit for bit."""
    [elements] = tensor(open(os.path.join(dir, "items", "a-0000"), "rb").read())[2]
    for job in jobs:
        results = os.path.join(dir, f"results-{job}")
        files = sorted(os.listdir(results))
        assert len(files) == items, f"tally-{job}: {len(files)} result files, not {items}"
        for i in range(items):
            got = tensor(open(os.path.join(results, f"sum-{i}.safetensors"), "rb").read())
            want = ("sum", "F32", [], expected(job, i, elements))
            assert got == want, f"tally-{job} item {i}: {got!r}"
        print(f"tally-{job}: {items} results, each the sum worked out here, bit for bit")


def what(change):
    """A change's kind and its fields: a change with no fields, such as the coordinator's `tick`,
    is written as its kind alone."""
    if isinstance(change, str):
        return change, {}
    ((kind, fields),) = change.items()
    return kind, fields


def ledger(dir):
    lines = open(os.path.join(dir, "ledger.jsonl")).read().splitlines()
    return [json.loads(l) for l in lines[1:]]


def counted_once(entries, jobs, items):
    """The ledger's results: one for each job's `sum` and item, each once."""
    counted = Counter()
    for e in entries:
        kind, change = what(e["change"])
        if kind == "result":
            counted[(change["job"], change["part"], change["item"])] += 1
    want = {(job, "sum", i) for job in jobs for i in range(items)}
    assert set(counted) == want, "the results in the ledger are not one for each item"
    assert all(n == 1 for n in counted.values()), "a result is in the ledger twice"
    print(f"ledger: {len(counted)} results, each once")


def check(dir, items, member):
    results(dir, JOBS, items)
    entries = ledger(dir)
    counted_once(entries, [f"tally-{j}" for j in JOBS], items)
    steps = defaultdict(Counter)
    done, gone, before, after = [], None, defaultdict(Counter), defaultdict(Counter)
    leaves = []  # (entry, member) for each leave, of any member
    for n, e in enumerate(entries):
        kind, change = what(e["change"])
        if kind == "step":
            steps[(change["job"], change["part"])][change["device"]["member"]] += 1
            when = before if gone is None else after
            when[(change["job"], change["part"])][change["device"]["member"]] += 1
        elif kind == "done":
            done.append((n, change["job"]))
        elif kind == "leave":
            leaves.append((n, change["device"]["member"]))
            if change["device"]["member"] == member and gone is None:
                gone = n
    jobs = [f"tally-{j}" for j in JOBS]
    for (job, part), by in sorted(steps.items()):
        ran = sum(by.values())
        again = ran - items
        print(
            f"ledger: {job} {part}: {ran} steps ("
            + ", ".join(f"{m} {n}" for m, n in sorted(by.items()))
            + (f"; {again} run again)" if again else ")")
        )
        assert ran >= items
    assert sorted(j for _, j in done) == sorted(jobs), f"done: {done}"
    assert gone is not None, f"{member}'s leave is not in the ledger"
    # Slurm may preempt more than the urgent job asks for: until both jobs were done, the only
    # member to leave was the one meant.
    both_done = max(n for n, _ in done)
    left = sorted({m for n, m in leaves if n < both_done})
    assert left == [member], f"left before both jobs were done: {left}, not [{member!r}]"
    print(f"ledger: until both jobs were done, {member} alone left")
    ran = [part for part, by in before.items() if member in by]
    assert ran, f"{member} ran no step before it left"
    print(f"ledger: both jobs done; {member} ran steps, then left")
    # Its parts went on on other members: the ones it ran before it left, run after by another.
    went_on = [p for p in ran if any(m != member for m in after.get(p, {}))]
    assert went_on, f"no part {member} ran went on on another member after it left"
    for (job, part), by in sorted(after.items()):
        print(
            f"ledger: after it left, {job} {part} ran on "
            + ", ".join(f"{m} ({n})" for m, n in sorted(by.items()))
        )


def gave(dir, log, member):
    """From the lease's log: the first notice its member had, SIGTERM from Slurm, and its program's
    end after it, with status 0, within the member's give_back_seconds; and its leave in the
    ledger."""
    from datetime import datetime

    at = lambda line: datetime.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%S.%fZ")
    lines = open(log).read().splitlines()
    told = next(n for n, l in enumerate(lines) if f"mag-mar {member}: has its notice" in l)
    ended = next(l for l in lines[told:] if f"{member}: mag-mar exited" in l)
    took = (at(ended) - at(lines[told])).total_seconds()
    allowed = MEMBERS[member]
    how = ended.split(": ", 1)[1]
    print(f"{member}: told by Slurm with SIGTERM, its program {how} {took:.2f} s after")
    assert ended.endswith("exited 0"), ended
    assert took <= allowed, f"{took:.2f} s, more than its give_back_seconds, {allowed}"
    lines = open(os.path.join(dir, "ledger.jsonl")).read().splitlines()[1:]
    changes = [what(json.loads(l)["change"]) for l in lines]
    kinds = [k for k, c in changes if c.get("device", {}).get("member") == member]
    assert "leave" in kinds, f"{member}'s leave is not in the ledger: {kinds}"
    print(f"{member}: within its give_back_seconds, {allowed}; its leave in the ledger")


def placed_by(entry):
    """Each job's places as the entry's record leaves them, for the jobs its chosen candidate
    touches: none where nothing moved."""
    record = entry["record"]
    if record.get("chosen") is None:
        return {}
    chosen = record["candidates"][record["chosen"]]
    return {a["job"]: a["places"] for a in chosen["arrangements"]}


def waits(places):
    return all(p == "waiting" for p in places)


def contended(dir, items):
    """contend.sh's run. Each job's results, each once. Its first phase: `tally-b` and `tally-c`
    waited when they were submitted; `tally-a`'s done placed `tally-c`, of twice the priority
    though it came later, and `tally-b` waited on until `tally-c`'s done placed it; no two jobs
    ran at once; and no record holds a squeeze or a stop. Its second: `tally-d`'s arrival stopped
    `holder`."""
    results(dir, {**CONTEND_JOBS, **STOPPING_JOBS}, items)
    entries = ledger(dir)
    counted_once(entries, [f"tally-{j}" for j in {**CONTEND_JOBS, **STOPPING_JOBS}], items)
    holder = next(
        n for n, e in enumerate(entries)
        if what(e["change"])[0] == "submit"
        and e["change"]["submit"]["graph"]["job"]["name"] == HOLDER[0]
    )
    first(dir, entries[:holder])
    stopped(dir, entries, holder)


def first(dir, entries):
    jobs = [f"tally-{j}" for j in CONTEND_JOBS]

    for job in "bc":
        answer = json.load(open(os.path.join(dir, f"submitted-{job}.json")))
        places = answer["submitted"]["arrangement"]["places"]
        assert waits(places), f"tally-{job} was not left waiting when submitted: {places}"
    print("door: tally-b and tally-c were each answered that the job waits")

    submitted, done, steps = {}, {}, defaultdict(list)
    for n, e in enumerate(entries):
        kind, change = what(e["change"])
        if kind == "submit":
            submitted[change["graph"]["job"]["name"]] = n
        elif kind == "done":
            done[change["job"]] = n
        elif kind == "step":
            steps[change["job"]].append(n)
        for c in e["record"]["candidates"]:
            for m in c["moves"]:
                move = m if isinstance(m, str) else next(iter(m))
                assert move not in ("squeeze", "stop"), f"entry {n} holds a {move}: {m}"
    print("ledger: no record holds a squeeze or a stop")
    order = sorted(done, key=done.get)
    assert order == ["tally-a", "tally-c", "tally-b"], f"done in the order {order}"
    print("ledger: done in the order tally-a, tally-c, tally-b")

    on_a = placed_by(entries[done["tally-a"]])
    assert "tally-c" in on_a and not waits(on_a["tally-c"]), f"tally-a's done placed: {on_a}"
    assert waits(on_a.get("tally-b", ["waiting"])), f"tally-a's done placed tally-b: {on_a}"
    on_c = placed_by(entries[done["tally-c"]])
    assert "tally-b" in on_c and not waits(on_c["tally-b"]), f"tally-c's done placed: {on_c}"
    print("ledger: tally-a's done placed tally-c, tally-b waiting; tally-c's done placed tally-b")

    assert max(steps["tally-a"]) < done["tally-a"] < min(steps["tally-c"])
    assert max(steps["tally-c"]) < done["tally-c"] < min(steps["tally-b"])
    print("ledger: no step of one job ran between another's first step and its done")

    # J14's order where tally-a's done freed the devices: p x (60 + w) of each job waiting.
    # Seconds from tally-a's submission.
    at = lambda n: entries[n]["at"] - entries[submitted["tally-a"]]["at"]
    free = at(done["tally-a"])
    for job in jobs:
        print(f"{job}: submitted at {at(submitted[job]):.1f} s, done at {at(done[job]):.1f} s")
    w_b, w_c = free - at(submitted["tally-b"]), free - at(submitted["tally-c"])
    b, c = CONTEND_JOBS["b"] * (60 + w_b), CONTEND_JOBS["c"] * (60 + w_c)
    print(f"at tally-a's done: tally-c 2 x (60 + {w_c:.1f}) = {c:.1f} against tally-b "
          f"1 x (60 + {w_b:.1f}) = {b:.1f}")
    assert c > b, "the run is outside the case it is meant to show: tally-b had aged past tally-c"


def stopped(dir, entries, holder):
    """From `holder`'s submission on: it was placed, running nothing; `tally-d`'s arrival stopped
    it whole and placed `tally-d`, a stop in the record it chose; `holder` waited until
    `tally-d`'s done placed it again; then it was ended."""
    name = HOLDER[0]
    answer = json.load(open(os.path.join(dir, f"submitted-{name}.json")))
    assert not waits(answer["submitted"]["arrangement"]["places"]), f"{name} was not placed"
    print(f"door: {name}, handed no items, was placed")

    submitted, done, steps, ended = {}, {}, defaultdict(list), None
    for n, e in enumerate(entries[holder:], holder):
        kind, change = what(e["change"])
        if kind == "submit":
            submitted[change["graph"]["job"]["name"]] = n
        elif kind == "done":
            done[change["job"]] = n
        elif kind == "step":
            steps[change["job"]].append(n)
        elif kind == "end" and change["job"] == name:
            ended = n
    assert not steps[name], f"{name}, handed no items, ran {len(steps[name])} steps"

    answer = json.load(open(os.path.join(dir, "submitted-d.json")))
    assert not waits(answer["submitted"]["arrangement"]["places"]), "tally-d was left waiting"
    arrival = entries[submitted["tally-d"]]
    record = arrival["record"]
    assert record.get("chosen") is not None, "tally-d's arrival moved nothing"
    chosen = record["candidates"][record["chosen"]]
    moves = [m if isinstance(m, str) else next(iter(m)) for m in chosen["moves"]]
    assert "stop" in moves, f"tally-d's arrival chose no stop: {moves}"
    on_d = placed_by(arrival)
    assert waits(on_d[name]), f"tally-d's arrival left {name}: {on_d[name]}"
    assert not waits(on_d["tally-d"]), "tally-d's arrival did not place it"
    print(f"ledger: tally-d's arrival chose a stop: {name} waits, tally-d placed ({moves})")
    assert min(steps["tally-d"]) > submitted["tally-d"]

    on_done = placed_by(entries[done["tally-d"]])
    assert name in on_done and not waits(on_done[name]), f"tally-d's done placed: {on_done}"
    print(f"ledger: tally-d's done placed {name} again")
    assert ended is not None and ended > done["tally-d"], f"{name} was not ended after"
    at = lambda n: entries[n]["at"] - entries[holder]["at"]
    print(
        f"{name}: submitted at 0.0 s; tally-d submitted at {at(submitted['tally-d']):.1f} s, "
        f"done at {at(done['tally-d']):.1f} s; {name} ended at {at(ended):.1f} s"
    )


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "write":
        write(args[0], int(args[1]), int(args[2]), *args[3:])
    elif command == "start":
        start(args[0], args[1])
    elif command == "placed":
        placed(args[0], args[1])
    elif command == "back":
        back(args[0])
    elif command == "progress":
        progress(args[0])
    elif command == "check":
        check(args[0], int(args[1]), args[2])
    elif command == "gave":
        gave(args[0], args[1], args[2])
    elif command == "contended":
        contended(args[0], int(args[1]))
    else:
        sys.exit(__doc__)
