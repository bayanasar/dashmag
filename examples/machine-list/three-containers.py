"""The files and the checks of `three-containers.sh`: what the script cannot say in bash.

    three-containers.py write DIR ITEMS ELEMENTS   start files, pool, graphs and items in DIR
    three-containers.py placed SUBMITTED           prints where the job is placed
    three-containers.py back STATUS                the member to take back, or nothing yet
    three-containers.py progress STATUS            prints each job's results in
    three-containers.py check DIR ITEMS MEMBER     the results and the ledger, or it fails
"""

import json
import os
import struct
import sys
from collections import Counter, defaultdict

MEMBERS = {"workstation": 5.0, "server": 10.0, "laptop": 2.0}
JOBS = {"a": 7, "b": 11}
# Seconds a step of each unit takes on each machine's CPU, as if timed: the laptop splits
# fastest, the server sums fastest, so each job's two parts are placed on two machines.
COSTS = {
    "workstation": {"split": 0.002, "sum": 0.002},
    "server": {"split": 0.004, "sum": 0.001},
    "laptop": {"split": 0.001, "sum": 0.004},
}


def offer(member):
    return {
        "device": {"member": member, "index": 0},
        "backend": "flex",
        "memory_bytes": 1 << 30,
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
    """Item `i` of `job`: multiples of 1/8, so every sum is exact in f64."""
    m = JOBS[job]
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


def write(dir, items, elements):
    authority = open(os.path.join(dir, "certs", "authority.pem")).read()
    pool = {
        "at": 0.0,
        "members": [
            {"name": m, "trust": "owner", "give_back_seconds": s} for m, s in MEMBERS.items()
        ],
        "offers": [offer(m) for m in sorted(MEMBERS)],
        "jobs": [],
        "formats": [],
    }
    for member in MEMBERS:
        start = {
            "format": "mag-start",
            "version": 1,
            "member": member,
            "listen": "0.0.0.0:7340",
            "pool": pool,
            "authority": authority,
            "peers": [
                {"member": m, **({"address": "workstation:7340"} if m == "workstation" else {})}
                for m in MEMBERS
                if m != member
            ],
            "coordinator": "workstation",
            "ledger": "/w/ledger.jsonl",
            "door": "/w/door.sock",
            "idle_seconds": 900.0,
            "certificate_file": f"/w/certs/{member}.pem",
            "key_file": f"/w/certs/{member}.key",
            "state_directory": f"/w/state-{member}",
        }
        with open(os.path.join(dir, f"{member}.json"), "w") as f:
            json.dump(start, f, indent=2)
    bytes = elements * 4
    for job in JOBS:
        part = lambda name: {
            "name": name,
            "unit": {"name": name, "version": 1},
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 24,
            "weights": [],
            "tolerance": "exact",
        }
        graph = {
            "format": "mag-graph",
            "version": 2,
            "job": {"name": f"tally-{job}", "priority": 1},
            "inputs": [{"name": "numbers", "bytes": bytes, "keep": "site"}],
            "parts": [part("split"), part("sum")],
            "chains": [],
            "edges": [
                {"from": "numbers", "to": "split", "dtype": "f32", "bytes": bytes},
                {"from": "split", "to": "sum", "dtype": "f32", "bytes": bytes},
                {"from": "sum", "dtype": "f32", "bytes": 4},
            ],
        }
        with open(os.path.join(dir, f"tally-{job}.json"), "w") as f:
            json.dump(graph, f, indent=2)
        os.makedirs(os.path.join(dir, "items"), exist_ok=True)
        for i in range(items):
            with open(os.path.join(dir, "items", f"{job}-{i:04}"), "wb") as f:
                data = struct.pack(f"<{elements}f", *item(job, i, elements))
                f.write(safetensors("numbers", "F32", [elements], data))


def where(place):
    if place == "waiting":
        return "waiting"
    if "on" in place:
        d = place["on"]
        return f"{d['member']}/{d['index']}"
    return "copies on " + ", ".join(f"{d['member']}/{d['index']}" for d in place["copies"])


def members_of(place):
    if place == "waiting":
        return []
    if "on" in place:
        return [place["on"]["member"]]
    return [d["member"] for d in place["copies"]]


def arrangements(status):
    return {j["arrangement"]["job"]: j["arrangement"]["places"] for j in status["pool"]["jobs"]}


def placed(path):
    arrangement = json.load(open(path))["submitted"]["arrangement"]
    places = arrangement["places"]
    print(f"{arrangement['job']}: split on {where(places[0])}, sum on {where(places[1])}")


def running(status):
    """The jobs with a tenth of their results in, or more, and not all."""
    return {
        p["job"]
        for p in status.get("progress", [])
        if p["of"] <= 10 * p["results"] and p["results"] < p["of"]
    }


def back(path):
    status = json.load(open(path))["status"]
    jobs = running(status)
    for job, places in sorted(arrangements(status).items()):
        if job not in jobs:
            continue
        # The part that makes the results, `sum`: it has items left to run, which go on
        # elsewhere once its member is taken back.
        for m in members_of(places[1]):
            if m != "workstation":
                print(m)
                return


def progress(path):
    status = json.load(open(path))["status"]
    for p in status.get("progress", []):
        print(f"{p['job']}: {p['results']} of {p['of']} results in")


def check(dir, items, member):
    [elements] = tensor(open(os.path.join(dir, "items", "a-0000"), "rb").read())[2]
    for job in JOBS:
        results = os.path.join(dir, f"results-{job}")
        files = sorted(os.listdir(results))
        assert len(files) == items, f"tally-{job}: {len(files)} result files, not {items}"
        for i in range(items):
            got = tensor(open(os.path.join(results, f"sum-{i}.safetensors"), "rb").read())
            want = ("sum", "F32", [], expected(job, i, elements))
            assert got == want, f"tally-{job} item {i}: {got!r}"
        print(f"tally-{job}: {items} results, each the sum worked out here, bit for bit")

    lines = open(os.path.join(dir, "ledger.jsonl")).read().splitlines()
    entries = [json.loads(l) for l in lines[1:]]
    counted = Counter()
    steps = defaultdict(Counter)
    done, left = [], []
    gone = None  # where in the ledger the member left
    after = defaultdict(Counter)  # who ran each part's steps after it left
    for n, e in enumerate(entries):
        (kind, change), = e["change"].items()
        if kind == "step" and gone is not None:
            after[(change["job"], change["part"])][change["member"]] += 1
        if kind == "result":
            counted[(change["job"], change["part"], change["item"])] += 1
        elif kind == "step":
            steps[(change["job"], change["part"])][change["member"]] += 1
        elif kind == "done":
            done.append(change["job"])
        elif kind == "leave":
            left.append(change["device"]["member"])
            if change["device"]["member"] == member and gone is None:
                gone = n
    want = {(f"tally-{j}", "sum", i) for j in JOBS for i in range(items)}
    assert set(counted) == want, "the results in the ledger are not one for each item"
    assert all(n == 1 for n in counted.values()), "a result is in the ledger twice"
    print(f"ledger: {len(counted)} results, each once")
    for (job, part), by in sorted(steps.items()):
        ran = sum(by.values())
        again = ran - items
        print(
            f"ledger: {job} {part}: {ran} steps ("
            + ", ".join(f"{m} {n}" for m, n in sorted(by.items()))
            + (f"; {again} run again)" if again else ")")
        )
        assert ran >= items
    assert sorted(done) == [f"tally-{j}" for j in JOBS], f"done: {done}"
    assert member in left, f"{member}'s leave is not in the ledger"
    took_part = any(member in by for by in steps.values())
    assert took_part, f"{member} ran no step before it was taken back"
    assert all(member not in by for by in after.values()), f"{member} ran a step after it left"
    print(f"ledger: both jobs done; {member} ran steps, then left, and ran none after")
    for (job, part), by in sorted(after.items()):
        print(
            f"ledger: after it left, {job} {part} ran on "
            + ", ".join(f"{m} ({n})" for m, n in sorted(by.items()))
        )


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "write":
        write(args[0], int(args[1]), int(args[2]))
    elif command == "placed":
        placed(args[0])
    elif command == "back":
        back(args[0])
    elif command == "progress":
        progress(args[0])
    elif command == "check":
        check(args[0], int(args[1]), args[2])
    else:
        sys.exit(__doc__)
