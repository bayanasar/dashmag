"""The files and the checks of `three-containers.sh`: what the script cannot say in bash.

    three-containers.py write DIR ITEMS ELEMENTS   start files, pool, graphs and items in DIR
    three-containers.py placed SUBMITTED GRAPH     prints where the job's parts are placed
    three-containers.py back STATUS                the member to take back, or nothing yet
    three-containers.py progress STATUS            prints each job's results in
    three-containers.py check DIR ITEMS MEMBER     the results and the ledger, or it fails
    three-containers.py released DIR ITEMS         `release` and `reuse`, with `rented`, or it fails
"""

import hashlib
import json
import os
import random
import struct
import sys
from collections import Counter, defaultdict

MEMBERS = {"workstation": 5.0, "server": 10.0, "laptop": 2.0}
# A fourth machine, rented, trusted only at `outside`, that joins once the three jobs are done.
RENTED = "rented"
RENTED_GIVE_BACK_SECONDS = 5.0
JOBS = {"a": 7, "b": 11}
# Seconds a step of each unit takes on each machine's CPU, as if timed: the laptop splits
# fastest, the server sums fastest, so each job's two parts are placed on two machines.
COSTS = {
    "workstation": {"split": 0.002, "sum": 0.002, "linear": 0.002, "relu": 0.001},
    "server": {"split": 0.004, "sum": 0.001, "linear": 0.003, "relu": 0.001},
    "laptop": {"split": 0.001, "sum": 0.004, "linear": 0.001, "relu": 0.001},
    # The fastest at both: only the guard keeps `site` data off it.
    RENTED: {"split": 0.0005, "sum": 0.0005},
}
# `release`: `split` reads `site` data and releases what it gives to `outside`, and `sum`, pinned to
# `rented`, takes it there. Its items are of their own, above every tally's, so no result of it is
# a blob the pool already keeps at `site`.
RELEASE_ITEMS = 200
# The MLP job, `mlp`: `split`, then three layers, each `linear` and the first two `relu` after
# it, then `sum`, over items of MLP_ELEMENTS f32. Its weights are random from SEED, small
# integers, and so are its items: every product and every sum along the way is an integer below
# 2^24, which f32 holds exactly in any order of adding, so each result is worked out here bit for
# bit.
MLP_ELEMENTS = 64
LAYERS = [(32, 16), (16, 16), (16, 4)]  # each layer's inputs and outputs
SEED = 1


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
    """Item `i` of `job`: multiples of 1/8, so every sum is exact in f64. `release`'s are each
    1000 more, and the one of `reuse` 2000 more."""
    m, above = {"release": (13, 1000.0), "reuse": (17, 2000.0)}.get(job, (JOBS.get(job), 0.0))
    return [((k * m + i * 13) % 1000) / 8.0 + above for k in range(elements)]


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


def mlp_item(i):
    """Item `i` of `mlp`: integers from 0 to 7, random from SEED and `i`."""
    rng = random.Random(SEED * 1_000_003 + i)
    return [float(rng.randint(0, 7)) for _ in range(MLP_ELEMENTS)]


def mlp_weights():
    """Each layer's `W`, its rows, and `b`: integers from -1 to 1, and from -2 to 2."""
    rng = random.Random(SEED)
    layers = []
    for inputs, outputs in LAYERS:
        w = [[float(rng.randint(-1, 1)) for _ in range(inputs)] for _ in range(outputs)]
        b = [float(rng.randint(-2, 2)) for _ in range(outputs)]
        layers.append((w, b))
    return layers


def mlp_expected(i, layers):
    """What `mlp` gives for item `i`: each step in integers, exact."""
    half = MLP_ELEMENTS // 2
    x = mlp_item(i)
    rows = [x[:half], x[half:]]
    for n, (w, b) in enumerate(layers):
        rows = [[sum(a * c for a, c in zip(row, wr)) + bi for wr, bi in zip(w, b)] for row in rows]
        if n < len(layers) - 1:
            rows = [[max(v, 0.0) for v in row] for row in rows]
    total = sum(v for row in rows for v in row)
    assert abs(total) < 1 << 24 and total == int(total)
    return struct.pack("<f", total)


def f32_file(name, shape, values):
    return safetensors(name, "F32", shape, struct.pack(f"<{len(values)}f", *values))


def blob(data):
    return {"hash": "sha256:" + hashlib.sha256(data).hexdigest(), "bytes": len(data), "keep": "site"}


def write_mlp(dir, items):
    """`mlp`'s graph, its weights, each a file of one tensor in `weights/`, and its items."""
    os.makedirs(os.path.join(dir, "weights"), exist_ok=True)
    parts = [("split", "split", [])]
    for n, (w, b) in enumerate(mlp_weights(), start=1):
        files = [(f"w{n}", f32_file("w", [len(w), len(w[0])], [v for r in w for v in r]))]
        files.append((f"b{n}", f32_file("b", [len(b)], b)))
        for name, data in files:
            with open(os.path.join(dir, "weights", name), "wb") as f:
                f.write(data)
        parts.append((f"layer{n}", "linear", [blob(data) for _, data in files]))
        if n < len(LAYERS):
            parts.append((f"relu{n}", "relu", []))
    parts.append(("sum", "sum", []))
    # What each part gives: the split's two rows, each layer's two rows of its outputs.
    rows = {"split": LAYERS[0][0]}
    for n, (_, outputs) in enumerate(LAYERS, start=1):
        rows[f"layer{n}"] = rows[f"relu{n}"] = outputs
    bytes = MLP_ELEMENTS * 4
    edges = [{"from": "numbers", "to": "split", "dtype": "f32", "bytes": bytes}]
    for (a, _, _), (b, _, _) in zip(parts, parts[1:]):
        edges.append({"from": a, "to": b, "dtype": "f32", "bytes": 2 * rows[a] * 4})
    edges.append({"from": "sum", "dtype": "f32", "bytes": 4})
    graph = {
        "format": "mag-graph",
        "version": 2,
        "job": {"name": "mlp", "priority": 1},
        "inputs": [{"name": "numbers", "bytes": bytes, "keep": "site"}],
        "parts": [
            {
                "name": name,
                "unit": {"name": unit, "version": 1},
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 1 << 24,
                "weights": weights,
                "tolerance": "exact",
            }
            for name, unit, weights in parts
        ],
        "chains": [],
        "edges": edges,
    }
    with open(os.path.join(dir, "mlp.json"), "w") as f:
        json.dump(graph, f, indent=2)
    for i in range(items):
        with open(os.path.join(dir, "items", f"mlp-{i:04}"), "wb") as f:
            f.write(f32_file("numbers", [MLP_ELEMENTS], mlp_item(i)))


def write(dir, items, elements):
    authority = open(os.path.join(dir, "certs", "authority.pem")).read()
    pool = {
        "at": 0.0,
        "members": [
            {"name": m, "trust": "owner", "give_back_seconds": s} for m, s in MEMBERS.items()
        ]
        + [
            {
                "name": RENTED,
                "trust": "outside",
                "give_back_seconds": RENTED_GIVE_BACK_SECONDS,
            }
        ],
        "offers": [offer(m) for m in sorted([*MEMBERS, RENTED])],
        "jobs": [],
        "formats": [],
    }
    everyone = [*MEMBERS, RENTED]
    for member in everyone:
        start = {
            "format": "mag-start",
            "version": 1,
            "member": member,
            "listen": "0.0.0.0:7340",
            "pool": pool,
            "authority": authority,
            "peers": [
                {"member": m, **({"address": "workstation:7340"} if m == "workstation" else {})}
                for m in everyone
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
    write_mlp(dir, items)
    write_release(dir, elements)


def write_release(dir, elements):
    """`release`'s graph and items, and `reuse`'s graph and its one item."""
    bytes = elements * 4
    part = lambda name, unit, weights, pin: {
        "name": name,
        "unit": {"name": unit, "version": 1},
        "mark": "atomic",
        "step": "item",
        "memory_bytes": 1 << 24,
        "weights": weights,
        "tolerance": "exact",
        **({"pin": {"member": pin}} if pin else {}),
    }
    release = {
        "format": "mag-graph",
        "version": 2,
        "job": {"name": "release", "priority": 1},
        "inputs": [{"name": "numbers", "bytes": bytes, "keep": "site"}],
        "parts": [part("split", "split", [], None), part("sum", "sum", [], RENTED)],
        "chains": [],
        "edges": [
            {"from": "numbers", "to": "split", "dtype": "f32", "bytes": bytes},
            {"from": "split", "to": "sum", "dtype": "f32", "bytes": bytes, "release": "outside"},
            {"from": "sum", "dtype": "f32", "bytes": 4},
        ],
    }
    # `reuse` names as a weight `tally-a`'s first result, computed from `site` data and never
    # released, and is pinned to `rented`: it waits, as the guard keeps it off. Its item is kept
    # at `outside`, so the weight alone keeps it off. It never runs: `sum` takes no weights.
    weight = {
        "hash": "sha256:" + hashlib.sha256(expected("a", 0, elements)).hexdigest(),
        "bytes": 4,
        "keep": "site",
    }
    reuse = {
        "format": "mag-graph",
        "version": 2,
        "job": {"name": "reuse", "priority": 1},
        "inputs": [{"name": "numbers", "bytes": bytes, "keep": "outside"}],
        "parts": [part("use", "sum", [weight], RENTED)],
        "chains": [],
        "edges": [
            {"from": "numbers", "to": "use", "dtype": "f32", "bytes": bytes},
            {"from": "use", "dtype": "f32", "bytes": 4},
        ],
    }
    for name, graph in [("release", release), ("reuse", reuse)]:
        with open(os.path.join(dir, f"{name}.json"), "w") as f:
            json.dump(graph, f, indent=2)
    for job, n in [("release", RELEASE_ITEMS), ("reuse", 1)]:
        for i in range(n):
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


def placed(path, graph):
    arrangement = json.load(open(path))["submitted"]["arrangement"]
    parts = [p["name"] for p in json.load(open(graph))["parts"]]
    places = arrangement["places"]
    if all(at == "waiting" for at in places):
        print(f"{arrangement['job']}: waits for a device")
        return
    on = lambda at: "waits" if at == "waiting" else f"on {where(at)}"
    places = ", ".join(f"{p} {on(at)}" for p, at in zip(parts, places))
    print(f"{arrangement['job']}: {places}")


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
        if job not in jobs or not job.startswith("tally-"):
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
    layers = mlp_weights()
    results = os.path.join(dir, "results-mlp")
    files = sorted(os.listdir(results))
    assert len(files) == items, f"mlp: {len(files)} result files, not {items}"
    for i in range(items):
        got = tensor(open(os.path.join(results, f"sum-{i}.safetensors"), "rb").read())
        want = ("sum", "F32", [], mlp_expected(i, layers))
        assert got == want, f"mlp item {i}: {got!r}, not {want!r}"
    print(f"mlp: {items} results, each the MLP worked out here, bit for bit")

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
            after[(change["job"], change["part"])][change["device"]["member"]] += 1
        if kind == "result":
            counted[(change["job"], change["part"], change["item"])] += 1
        elif kind == "step":
            steps[(change["job"], change["part"])][change["device"]["member"]] += 1
        elif kind == "done":
            done.append(change["job"])
        elif kind == "leave":
            left.append(change["device"]["member"])
            if change["device"]["member"] == member and gone is None:
                gone = n
    jobs = [f"tally-{j}" for j in JOBS] + ["mlp"]
    want = {(job, "sum", i) for job in jobs for i in range(items)}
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
    assert sorted(done) == sorted(jobs), f"done: {done}"
    assert member in left, f"{member}'s leave is not in the ledger"
    took_part = any(member in by for by in steps.values())
    assert took_part, f"{member} ran no step before it was taken back"
    assert all(member not in by for by in after.values()), f"{member} ran a step after it left"
    print(f"ledger: the three jobs done; {member} ran steps, then left, and ran none after")
    for (job, part), by in sorted(after.items()):
        print(
            f"ledger: after it left, {job} {part} ran on "
            + ", ".join(f"{m} ({n})" for m, n in sorted(by.items()))
        )


def released(dir, items):
    """`release` ran its `sum` on `rented` alone and its `split` never there, its results bit for
    bit; `reuse` was held off `rented` by the guard, for its weight, and never ran."""
    [elements] = tensor(open(os.path.join(dir, "items", "a-0000"), "rb").read())[2]
    results = os.path.join(dir, "results-release")
    assert len(os.listdir(results)) == items, f"release: not {items} result files"
    for i in range(items):
        got = tensor(open(os.path.join(results, f"sum-{i}.safetensors"), "rb").read())
        want = ("sum", "F32", [], expected("release", i, elements))
        assert got == want, f"release item {i}: {got!r}"
    print(f"release: {items} results, each the sum worked out here, bit for bit")

    lines = open(os.path.join(dir, "ledger.jsonl")).read().splitlines()
    entries = [json.loads(l) for l in lines[1:]]
    joined = None
    steps = defaultdict(Counter)
    counted = Counter()
    guarded = False
    for e in entries:
        (kind, change), = e["change"].items()
        if kind == "join" and change["offer"]["device"]["member"] == RENTED:
            joined = change.get("member")
        elif kind == "submit" and change["graph"]["job"]["name"] == "release":
            [edge] = [x for x in change["graph"]["edges"] if x["from"] == "split"]
            assert edge.get("release") == "outside", f"release's edge out of split: {edge}"
            print("ledger: release's submission releases split's output to outside")
        elif kind == "submit" and change["graph"]["job"]["name"] == "reuse":
            removed = [c.get("removed") for c in e["record"]["candidates"]]
            guarded = any(
                r
                and "guard" in r
                and r["guard"]["part"] == "use"
                and r["guard"]["device"]["member"] == RENTED
                and (r["guard"]["keep"], r["guard"]["trust"]) == ("site", "outside")
                for r in removed
            )
            assert all(p == "waiting" for p in arrangement(e["record"], "reuse")), "reuse placed"
        elif kind == "step" and change["job"] in ("release", "reuse"):
            steps[(change["job"], change["part"])][change["device"]["member"]] += 1
        elif kind == "result" and change["job"] == "release":
            assert change["member"] == RENTED, f"a result of release from {change['member']}"
            counted[change["item"]] += 1
    assert joined is not None, f"{RENTED}'s join is not in the ledger"
    assert joined["trust"] == "outside", f"{RENTED} recorded at {joined['trust']}"
    print(f"ledger: {RENTED} joined, recorded at outside")
    assert set(steps[("release", "sum")]) == {RENTED}, f"release sum: {steps[('release', 'sum')]}"
    assert RENTED not in steps[("release", "split")], "release split ran on rented"
    assert sum(steps[("release", "split")].values()) >= items
    print(
        "ledger: release split ran on "
        + ", ".join(f"{m} ({n})" for m, n in sorted(steps[("release", "split")].items()))
        + f"; sum on {RENTED} alone ({steps[('release', 'sum')][RENTED]})"
    )
    assert set(counted) == set(range(items)) and all(n == 1 for n in counted.values())
    print(f"ledger: {items} results of release, each once, from {RENTED}")
    assert guarded, "no record removes rented for reuse's weight, by the guard"
    assert not any(job == "reuse" for job, _ in steps), "reuse ran a step"
    print(f"ledger: reuse held off {RENTED} by the guard, for its weight kept at site; never ran")


def arrangement(record, job):
    """The places the chosen candidate of `record` gives `job`: none when none is chosen."""
    if record.get("chosen") is None:
        return []
    chosen = record["candidates"][record["chosen"]]
    [places] = [a["places"] for a in chosen["arrangements"] if a["job"] == job] or [[]]
    return places


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "write":
        write(args[0], int(args[1]), int(args[2]))
    elif command == "placed":
        placed(args[0], args[1])
    elif command == "back":
        back(args[0])
    elif command == "progress":
        progress(args[0])
    elif command == "check":
        check(args[0], int(args[1]), args[2])
    elif command == "released":
        released(args[0], int(args[1]))
    else:
        sys.exit(__doc__)
