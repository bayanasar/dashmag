"""The files and the checks of the run on three machines, one CUDA, one ROCm and one MLX: what
the README's commands cannot say in bash. It takes the helpers of `three-containers.py`.

    three-machines.py write DIR ITEMS ADDRESS   start files, pool, graphs, weights and items in DIR
    three-machines.py check DIR ITEMS MEMBER    the results, and the ledger, MEMBER taken back
    three-machines.py chain DIR ADDRESS CAP     start files for the chain's run (M-6): the
                                                workstation and the server, each offer CAP bytes
    three-machines.py loop DIR ADDRESS GRAPH.. workstation=T,L server=T laptop=T
                                                start files and pool for a loop's runs (M-2), one
                                                after the other, each GRAPH one's graph: a copy on
                                                each machine, the learner on the workstation; T
                                                and L the seconds of a copy's step and of the
                                                learner's, measured there

`write` takes the address the coordinator, the workstation, answers at, as every other machine
dials it, and the certificates `certs new DIR/certs workstation server laptop` made. It writes a
directory for each member, and one for the Flex run: its start file, `start.json`, and its two
certificate files under `certs/`. Every path in a start file is relative to that directory, in
which the member is started.
"""

import importlib.util
import json
import math
import os
import random
import shutil
import struct
import sys
from collections import Counter, defaultdict

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "containers", os.path.join(here, "three-containers.py")
)
containers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(containers)
safetensors, tensor, blob = containers.safetensors, containers.tensor, containers.blob

# Each machine, its backend, and how long it takes to give its device back.
MEMBERS = {"workstation": ("cuda", 10.0), "server": ("rocm", 10.0), "laptop": ("mlx", 10.0)}
# The MLP: `split`, then three layers of `linear`, the first two each followed by `relu`, then
# `sum`, over items of ELEMENTS f32. Each layer is pinned to one backend, so one to each machine.
ELEMENTS = 128
LAYERS = [(64, 64, "cuda"), (64, 64, "rocm"), (64, 8, "mlx")]  # inputs, outputs, backend
SEED = 1
# f32's unit roundoff, and f64's.
U32, U64 = 2.0**-24, 2.0**-53


def gamma(k, u=U32):
    """`k` roundings, each at most `u` relative: together at most `γ(k) = k·u / (1 - k·u)`."""
    return k * u / (1 - k * u)


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def item(i):
    """Item `i`: ELEMENTS f32 from -1 to 1, random from SEED and `i`."""
    rng = random.Random(SEED * 1_000_003 + i)
    return [f32(rng.uniform(-1.0, 1.0)) for _ in range(ELEMENTS)]


def weights():
    """Each layer's `W`, its rows, and `b`, as f32: `W` from ±1/√in, `b` from ±0.1."""
    rng = random.Random(SEED)
    layers = []
    for inputs, outputs, _ in LAYERS:
        scale = 1.0 / math.sqrt(inputs)
        w = [[f32(rng.uniform(-scale, scale)) for _ in range(inputs)] for _ in range(outputs)]
        b = [f32(rng.uniform(-0.1, 0.1)) for _ in range(outputs)]
        layers.append((w, b))
    return layers


def f32_file(name, shape, values):
    return safetensors(name, "F32", shape, struct.pack(f"<{len(values)}f", *values))


def offer(member):
    backend, _ = MEMBERS[member]
    return {
        "device": {"member": member, "index": 0},
        "backend": backend,
        # What the pool may place there: the member offers no more than its backend reports.
        "memory_bytes": 1 << 30,
        "tolerances": ["f32"],
        "dtypes": ["f32"],
        "costs": [],
    }


def graph(name, layers, pinned):
    """The MLP's graph, its layers pinned to their backends or, for the Flex run, not."""
    parts = [("split", "split", [], None)]
    for n, ((_, _, backend), files) in enumerate(zip(LAYERS, layers), start=1):
        parts.append((f"layer{n}", "linear", [blob(data) for data in files], backend))
        if n < len(LAYERS):
            parts.append((f"relu{n}", "relu", [], None))
    parts.append(("sum", "sum", [], None))
    rows = {"split": LAYERS[0][0]}
    for n, (_, outputs, _) in enumerate(LAYERS, start=1):
        rows[f"layer{n}"] = rows[f"relu{n}"] = outputs
    bytes = ELEMENTS * 4
    edges = [{"from": "numbers", "to": "split", "dtype": "f32", "bytes": bytes}]
    for (a, *_), (b, *_) in zip(parts, parts[1:]):
        edges.append({"from": a, "to": b, "dtype": "f32", "bytes": 2 * rows[a] * 4})
    edges.append({"from": "sum", "dtype": "f32", "bytes": 4})

    def part(name, unit, weights, backend):
        p = {
            "name": name,
            "unit": {"name": unit, "version": 1},
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 24,
            "weights": weights,
            "tolerance": "f32",
        }
        if pinned and backend:
            p["pin"] = {"backend": backend}
        return p

    return {
        "format": "mag-graph",
        "version": 3,
        "job": {"name": name, "priority": 1},
        "inputs": [{"name": "numbers", "bytes": bytes, "keep": "site"}],
        "parts": [part(*p) for p in parts],
        "chains": [],
        "edges": edges,
    }


def start(member, pool, authority, address, listen="0.0.0.0:7340"):
    return {
        "format": "mag-start",
        "version": 1,
        "member": member,
        "listen": listen,
        "pool": pool,
        "authority": authority,
        "peers": [
            {"member": m, **({"address": address} if m == "workstation" else {})}
            for m in pool_members(pool)
            if m != member
        ],
        "coordinator": "workstation",
        "ledger": "ledger.jsonl",
        "door": "door.sock",
        "idle_seconds": 900.0,
        "certificate_file": f"certs/{member}.pem",
        "key_file": f"certs/{member}.key",
        "state_directory": f"state-{member}",
    }


def pool_members(pool):
    return [m["name"] for m in pool["members"]]


def certificate(dir, member, into):
    """The member's certificate and key, into `into/certs`; the key readable by its owner only."""
    os.makedirs(os.path.join(dir, into, "certs"), exist_ok=True)
    for end in ("pem", "key"):
        shutil.copy(os.path.join(dir, "certs", f"{member}.{end}"), os.path.join(dir, into, "certs"))
    os.chmod(os.path.join(dir, into, "certs", f"{member}.key"), 0o600)


def pool_of(offers, give_back=None):
    """The pool of the members the `offers` are of, each giving its device back in `give_back`
    seconds, or in its own of MEMBERS."""
    offering = {o["device"]["member"] for o in offers}
    return {
        "at": 0.0,
        "members": [
            {"name": m, "trust": "owner", "give_back_seconds": give_back or s}
            for m, (_, s) in MEMBERS.items()
            if m in offering
        ],
        "offers": offers,
        "jobs": [],
        "formats": [],
    }


def start_files(dir, pool, address):
    """DIR/MEMBER for each member of `pool`: its start file and its certificate."""
    with open(os.path.join(dir, "certs", "authority.pem")) as f:
        authority = f.read()
    for member in pool_members(pool):
        certificate(dir, member, member)
        with open(os.path.join(dir, member, "start.json"), "w") as f:
            json.dump(start(member, pool, authority, address), f, indent=2)


def cost(unit, seconds, band):
    """A unit's measured cost: its seconds a step, and how far a step may be from it, relative."""
    return {"unit": unit, "seconds_per_step": seconds, "band": band, "estimate": False}


def write(dir, items, address):
    pool = pool_of([offer(m) for m in sorted(MEMBERS)])
    start_files(dir, pool, address)
    # The Flex run: the workstation alone, its CPU the one device, on loopback.
    flex = dict(
        pool, members=[pool["members"][0]], offers=[dict(offer("workstation"), backend="flex")]
    )
    certificate(dir, "workstation", "flex")
    authority = open(os.path.join(dir, "certs", "authority.pem")).read()
    with open(os.path.join(dir, "flex", "start.json"), "w") as f:
        json.dump(start("workstation", flex, authority, None, "127.0.0.1:7341"), f, indent=2)

    os.makedirs(os.path.join(dir, "weights"), exist_ok=True)
    layers = []
    for n, (w, b) in enumerate(weights(), start=1):
        files = [
            f32_file("w", [len(w), len(w[0])], [v for r in w for v in r]),
            f32_file("b", [len(b)], b),
        ]
        for name, data in zip((f"w{n}", f"b{n}"), files):
            with open(os.path.join(dir, "weights", name), "wb") as f:
                f.write(data)
        layers.append(files)
    for name, pinned in (("mlp", True), ("mlp-flex", False)):
        with open(os.path.join(dir, f"{name}.json"), "w") as f:
            json.dump(graph(name, layers, pinned), f, indent=2)
    os.makedirs(os.path.join(dir, "items"), exist_ok=True)
    for i in range(items):
        with open(os.path.join(dir, "items", f"{i:04}"), "wb") as f:
            f.write(f32_file("numbers", [ELEMENTS], item(i)))


def bound(i, layers):
    """Item `i`'s result as Python works it out in f64, and how far a run in f32 can be from it.

    Each element `e` below bounds the run's distance from the exact value and the f64
    reference's together, so the run is within `e` of the reference.

    - `linear`: each output is `x·Wᵀ + b`, a sum of `in + 1` terms: `in` products and `b`. As
      dash-conformance holds conv2d, a sum of `n` terms computed in f32 in any order, with or
      without fused multiply-adds, is within `γ(n + 1)` times the sum of the terms' absolute
      values, `γ(k) = k·u / (1 - k·u)` and `u = 2^-24` ([`gamma`]), for every `k` with
      `k·u < 1`; `linear` adds `b` after the product, one rounding more, so `γ(in + 2)`. On
      inputs off by `e`, an output is off by `|W|·e` more, and its terms' absolute values are
      at most `(|x| + e)·|W|`. The reference rounds each product to f64, then the sum, once:
      `2^-53` of the products' absolute values and of the sum, more.
    - `relu` moves no two values further apart, and is exact in both.
    - `sum` adds in f64, within `γ(n - 1)` at `u = 2^-53` of the values' absolute values, and
      rounds once to f32: `2^-24` of the sum, or `2^-149` below the normal range. The
      reference's sum is correctly rounded: `2^-53` of it.

    The bound is itself computed in f64, and its own roundings, some `10^-13` of it, are covered
    by multiplying it by `1 + 2^-40`.

    It catches wrong arithmetic: a transposed `W`, a `b` left out, other weights or another unit.
    It is some `10^4` times what a run is off by, so it does not catch a loss of precision such
    as TF32's at these sizes. How the members are started keeps TF32 out, not the bound: on CUDA
    `CUBECL_CUDA_TF32` unset refuses a card that would use it, `0` keeps the products IEEE, and
    `1` runs them in TF32, which nothing checks yet; on the laptop `MLX_ENABLE_TF32=0`.
    """
    half = ELEMENTS // 2
    x = item(i)
    rows = [(x[:half], [0.0] * half), (x[half:], [0.0] * half)]
    for n, (w, b) in enumerate(layers):
        out = []
        for xs, es in rows:
            ys, fs = [], []
            for wr, bj in zip(w, b):
                y = math.fsum([a * c for a, c in zip(xs, wr)] + [bj])
                terms = sum((abs(a) + e) * abs(c) for a, c, e in zip(xs, wr, es)) + abs(bj)
                carried = sum(abs(c) * e for c, e in zip(wr, es))
                ys.append(y)
                fs.append(carried + gamma(len(xs) + 2) * terms + U64 * (terms + abs(y)))
            if n < len(layers) - 1:
                ys = [max(y, 0.0) for y in ys]
            out.append((ys, fs))
        rows = out
    ys = [y for r, _ in rows for y in r]
    es = [e for _, r in rows for e in r]
    s = math.fsum(ys)
    added = sum(es) + gamma(len(ys) - 1, U64) * sum(abs(y) + e for y, e in zip(ys, es))
    return s, (added + U32 * (abs(s) + added) + 2.0**-149 + U64 * abs(s)) * (1 + 2.0**-40)


def results(dir, job, part, items):
    out = []
    for i in range(items):
        path = os.path.join(dir, f"results-{job}", f"{part}-{i}.safetensors")
        name, dtype, shape, data = tensor(open(path, "rb").read())
        assert (dtype, shape) == ("F32", []), (job, i, dtype, shape)
        out.append(struct.unpack("<f", data)[0])
    return out


def check(dir, items, member):
    layers = weights()
    got = results(dir, "mlp", "sum", items)
    flex = results(dir, "mlp-flex", "sum", items)
    same = worst = worst_python = 0.0
    for i in range(items):
        python, e = bound(i, layers)
        # Each run within `e` of the reference, so the two within `2e` of each other.
        assert abs(flex[i] - python) <= e, f"item {i}: Flex {flex[i]} is off {python} by over {e}"
        assert abs(got[i] - python) <= e, f"item {i}: {got[i]} is off {python} by over {e}"
        assert abs(got[i] - flex[i]) <= 2 * e, f"item {i}: {got[i]} against Flex {flex[i]}"
        same += got[i] == flex[i]
        worst = max(worst, abs(got[i] - flex[i]) / (2 * e))
        worst_python = max(worst_python, abs(got[i] - python) / e)
    print(
        f"mlp: {items} results, each within its bound of the Flex run's and of Python's in f64; "
        f"{int(same)} the Flex run's bit for bit; the largest difference {worst:.1e} of its bound, "
        f"and from Python's {worst_python:.1e} of its own"
    )

    lines = open(os.path.join(dir, "workstation", "ledger.jsonl")).read().splitlines()
    entries = [json.loads(l) for l in lines[1:]]
    counted = Counter()
    steps = defaultdict(Counter)
    left, joined, before = None, [], 0
    for e in entries:
        ((kind, change),) = e["change"].items()
        if kind == "result":
            counted[(change["job"], change["part"], change["item"])] += 1
        elif kind == "step":
            steps[(change["job"], change["part"])][change["device"]["member"]] += 1
        elif kind == "leave" and change["device"]["member"] == member and left is None:
            left, before = len(joined), len(counted)
        elif kind == "join":
            joined.append(change["offer"]["device"]["member"])
    assert set(counted) == {("mlp", "sum", i) for i in range(items)}, "not one result for each item"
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
    for n, (_, _, backend) in enumerate(LAYERS, start=1):
        on = {m for m in steps[("mlp", f"layer{n}")]}
        want = {m for m, (b, _) in MEMBERS.items() if b == backend}
        assert on == want, f"layer{n} ran on {on}, not on its {backend} machine"
    print("ledger: each layer ran on its own machine's kind only")
    assert left is not None and 0 < before < items, f"{member} did not leave while mlp ran"
    assert member in joined[left:], f"{member} did not join again"
    print(f"ledger: {member} left with {before} of {items} results in, and joined again")


# The chain's run: each member's stated step of `resnet18-piece`, the whole model's step as
# measured alone on its card in M-1 (items a second), over the chain's ten pieces.
CHAIN_RATES = {"workstation": 113.6, "server": 20.3}


def chain(dir, address, cap):
    """Start files for the chain's run in DIR/workstation and DIR/server, each offer of CAP bytes.

    The cap is what the loop is told a device holds, set to force a division; nothing limits what
    a member allocates. Each offer states the piece's cost, so that the fastest is filled first.
    """
    piece = {"name": "resnet18-piece", "version": 1}
    offers = []
    for m in sorted(CHAIN_RATES):
        costs = [cost(piece, 1.0 / CHAIN_RATES[m] / 10, 1.0)]
        offers.append(dict(offer(m), memory_bytes=cap, costs=costs))
    start_files(dir, pool_of(offers), address)


def loop(dir, address, graphs, seconds):
    """Start files for a loop's runs on the three machines, and its pool as DIR/pool.json, for
    `mag plan` before a member runs. `graphs` are the graphs (M-2) of the runs the pool is given,
    one after the other: in each the part whose copies make the results, and the learner that takes
    them, the same two units in all.

    The offers' memory places the loop: one copy's on each machine, and on the workstation the
    learner's too, each the most that a graph says of it, so that the learner has room there alone
    and no machine has room for a second copy. `seconds` has each machine's measured seconds a
    step, the copy's and then, on the workstation, the learner's: by them the pool sets how much
    each copy does, and which would make its results too old. A copy's step may take half as long
    again as stated, since samples end early or late, and the learner's twice as long.

    A member told to leave has 30 s, longer than any step of M-2's run, so that it ends the one
    it is in.
    """
    marked = {"replicable": [], "atomic": []}
    for graph in graphs:
        with open(graph) as f:
            parts = json.load(f)["parts"]
        for mark, found in marked.items():
            (part,) = [p for p in parts if p["mark"] == mark]
            found.append(part)
    for found in marked.values():
        if any(p["unit"] != found[0]["unit"] for p in found):
            sys.exit(f"not one loop's graphs: {[p['unit']['name'] for p in found]}")
    copy, learner = (max(found, key=lambda p: p["memory_bytes"]) for found in marked.values())
    offers = []
    for m in sorted(MEMBERS):
        on = [copy, learner] if m == "workstation" else [copy]
        if len(seconds.get(m, [])) != len(on):
            sys.exit(f"{m}: wants the seconds of {' and '.join(p['name'] for p in on)}")
        costs = [cost(p["unit"], s, band) for p, s, band in zip(on, seconds[m], (0.5, 1.0))]
        memory = sum(p["memory_bytes"] for p in on)
        offers.append(dict(offer(m), memory_bytes=memory, tolerances=["f32", "bf16"], costs=costs))
    pool = pool_of(offers, give_back=30.0)
    start_files(dir, pool, address)
    with open(os.path.join(dir, "pool.json"), "w") as f:
        json.dump({"format": "mag-pool", "version": 2, **pool}, f, indent=2)


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "write":
        write(args[0], int(args[1]), args[2])
    elif command == "check":
        check(args[0], int(args[1]), args[2])
    elif command == "chain":
        chain(args[0], args[1], int(args[2]))
    elif command == "loop":
        machines = tuple(f"{m}=" for m in MEMBERS)
        named = [arg.split("=") for arg in args[2:] if arg.startswith(machines)]
        graphs = [arg for arg in args[2:] if not arg.startswith(machines)]
        loop(args[0], args[1], graphs, {m: [float(s) for s in v.split(",")] for m, v in named})
    else:
        sys.exit(__doc__)
