"""Where a run's throughput went, on a virtual clock: a model of one loop's pacing, not the pool.

    python3 pacing.py LEDGER RESULTS JOB MEMBER=TOKENS_PER_SECOND...

LEDGER, RESULTS and JOB are what `rollout-learn report` takes, and the rates each member's alone.
The seconds of the items and of the learner's steps, their own work without a wait, are drawn from
the run's; each other member's time from one item to the next, where the pacing did not hold it, is
its mean there. No number is fitted. A member has one device and one copy, which has one item at a
time; the learner shares its member's device with a copy, in turn. Not modelled: a result's way, in
which its copy may have a second item, and a copy's share (`share` of mag-mar's coordinator), which
bounds nothing here.

Printed: how often the copy beside the learner took the device first as both wanted it, from the
ledger; then the share of the members' rates alone that the model makes, as the run was and with one
thing changed; with no copy beside the learner, the share of the other members' rates.
"""

import collections
import glob
import heapq
import json
import random
import struct
import sys

DRAWS = 100


def row(path):
    """The numbers of a result's one f32 tensor."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        f.read(size)
        data = f.read()
    return struct.unpack(f"<{len(data) // 4}f", data)


def read(ledger, job):
    """The copies' steps by member, those of them whose result was counted, and the learner's, each
    as (began, ended, item); the learner's member; and the run's K and staleness."""
    copies, learner, on = collections.defaultdict(list), [], None
    counted, graph = collections.defaultdict(dict), None
    with open(ledger) as f:
        for line in f:
            entry = json.loads(line)
            change = entry.get("change")
            if not isinstance(change, dict):  # A tick is a word alone.
                continue
            if "submit" in change and change["submit"]["graph"]["job"]["name"] == job:
                # The last submission of the name is the one the results are of.
                graph = change["submit"]["graph"]
                copies, learner, on = collections.defaultdict(list), [], None
                counted = collections.defaultdict(dict)
            step, result = change.get("step"), change.get("result")
            if step and step["job"] == job:
                at = entry["at"]
                ran = (at - step["seconds"], at, step["item"])
                if step["part"] == "learn":
                    learner.append(ran)
                    on = step["device"]["member"]
                else:
                    copies[step["device"]["member"]].append(ran)
            if result and result["job"] == job and result["part"] == "rollout":
                # Of an item run twice, the run that counted is its member's last before the result.
                m, item = result["member"], result["item"]
                counted[m].update({item: s for s in copies[m] if s[2] == item})
    if graph is None:
        sys.exit(f"{ledger} has no job {job}")
    (take,) = [e for e in graph["edges"] if e.get("take")]
    for steps in copies.values():
        steps.sort()
    counts = {m: runs for m, runs in counted.items() if runs}
    return copies, counts, sorted(learner), on, take["take"], take["stale"]


def free(steps, copies, counts, learner, k):
    """The mean seconds from an item to the next where fewer than K were out or waiting."""
    every = [s for m in copies.values() for s in m]
    made = [s for m in counts.values() for s in m.values()]
    gaps = []
    for (_, ended, _), (began, _, _) in zip(steps, steps[1:]):
        out = sum(a <= ended < b for a, b, _ in every)
        waiting = sum(b <= ended for _, b, _ in made) - k * sum(a <= ended for a, _, _ in learner)
        if out + waiting < k and began - ended < 5:
            gaps.append(max(0, began - ended))
    return sum(gaps) / max(1, len(gaps))


def race(copies, learner, on):
    """Of the learner's steps that began as the copy beside it ended, those the copy went before,
    and the seconds that cost."""
    both, lost = 0, []
    for began, ended, _ in learner:
        if any(abs(c[1] - began) < 0.15 for c in copies[on]):
            both += 1
            before = [c for c in copies[on] if abs(c[0] - began) < 0.3 and c[1] < ended]
            lost += [c[1] - began for c in before[:1]]
    return both, len(lost), sum(lost)


def model(seconds, work, between, on, k, stale, items, seed, learner_first):
    """The seconds each member works on its items and the seconds the loop takes. Unless it is
    `learner_first`, the copy on the learner's device goes before it where that copy's own result
    filled the batch: it has its next item by then, and the learner is still to hear of its batch.
    """
    draw, now, events, serial = random.Random(seed), 0.0, [], 0
    out, made, idle = dict.fromkeys(seconds, 0), dict.fromkeys(seconds, 0.0), list(seconds)
    waiting = given = taken = 0
    busy, asking, state = False, [], "pulls"

    def after(delay, who):
        nonlocal serial
        serial += 1
        heapq.heappush(events, (now + delay, serial, who))

    def length(who):
        made[who] += (drawn := draw.choice(seconds[who]))
        return drawn

    def begin(who):
        # A step's work is its groups', so that a K other than the run's costs in proportion.
        if who is None:
            after(sum(draw.choice(work) for _ in range(k)), who)
        else:
            after(length(who), who)

    def ask(who):
        nonlocal busy
        if not busy:
            busy = True
            begin(who)
        else:
            asking.append(who)

    def settle(ended):
        nonlocal waiting, given, taken, state
        batch = state == "pulls" and waiting >= k
        if batch:
            waiting, taken, state = waiting - k, taken + k, "steps"
            last = ended == on and not learner_first
            if not last:
                ask(None)
        # `cap` of mag-mar's coordinator.
        most = k if state == "steps" else stale * k
        while idle and given < items and sum(out.values()) + waiting < most:
            who = idle.pop(0)
            out[who] += 1
            given += 1
            if who == on:
                ask(who)
            else:
                after(length(who) + between[who], who)
        if batch and last:
            ask(None)

    settle(None)
    while taken < items or state == "steps":
        now, _, who = heapq.heappop(events)
        if who is None:
            state = "pulls"
        else:
            out[who] -= 1
            waiting += 1
            idle.append(who)
        if who is None or who == on:
            busy = False
            if asking:
                ask(asking.pop(0))
        settle(who)
    return made, now


def main(ledger, results, job, rates):
    copies, counts, learner, on, k, stale = read(ledger, job)
    seconds = {}
    for m, items in sorted(counts.items()):
        seconds[m] = [row(f"{results}/rollout-{item}.safetensors")[9] for item in sorted(items)]
    work = [row(p)[22] / k for p in sorted(glob.glob(f"{results}/learn-*[0-9].safetensors"))]
    between = {m: 0 if m == on else free(copies[m], copies, counts, learner, k) for m in seconds}
    both, lost, cost = race(copies, learner, on)
    print(f"{job}: of {len(learner)} learner steps {both} began as the copy beside it ended;")
    print(f"the copy went first in {lost}, and the learner waited {cost:.0f} s for those")

    def show(name, k, stale, first, without=()):
        # A member with no result counted is not in the model, nor its rate in the whole.
        some = {m: s for m, s in seconds.items() if m not in without}
        if not some:
            print(f"{name:<32}  no member with a result counted")
            return
        alone = sum(rates[m] for m in some)
        shares, periods = [], []
        for seed in range(DRAWS):
            made, ends = model(some, work, between, on, k, stale, 100 * k, seed, first)
            shares.append(sum(worked * rates[m] for m, worked in made.items()) / (alone * ends))
            periods.append(ends / 100)
        shares.sort()
        mean, low, high = sum(shares) / DRAWS, shares[DRAWS // 20], shares[-DRAWS // 20]
        period = sum(periods) / DRAWS
        print(f"{name:32}{mean:7.1%} ({low:.1%} to {high:.1%}), {period:.2f} s a batch")

    show("as the run was", k, stale, False)
    show("the learner first on its device", k, stale, True)
    show(f"K = {2 * k}", 2 * k, stale, False)
    show(f"K = {2 * k}, the learner first", 2 * k, stale, True)
    show("no copy beside it, of the rest", k, stale, False, (on,))


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:4], {m: float(r) for m, r in (a.split("=") for a in sys.argv[4:])})
