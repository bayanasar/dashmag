# Rollout and learn

M-2's example: a small public language model sampled on public problems and trained on its own
samples' rewards. The model and the task are published ones, and the algorithm is the example's
own, not a dashmag crate's. It runs on one device, the learner's steps in turn, each sampling a
group of rollouts of each problem, scoring every sampled token again, and taking a step on the
adapter; and over a mag pool, as M-2's loop: the same program is the member program, carrying a
unit that samples a problem's group and one that learns, the rollouts placed in copies on the
pool's members and the learner on one of them ([below](#over-a-pool-m-2s-loop)).

## What it uses

| What | Version | Licence | Where |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | revision `7ae557604adf67be50417f59c2c2f167def9a775` on Hugging Face (`config.json`, `model.safetensors`, `tokenizer.json`) | Apache-2.0: the revision's `LICENSE` file and its README's `license: apache-2.0` | `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct` |
| GSM8K | `grade_school_math/data/train.jsonl` (7,473 problems, sha256 `17f347dc…3465`) and `test.jsonl` (1,319, `3730d312…9d14`) at commit `3101c7d5072418e28b9008a6636bde82a006892c` | MIT: the repository's `LICENSE` | `https://github.com/openai/grade-school-math` |

Neither is in this repository. The model is read from a transformers snapshot directory, and the
problems from the two files as published. To have them, about 1 GB, in a directory of your
choice:

```sh
DATA=$HOME/rollout-learn     # absolute
MODEL=7ae557604adf67be50417f59c2c2f167def9a775 GSM8K=3101c7d5072418e28b9008a6636bde82a006892c
mkdir -p $DATA/snapshot
for f in config.json model.safetensors tokenizer.json; do
    curl -fL -o $DATA/snapshot/$f \
        https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$MODEL/$f
done
for f in train.jsonl test.jsonl; do
    curl -fL -o $DATA/$f \
        https://raw.githubusercontent.com/openai/grade-school-math/$GSM8K/grade_school_math/data/$f
done
```

## The task and the algorithm

- **The prompt**: the problem, then "Please reason step by step, and put your final answer
  within \boxed{}.", as one user turn in the checkpoint's chat template, after its default
  system line ([`src/task.rs`](src/task.rs)). A test, ignored by default because it needs the
  snapshot, holds the tokenizer's ids to transformers' for a turn.
- **The reward**: 1 if the last `\boxed{…}` of the sample is the problem's answer as a number,
  else 0. A leading `$`, commas, a trailing period and a fraction of zeros are dropped first.
- **The policy**: the checkpoint in bf16 through dash-models' decoder, and a LoRA adapter of
  rank 16 and alpha 32 on attention's four projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
  A version of the adapter is 8.7 MB in PEFT's format. It starts with `A` drawn uniformly within
  ±1/√(inputs) and `B` zero, so step 0 samples the checkpoint itself.
- **A step**: `G` samples of each of `P` problems at temperature 1, from a seed of the step and
  the problem. Each sample's advantage is its reward less its group's mean, over the group's
  standard deviation, and a group whose samples all score the same is left out. The learner
  scores every sampled token again over the whole sequence and takes one AdamW step on the
  adapter's factors, on PPO's clipped surrogate (clip 0.2) over the sampled tokens.
- **What the clip does on one device: nothing.** The ratio is taken against `old`, which here
  is the learner's own log-probabilities, scored under the adapter it holds a moment before the
  step. The step's forward is the same arithmetic on the same weights, so every ratio is 1 and
  nothing is clipped. The step is a plain policy gradient with group-normalised rewards, and the
  40 learner steps below recorded a `clipped` share of 0 in every step. In M-2's pool the
  learner (M-2.4) takes as `old` the rollout device's log-probabilities under the version it
  sampled with, up to the staleness bound behind the learner's. There the ratio and its clip
  correct for a sample drawn from an older policy.

## Running it

From the repository's root, on the CUDA machine:

```sh
cargo build --release -p rollout-learn --features cuda
B=target/release/rollout-learn
SNAP=<the snapshot directory>
CUBECL_CUDA_TF32=0 $B standalone $SNAP train.jsonl --steps 40 --prompts 4 --group 8 \
    --max-new 384 --rate 5e-5 --save adapter
CUBECL_CUDA_TF32=0 $B eval $SNAP test.jsonl --prompts 64 --group 8 > before.jsonl
CUBECL_CUDA_TF32=0 $B eval $SNAP test.jsonl --prompts 64 --group 8 --from adapter \
    --against before.jsonl
CUBECL_CUDA_TF32=0 $B bench $SNAP train.jsonl --prompts 8 --group 16 --max-new 384
```

`--features rocm` builds it for ROCm. On a Mac it builds for MLX without a feature. Each command
writes one JSON line a step, or one for an `eval` or a `bench`. The decoding step after the
prompt runs at a fixed capacity of 1,024 positions, so it is recorded once and replayed on CUDA
and ROCm (`--replay false` runs it as written).

## What it measured

On the CUDA machine's RTX 5070 Ti, in bf16, the decoding step replayed:

- **Learning moves the reward.** 40 learner steps of 4 training problems by 8 samples (up to
  384 new tokens, rate 5e-5), from the checkpoint. The mean reward on GSM8K's first 64 test
  problems by 8 samples, each problem's samples drawn from the same seeds before and after, went
  from 0.277 to 0.377. Paired by problem, the difference is 0.100 with a standard error of
  0.022, 4.6 of them from 0: 30 problems went up, 5 down and 29 stayed. The samples that ended
  within 384 tokens went from 348 of 512 to 414, so part of the gain is answers finished in
  time. One run, one seed; the two evals, run again with `--against`, gave the same rewards and
  tokens.
- **A learner step** of those 4 problems took 22.2 s on average: 19.8 s of rollouts, 0.8 s of
  scoring them again and 1.7 s of learning (0.5 to 7.2 s, as the samples' lengths vary).
- **The two log-probabilities of a sampled token**, the rollout's and the learner's, differ by
  0.0077 on average over a step's tokens, at most 0.27 to 0.91 a step: the decoding step against
  the cache and the whole sequence's forward in bf16, on one device.
- **Standalone rollout throughput**, `bench --prompts 16 --group 8 --max-new 384`: 499 and 529
  sampled tokens a second in two runs of the same 37,953 tokens (1.68 and 1.78 rollouts a
  second). The card also drew the desktop, at 14% before the runs.
- **The decoding step** at the fixed capacity, measured again on the card with nothing else on
  it but the desktop, by `bench --max-new 128`: the time of 5 prompts less that of 1, over the 4
  × 128 steps between. Replayed it takes 11.8, 12.4 and 13.6 ms a step at 1, 4 and 16 samples
  and 19.6 ms at 64; run as written, 25.8, 25.1, 25.4 and 36.5 ms, which the host's launches
  set. The mean over one prompt's 128 steps alone, its prefill and the step's recording among
  them, is 20 to 30 ms replayed and 32 to 45 ms run as written, from 1 to 64 samples. The
  figures this README gave before, 17 to 24 ms replayed and 29 to 32 ms run as written from 4
  to 64 samples, are near that second way's, and these replace them. The 45 ms at one sample
  and 50 at 64 given with the fixed-capacity step were the step against the growing cache,
  before it: a step whose shapes changed every position, and so could not be replayed.

## Over a pool: M-2's loop

The program is also a member program of its own over `mag-mar`, as `train-resnet` is: started with
`MAG_START` naming a start file it is a member, and `rollout-learn door ...` is the door's
command. It carries two units ([`src/pool.rs`](src/pool.rs)), each at version 1, on the device
the build chose:

- **`rollout-learn.rollout`**, the part `rollout`, replicable. Its weights are the snapshot's
  `model.safetensors`, `config.json` and `tokenizer.json`, the training split as published, the
  run's settings (`run.json`) and a version of the adapter, the last of the six. An item is one
  problem, its index in the split as one `f32`. It samples the problem's group of `G` from the
  item's seed, which the pool gives it, the same each time the item runs, under the version it
  holds, and gives one row: the problem, the version its adapter's file says it is, the seed, the
  prompt, each sample's tokens, their log-probabilities on its device, and its reward, with the
  seconds the step waited for the device and those it worked. The device that made it is the
  ledger's: the step's line names it.
- **`rollout-learn.learn`**, the part `learn`, atomic and holding state. Its weights are the same
  three files, the settings and the adapter's first version. A step takes K rows, makes the next
  version of the adapter on its `version_of` edge, and gives one row an item. The version each
  rollout ran under it is told by the coordinator, with the batch: the one the ledger names for
  the step that made the row. A batch with a row that says another it refuses, naming both, and
  the job ends as failed. Its state, written at the job's end, is the adapter, AdamW's moments and
  its count of steps.

The graph (graph version 4): the input `problem` into `rollout`, whose rows `learn` takes K at a
time (`take`), at most `stale` versions old; `learn`'s state edge, the adapter's versions
(`version_of` the sixth weight of `rollout`), and its rows, each item's result. The job states a
seed, so each item's seed is in the ledger with its step. A version of the adapter is one file:
PEFT's `adapter_model.safetensors`, with `adapter_config.json`'s text and the version's number in
its metadata (`adapter_config`, `version`), which PEFT reads as its weights file.

**The learner's step in the pool.** It is the one-device learner's algorithm, the advantages
normalised within each group and the clipped surrogate (clip 0.2) over the sampled tokens, with
two differences, both for staleness. Its `old` is the rollout device's log-probabilities, those
in the row, under the version the rollout ran under: the ratio of the learner's probability now
to it corrects for a rollout up to `stale` versions old, and the clip acts on it. On one device
`old` is the learner's own score of the adapter it then holds, so the ratio is 1, the clip never
acts, and it is a plain policy gradient. And the gradient of each of the K groups with an
advantage is taken under the version the step begins under, the gradients averaged and one AdamW
step taken on them, so that one learner step is one version; on one device each problem's group
is a step of AdamW of its own.

**The gap, M-2's third item.** For each row the learner has each sampled token's log-probability
under the rollout's version, the one the ledger names, so that the gap to the rollout's own is
the two devices' arithmetic alone, no update between them: from the gradient's forward where the
rollout ran under the version held and its group has an advantage, from a score under that
version where it has none, and from a score under the older version's factors otherwise. The
learner keeps the factors of the version it holds and of the `stale` before it, its own outputs,
in memory, and drops one older than that, as a member drops the versions it runs no more. The
scores under older versions are in the learner's seconds; each row says the step's seconds and
groups so scored.

**A run that diverges stops.** A token sampled at a log-probability that is not finite is the
rollout's error, and one scored so, a group's loss or the gradient that is not finite the
learner's, before its step is taken. The last version has no step after it: before the learner
gives its state, so once a run, it scores its last batch again under that version, less work than
a step, and a log-probability that is not finite is its error too. The job ends as failed, with
the learner's step or the adapter's version in the reason, which the door and the ledger give. A
step whose groups all score alike has nothing to learn: that is no failure, and its rows say it
(`learned`), with a loss of 0.

**One device, its units in turn.** A member that runs the learner and a copy, or two copies, runs
each in a runner of its own, on one device. A decoding step recorded for replay is recorded from
the whole process on CUDA, so another unit's work meanwhile spoils the recording: on the CUDA card
a copy beside the learner failed so (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`). The units of one
member take the device in turn, each holding it while it is made, steps, takes a version, gives its
state or lets a recording go: a copy beside the learner waits for the learner's step, and the
learner for the copy's group, as the pool prices a copy on the learner's device. A step's seconds
in the ledger hold that wait; its row says it apart from the unit's own work.

**Running it on three machines.** The CUDA machine coordinates and runs the learner; the ROCm
machine and the Mac run copies, as the CUDA machine may beside its learner. Each builds the
program for its backend, from the repository's root:

```sh
cargo build --locked --release -p rollout-learn --features cuda   # the CUDA machine
cargo build --locked --release -p rollout-learn --features rocm   # the ROCm machine
cargo build --locked --release -p rollout-learn --features mlx    # the Mac
```

Each also needs the snapshot and `train.jsonl` ([above](#what-it-uses)): the CUDA machine for the
run's files, and each for its own `bench`. One rule for the paths below: they are absolute, by
these four names, set in each terminal used, in the repository's root. The commands of `cargo` and
`python3` are run there too, and those with `MAG_START` in the member's own directory, to which
its start file's paths are relative.

```sh
B=$PWD/target/release/rollout-learn
DATA=$HOME/rollout-learn     # as above
SNAP=$DATA/snapshot TRAIN=$DATA/train.jsonl
RUN=$DATA/run-1              # the CUDA machine: everything of this run
```

**1. Each machine alone.** Its standalone rollout throughput first, nothing else on its card, with
the run's group and length: M-2 asks the pool's at least 81% of their sum.

```sh
# The CUDA machine:
CUBECL_CUDA_TF32=0 $B bench $SNAP $TRAIN --prompts 16 --group 8 --max-new 384
# The ROCm machine; the variable under WSL2 alone:
HSA_ENABLE_DXG_DETECTION=1 $B bench $SNAP $TRAIN --prompts 16 --group 8 --max-new 384
# The Mac:
MLX_ENABLE_TF32=0 $B bench $SNAP $TRAIN --prompts 16 --group 8 --max-new 384
```

The variables are those each member is started with below. Without the first, dash-mag refuses the
first tensor on that card; without the second, ROCm finds no card under WSL2; and without the
third, MLX may run f32 products in TF32, and the figure is of other arithmetic than the member's.

A Mac that ssh reached asleep is in a dark wake, where an M5 made half its rate and slept again in
the middle of a run: `caffeinate -u -t 5` wakes it fully, and `caffeinate -i -s` beside the member
keeps it so. One without a fan slows as it runs, so rate it over as long as the job will last.

Two figures are taken from the line it prints: `rollout_tokens_per_second`, which `report` is
given in the end, and T, the seconds of one item, a group: `rollout_seconds` over the 16 prompts.
A copy in the pool also records its decoding step again after each version it takes, which `bench`
does once. On the CUDA machine also L, the seconds of a learner's step on four groups: the mean,
over the lines this prints, of `score_seconds` and `learn_seconds` together.

```sh
CUBECL_CUDA_TF32=0 $B standalone $SNAP $TRAIN --steps 10 --prompts 4 --group 8 --max-new 384
```

In the pool a step of a learner with a copy beside it is longer than L by its wait for the group
the copy has in hand, 2.5 s on average in M-2's runs, and the other copies stand idle for part of it.
[`pacing.py`](pacing.py) says of a run that was made how much of its throughput that took, and what a
model of the pacing gives with the learner first on its device, a larger K, or no copy beside it. The
last was run: the other two devices made 96.0% of their rates alone, where the model had 94 to 97%.

**2. The run's files**, on the CUDA machine:

```sh
CUBECL_CUDA_TF32=0 $B prepare $RUN/job $SNAP $TRAIN --k 4 --group 8 --steps 100 --max-new 384 \
    --rate 2e-5 --stale 2
```

`--stale`, s, has no default: it is set from measured seconds. The pool counts a copy only while
its T, F, the seconds a version takes to reach it, and L are within s × P together, P being the
seconds from one version to the next; and the copy beside the learner, which stands still for the
learner's step, while its T and F are within s × (P - L). M-2 uses 2, the least a graph may state:
with T of 4.9 s on an RTX 5070 Ti, 4.2 on an R9700 and 6.1 on an Apple M5, and L of 2.5, P is about
7.4 s, and F to the Mac was 0.9 s, so the Mac's T and F, 7.0 s, are held to 12.3 s and the RTX 5070
Ti's 4.9 s to 9.8. On a virtual clock, by the coordinator's own code and at these figures, none of
20,000 results was too old at 2, their items spread by up to 50%, and the rate was that at 3. A
graph with less than 2 is refused: where the learner's step is the period, 1 would leave no time to
make a result in.

`prepare` writes in `$RUN/job` the settings, the adapter's first version, an item for each of the
400 problems, the graph `rollout-learn.json`, and `submit.args`, the door's arguments that submit
them with the six weights, the snapshot's files by their paths on this machine. And it prints
each part's memory, which the graph states: what the part's own unit took of this card, by every
byte its side has reserved, those kept for reuse too, once `rollout` has sampled a group of the
run's longest prompt and one of its shortest, and once `learn` has taken two steps on K groups
at their full length.

A graph states one figure a part for all devices, so it is that of the kind `prepare` ran on.
What was seen of the checkpoint at K = 4 and groups of 8 to 384 tokens:

| | a copy | the learner |
|---|---|---|
| R9700, the card's memory over the desktop's | 2.6 GB | 9.5 GB with a copy beside it, by the difference of two readings |
| Apple M5, the process's footprint | live arrays 2.3 GB at the most, the cache beside them | 9.1 GB at the most, 7.6 GB of it live arrays |
| RTX 5070 Ti, as `prepare` prints it | 1.92 GB | 8.50 GB |
| RTX 5070 Ti, the card's memory over the desktop's | 2.14 GB | 8.74 GB; 9.74 GB with a copy beside it, over 8 steps, whose prompts are shorter |

The process's own context on a card, some hundreds of MB, is in the card's figure and not in
`prepare`'s. On the Mac the program bounds MLX's cache of freed buffers at 2 GiB, whatever
command it runs: without a bound it grew by half a GB an item, to 9 GB of footprint after 16
items and 17 GB as the learner.

A copy or a learner that ends gives its memory back to the device (`give_back` in
[`pool.rs`](src/pool.rs)), so that a pool runs one job after another on it. Without that the RTX
5070 Ti still held 10.9 GB over the desktop's after a job; the next took it to its 16 GB with no
error, and the learner's steps from 2.2 s to 34 s. With it 0.8 GB is left after a job, the
context's among it, and the next job's second step took 1.7 s.

**3. The pool's certificates and start files**, on the CUDA machine, by the list-of-machines
recipe's programs ([`three-machines.py`](../machine-list/three-machines.py)). The CUDA machine is
`workstation` there, the ROCm machine `server` and the Mac `laptop`:

```sh
cargo run --locked -q -p mag-mar --features issue --example certs -- \
    new $RUN/certs workstation server laptop
python3 examples/machine-list/three-machines.py loop $RUN ADDRESS:7340 \
    $RUN/job/rollout-learn.json workstation=4.94,2.49 server=4.17 laptop=6.1
cargo run --locked -q -p mag-mortar --features files --example mag -- \
    plan $RUN/pool.json $RUN/job/rollout-learn.json
```

Where the pool is to run a second job after the first (step 6), give its graph after the first's:
an offer's memory is the most that any of them states, and a job whose graph states a byte more
than the offers have waits for ever.

ADDRESS is the CUDA machine's, as the other two dial it, and after each name goes its T, on the
CUDA machine with L after a comma: those here are of the three cards above. `loop` writes a
directory for each member, `$RUN/workstation`, `$RUN/server` and `$RUN/laptop`, with its
`start.json` and its certificate and key under `certs/`. Each start file lists the whole pool, an
offer a device. The CUDA machine's, from the graph `prepare` wrote on the RTX 5070 Ti, with
1,916,796,928 bytes for `rollout` and 8,503,951,360 for `learn`:

```json
{
  "device": { "member": "workstation", "index": 0 },
  "backend": "cuda",
  "memory_bytes": 10420748288,
  "tolerances": ["f32", "bf16"],
  "dtypes": ["f32"],
  "costs": [
    {
      "unit": { "name": "rollout-learn.rollout", "version": 1 },
      "seconds_per_step": 4.94, "band": 0.5, "estimate": false
    },
    {
      "unit": { "name": "rollout-learn.learn", "version": 1 },
      "seconds_per_step": 2.49, "band": 1.0, "estimate": false
    }
  ]
}
```

- `memory_bytes`: on the ROCm machine and the Mac the graph's figure for `rollout`, and on the CUDA
  machine that and the one for `learn`. Not all the memory the card has free: with that offered
  the loop puts the learner on the Mac, where its step takes about 15 s, or on the ROCm machine,
  and with these limits on the CUDA machine, a copy on each, with no pin. Nothing checks that the
  card has it free: whatever else is on the card is for you to end first.
- `costs`: for each unit the machine has room for, its measured seconds a step, and the `band` a
  step may be from them, 0.5 being half as much more or less. Left out, the devices tie until
  their steps are heard.
- `tolerances`: `bf16` beside `f32`, since the parts' tolerance is the run's dtype, and a device
  is given no part of a tolerance it does not list.

`mag plan` says where the loop would put the job, before any member runs. It is to say

```
  rollout  copies on laptop/0, server/0, workstation/0
  learn    on workstation/0
```

and if it does not, or says that the job waits, the offers want another look before going on.

Then `$RUN/server` goes to the ROCm machine and `$RUN/laptop` to the Mac, each whole (`scp -rp`)
into `$DATA` there, the key readable by its user alone. `$RUN/certs`, with the authority's key,
goes nowhere. A machine the others cannot dial has the `listen` line taken out of its start file:
it dials them.

**4. The members**, each in a terminal of its own, in its directory, the CUDA machine's first:

```sh
# The CUDA machine:
cd $RUN/workstation && CUBECL_CUDA_TF32=0 MAG_START=start.json $B
# The ROCm machine; the first variable under WSL2 alone:
cd $DATA/server && HSA_ENABLE_DXG_DETECTION=1 MAG_START=start.json $B
# The Mac:
cd $DATA/laptop && MLX_ENABLE_TF32=0 MAG_START=start.json $B
```

Built on the Mac with a prebuilt MLX (`MLX_SYS_PREBUILT`), the program looks for `libmlx` where the
build found it, by the rpath `build.rs` adds, and starts without a variable. Where `libmlx` has
moved since, set `DYLD_LIBRARY_PATH` to its directory, and start the member through none of `nohup`,
`nice` and `caffeinate`: macOS takes the variable from what those start.

**5. The job**, at the CUDA machine's door, in another terminal there, in bash:

```sh
cd $RUN/workstation
mapfile -t args < $RUN/job/submit.args
MAG_START=start.json $B door submit "${args[@]}" > $RUN/submitted.json
MAG_START=start.json $B door status > $RUN/status.json
```

Each prints the pool's answer as JSON on standard output, long and so kept in a file here, and a
line to read on standard error.

`door submit` waits 60 s for its answer. An exit status of 5 is no refusal: the coordinator may
still be writing the model to a slow disk, and `door status` says whether it took the job.

**6. A member leaving with a rollout in hand**, M-2's fifth item: SIGKILL to the ROCm machine's
member while the job runs. SIGTERM does not show it: a member told to leave ends the step it
runs and gives its result first where the step is shorter than its `give_back_seconds`, and
loses nothing. To have it back, wait for its `leave` in the ledger, `give_back_seconds` after
the kill, 30 s here, and start it again as before, over the same state directory, which holds the
model and the versions it was given. It is given items again only where the pool finds that a copy
more pays for its trial in what is left of the job: near the end it may stay idle.

After SIGKILL the member's certificate still serves. After SIGTERM it does not: the ledger then has
the certificate's lease as `ended`, and a member that comes back on it is refused, says so, and
stays out, its process still there and holding its port. End it, and start it again on a new
certificate, made on the CUDA machine in the repository's root, whose two files, `server.pem` and
`server.key`, go over the old ones in the ROCm machine's `$DATA/server/certs`:

```sh
cargo run --locked -q -p mag-mar --features issue --example certs -- add $RUN/certs server
```

A member that left costs the pool throughput, so M-2 can take the fifth item from a second run,
the first left alone. The same pool runs it, as another job: `prepare $RUN/job-2` with the flags
above and `--job NAME`, `$RUN/job-2/submit.args` at the door once the first is done, and NAME for
`rollout-learn` in what follows. Prepare both before the members start: `prepare` takes memory on
the card as they do.

**7. The results.** Once `door status` says `` `rollout-learn` done ``, in the same terminal:

```sh
cd $RUN/workstation
MAG_START=start.json $B door result rollout-learn $RUN/results > $RUN/results.json
$B report ledger.jsonl $RUN/results --job rollout-learn --standalone workstation/0=X \
    --standalone server/0=Y --standalone laptop/0=Z > $RUN/report.jsonl
```

X, Y and Z are the three `bench` figures, in tokens a second. An exit status of 0, and `holds` true
in the `summary`, the file's last line, say only that nothing judged is broken. A condition may
still be `"not judged"`, and `report` does not know what run was meant: that it had 100 steps and
three machines is for the reader to see, in the table's `100 learner steps of 100` and its
`throughput` line for each card. SIGTERM then ends each member, the CUDA machine's last.

**Reading a run** ([`src/report.rs`](src/report.rs)). `report` says of the run whole, and of each
of M-2's five conditions, whether it holds, does not hold, or is not judged, with the first line of
the ledger that breaks it or why it is not judged. It reads the ledger through mag-by's reader,
which refuses a learner's step that took an item it could not have, and the results, the learner's
and the rollouts', each only if its bytes' hash is the one the ledger counts it by. It reads the
last submission of the job alone, so a job sent again under its name is judged by its second run. A
table goes to standard error; on standard output go one JSON line a finding, one a thing that is
broken (`broken`), and the `summary`. It exits with 1 if anything it judged is broken. A condition
that is not judged is no failure to it, and no pass either: M-2 was accepted, on 2027-01-01, with
all five holding over two runs.

- **The run whole**: the job is done, with every step its items make, each item counted once and
  taken once, and a loss that is a number wherever a step learned.
- **1, versions, seeds and staleness**: every rollout's step, also of one thrown away, has its
  item's seed and a version written before it; none was taken over `stale` versions old; and each
  batch was made after the version its step began under, so that its results' ages were judged by
  that one. An item that ran more than once has a line, `again`, with each of its steps and what
  became of it. Results thrown away as too old break nothing, and are counted: `stale` has them for
  each device, beside how much of its bound the pool's device rule had the device at by its settled
  figures, (T + F + L) / (s × P), at the end and at the most. The rule compares means, so a device
  near its bound loses some; `mag-mortar`'s doc says how many to expect at which share.
- **2, each version once**: counted a membership, and no member runs under a version it was not
  given; the coordinator's own has each as it is written, given or not. A member that left and
  joined again may be given a version it had before, and its `weights_given` line says `before`. A
  member started again within its grace has not left: with its state directory lost it is given its
  version again, and the condition does not hold. Version 0 is the submitted adapter, and the ledger
  has no line of its giving.
- **3, the gaps**: one line a pair of devices, with the share of tokens the learner's clip acted
  on. The pair of a device with itself is the baseline: the decoding step against the whole
  sequence's forward, with no other device's arithmetic in it. A gap that is no number, one worked
  under another version than the rollout's, or fewer gaps than tokens break the condition; so do a
  pair's gaps over 0.015 in the mean or over 0.20 at the 99th percentile, the bound set on M-2's
  first runs, whose largest were 0.0096 and 0.130. Not judged where the ledger ends without the
  learner's result of a rollout it took.
- **4, throughput**: the tokens of the rollouts taken, from the first rollout's beginning to the
  last taken one's end, against what each device makes alone in the time it was in the pool. Not
  judged unless every device of the pool has its `--standalone`. Below 81% the condition does not
  hold as it stands, and M-2 takes the gap if its mechanism is named; M-2's two runs made little
  more, 81.4% and 81.0%. The report says where the rest went: `behind`, waiting for the card behind
  the learner; `idle`, with no rollout to run, and how much of that while the learner stepped;
  `again`, on rollouts too old or run twice; `nothing_ran`, while no device ran anything, each such
  span of a second or more with a line; and `slower`, fewer tokens a second than alone while it
  worked, the decoding step's recording after each version among it. A member killed is in the pool
  until its `Leave` line, so its grace counts as idle.
- **5, a member's leaving**: a line `went` for each member that left or came back, with the items it
  had in flight, the results that were on their way, and whatever else was lost by it, its own or
  another member's, which breaks the condition. Not judged where no member left with a rollout that
  was surely in flight, and a member back within its grace has not left. Nor where the ledger does
  not replay, unless its lines alone show the condition broken. No line says whole where the copies
  were: a late one the pool takes off with no choice, for one. So `report` tells a pool the
  ledger's changes again, as a coordinator that begins again does, and asks it after each. A pool
  of another version may answer one with another record than the ledger's; where the copies were is
  then not known, and the reason names that line. Read a run with the program that ran it.

What the ledger cannot show: it has no line of an item given out, only of a step ended. An item in
flight on a member that died is told by a later item's having begun while it had not, since the
lowest item free is given first, and by the copy that ran it next having run others meanwhile, a
copy holding one at a time, or having been placed only after. If nothing was given out after it, it
cannot be told from one never given, and the report shows none; and if the copy that ran it next had
stood idle since, or the pool took another copy off, that told no step after, once no later item is
known to have been given, it may have been that copy's, which `or_another_s` says: such an item
alone does not show a leaving. Near the job's end an idle copy takes over an item that is out, so
one that ran twice over a change of the copies was lost by that change only if it was given again
after it while another item was free; where the ledger does not show that, both runs are said to
have been beside each other, and a member that stayed is not said to have lost one. A result's line
names its item and member and not its step. Of two steps of one item on one member, the report takes
the first under one arrangement, as the coordinator does, and between two arrangements the one whose
version the rollout's own row says. And a step that was not taken has no row in the results, so its
wait for the device is counted with its work.

**What is held, and where.** On Flex, in the workflow, over the small Qwen2-shaped decoder
dash-models' tests hold to transformers' (f32) and a tokenizer of its ids word by word, so that
a sample's reward is 1 or 0 about as often.

- The learning, in the program's own tests: the loss and the share clipped are the formula's as
  read in f64, and the gradient the loss's, by its central differences along six directions,
  with some tokens clipped and with none; a step is one of AdamW on the mean of the gradients of
  the groups with an advantage, bit for bit, on rollouts 0, 1 and 2 versions old.
- The units, there too: two groups learned under the version they were sampled under, two under
  an older one, scored under its factors kept, and a rollout taking version 1, every gap within
  1e-4 (measured 4.8e-7); a gap put into the rollout's log-probabilities is the gap the row
  gives; refused, by name and with nothing learned, a result of a version older than `stale`, a
  row that says another version than the learner is told, and a log-probability, a loss or a
  gradient that is not finite; and each step's seconds, waited and worked.
- `tests/pool.rs`, pools of two and three members running the program. A run nothing disturbs:
  `prepare`, the door's submission of `submit.args`, 4 learner steps of K = 2 at a `stale` of 2,
  and `report` on its ledger and results, every check holding and each pair's gaps within 1e-4. A
  run at a rate of 1e25, which ends as failed and says so. And a member killed in the middle of a
  rollout, the other copy in the middle of its own when the leave is written, once for good and
  once started again: the rollout it held is made by the other and taken once, no other runs
  again, and the learner runs on. The report names that rollout, from the ledger alone.
