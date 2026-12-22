# Rollout and learn

M-2's example: a small public language model sampled on public problems and trained on its own
samples' rewards. The model and the task are published ones, and the algorithm is the example's
own, not a dashmag crate's. What runs today is one device and no pool: the learner's steps in
turn, each sampling a group of rollouts of each problem, scoring every sampled token again, and
taking a step on the adapter. M-2's loop places the rollouts on the pool's members and the
learner on one of them.

## What it uses

| What | Version | Licence | Where |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | revision `7ae557604adf67be50417f59c2c2f167def9a775` on Hugging Face (`config.json`, `model.safetensors`, `tokenizer.json`) | Apache-2.0: the revision's `LICENSE` file and its README's `license: apache-2.0` | `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct` |
| GSM8K | `grade_school_math/data/train.jsonl` (7,473 problems, sha256 `17f347dc…3465`) and `test.jsonl` (1,319, `3730d312…9d14`) at commit `3101c7d5072418e28b9008a6636bde82a006892c` | MIT: the repository's `LICENSE` | `https://github.com/openai/grade-school-math` |

Neither is in this repository. The model is read from a transformers snapshot directory, and the
problems from the two files as published.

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
