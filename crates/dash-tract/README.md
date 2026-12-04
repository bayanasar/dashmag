# dash-tract

Pure-Rust CPU inference backend for Dashmag, built on tract. The portable floor.

## A bound session

`Runtime::bind` loads a graph once, at the input shapes its artifact declares, into a `TractBound`
with one buffer per input and per output: a frame writes the inputs, runs and reads the outputs,
and nothing is set up again between frames. The inputs' buffers are tract's own tensors, written in
place and handed to each run without a copy.

What the graph declares of an input holds against the artifact: its type, its rank and every
dimension it fixes must agree, or the bind is refused with both named, and only what the graph
leaves open (a named or unknown dimension, an undeclared shape) is the artifact's to give. A name
holds wherever it comes, in one input or across them: `[N, N]` binds `[2, 2]` and refuses `[2, 3]`,
and two inputs that both name `N` must give it one value; a dimension the graph gives as an
expression of names (`2*N`) must equal its value where the names that stand alone give it one, and
else be the same wherever it comes (`[2*N, 2*N]` binds `[4, 4]` and refuses `[4, 6]`). An artifact's
empty shape binds only an input the graph declares a scalar, a buffer of one value, as an empty
shape may also mean that the artifact declares none. A buffer of more than `isize::MAX` bytes, an
input's or an output's, is refused rather than left to overflow, with the input or output named. A
run that tract panics in (an index past the end of a table, which tract does not check) returns an
error, as a failed run does, and the session takes the next frame.

Threads are the caller's (`dash_core::Threads`). With one, the default, every run computes on the
calling thread and the session starts none. With `n`, it starts a pool of `n` rayon threads when it
is bound, each running the caller's hook first (`Threads::on_start`, where the caller sets the
thread's priority or affinity; a hook that panics fails the bind with its message), and gives it to
tract as its executor: the calling thread runs the graph and hands each matrix product or
elementwise pass above tract's thresholds to the pool, waiting while the pool computes it. tract
starts no thread of its own, and rayon's global pool is never used. tract keeps a scratch space for
matrix products on each thread that computes one, grown to the largest product the thread has met,
and which tiles a pool thread takes is rayon's to decide; so each thread of the pool runs the graph
alone once at bind, and its scratch space is sized for every product before the first frame. The
calling thread's is sized by the run `bind` makes on it: a session run from another thread sizes
that thread's in its first frame there.

These runs at bind are on zeros. Where zeros are not a valid input to the graph (an index read from
an input, which zeros may take past the end of its table), they fail, and the bind goes on: the
session lets go of what they left as it does after any failed frame, and `warmed()` is `false`. The
first frames on each thread then grow what those runs would have grown, and a caller that minds runs
a frame of its own before the first that counts.

The other way to use a pool, running the whole graph on one of its threads as dash-burn does, would
spare the calling thread's hand-offs and the queue's block below, and cost a hand-over of each frame
to that thread and back. The pool per product is kept. The latency table below times this way alone,
so it does not say which costs less; what it shows is how little a pool has to gain at these sizes:
under WSL2 every model it times is fastest on one thread, where no pool runs, and natively on
Windows four threads take 0.85 to 0.975 of one's time, and two are slower than one on two of the
four models. The other way is worth timing where a pool pays, natively at four threads, and has not
been.

Allocations: tract makes each operation's output tensor afresh in every run, so a frame is not free
of them. The session adds none to what tract's own `SimpleState::run` allocates running the plan,
and the count is the same in every frame from the first (`bind` runs one of its own, on zeros,
where zeros are a valid input). It hands the
inputs over by setting each where tract keeps it, and reads each output where tract left it, with
no list of them: tract's list holds four inline, and `SimpleState::run` with five inputs allocates
one more a frame for it, which a bound session of five does not (a graph of five inputs in
`tests/allocations.rs`, 6 allocations a frame, holds it). On x86-64, one thread, a release build
(2026-12-04):

| graph | allocations a frame | bytes a frame |
| --- | ---: | ---: |
| MobileNetV3-Small, 224 x 224 (`mnv3_legacy.onnx`) | 843 | 13,206,472 |
| the tests' block, 64 x 64 | 57 | 405,436 |

Of MobileNetV3-Small's 843, 109 of 1 KiB or more hold 13,108,624 bytes: the values of the tensors
tract makes, each operation's output and the packed operands of its matrix products. 237 of 160
bytes are the shared handle around each tensor made (an `Arc` of tract's 144-byte `Tensor`), and the
other 497, 59,928 bytes, tract's bookkeeping around them. A debug build allocates 64 bytes more 28
times in MobileNetV3-Small's frame and once in the block's, in code only a debug build compiles. On
two threads a frame allocates the same, all of it on the calling thread and none on the pool's, from
the first frame after the bind, and once every 63 hand-offs to the pool one block of rayon's queue
for work entering a pool from outside it, 1,520 bytes. Under Windows 11 on the same machine
(`x86_64-pc-windows-msvc`, a debug build) every figure is the same, bytes and all.
`tests/allocations.rs` holds the counts on x86-64, and the bytes to tract's own run,
MobileNetV3-Small's with `DASH_FIXTURES` set to the directory of `mnv3_legacy.onnx`.

Latency: `examples/bound_bench.rs` times one frame through a bound session, for the table of p50,
p99 and the slowest frame at batch 1 on 1, 2 and 4 threads: `cargo run --release -p dash-tract
--example bound_bench -- MODEL.onnx 1x3x224x224 --threads 2`, with `--frames` (1000) and `--warmup`
(50) beside it. A frame copies a source frame's floats into the input's buffer, runs, and reads
every output, as an application's loop does once it holds the floats; it measures nothing of a
camera, decoding or pre-processing. The face models' ONNX exports that `tools/record_face.py` writes
run through it as MobileNetV3-Small's does: BlazeFace's front model at `1x3x128x128`, its back model
at `1x3x256x256`, Face Mesh at `1x3x192x192`. It prints p50, p99 (the 990th of 1000 frames sorted),
the slowest, the mean, whether the bind warmed the session, and the frames over twice p50.

The table is in `PROGRESS.md` (Sealed): p50, p99 and the slowest frame of MobileNetV3-Small, both
BlazeFace models and Face Mesh at 1, 2 and 4 threads, on an AMD Ryzen 9 9900X under WSL2 and
natively on Windows (2026-12-04). One thread's p50 natively, two threads' and four's as a share of
it:

| model | 1 thread, p50 | 2 threads | 4 threads |
| --- | ---: | ---: | ---: |
| MobileNetV3-Small, 224 | 3.20 ms | 1.14 | 0.975 |
| BlazeFace front, 128 | 1.64 ms | 1.04 | 0.96 |
| BlazeFace back, 256 | 13.08 ms | 0.98 | 0.85 |
| Face Mesh, 192 | 4.25 ms | 0.99 | 0.94 |

Under WSL2 the same models take 1.03 to 1.53 times one thread's time at two threads and 1.53 to
2.63 at four, the process using more cores while slower: there waking a thread costs more than it
saves, and an application gives tract one thread. Natively an application chooses by this table:
four threads take 0.85 to 0.975 of one's time, and two are slower than one on MobileNetV3-Small and
BlazeFace's front model.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
