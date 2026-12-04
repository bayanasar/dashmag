# dash-core

Runtime-agnostic whole-model inference traits, tensors, capability negotiation and dispatch. A model runs through a `Session`, tensors in and new tensors out, or, in a loop that runs it once a frame, through a `BoundSession`: loaded once with its input shapes fixed and one buffer per input and output, so that a frame writes, runs and reads, on at most as many threads as the caller's `Threads` allow, each thread a session starts running the caller's hook first. The spine of Dashmag's inference; no backend dependencies. Its heads are class heads or heads of continuous values (regression, binned regression), the bins those of dash-contract, its one dependency. With the `model-json` feature, `model.json`: a model's description as its trainer writes it and `dash --meta` reads it, and the training set and predictions files beside it, read and written back to the bit, with `serde_json`.

A bound session owns its buffers, and they are f32: a frame writes the session's input buffers and
reads its output buffers rather than handing buffers of its own to each run, so that a backend makes
them once, as its own tensors where it can (tract's), and checks nothing about them again in a frame;
a model with an output of another type (an i64 index) is refused at bind and runs through
`Session::run`. Its input shapes are the artifact's (`ArtifactMeta::inputs`), not an option of the
bind, so that what runs is what was declared. A thread's priority or affinity is the caller's hook's
to set, on each thread a session starts, rather than a spawn function's or a pool's the caller hands
over, which would put rayon in this crate's interface; a hook that panics fails the bind with its
message. A backend that runs the model on zeros at bind, to make what it keeps from run to run,
binds a model zeros are no valid input to all the same and says so (`BoundSession::warmed`), rather
than refusing a model that runs on every frame the caller has. Each had another way, left until a
client needs it: buffers the caller owns and passes to each run, outputs of other types through
bytes or typed accessors, shapes given to the bind, a spawn function or a pool of the caller's, a
frame of the caller's own for the bind to run.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
