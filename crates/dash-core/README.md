# dash-core

Runtime-agnostic whole-model inference traits, tensors, capability negotiation and dispatch. The spine of Dashmag's inference; no backend dependencies. Its heads are class heads or heads of continuous values (regression, binned regression), the bins those of dash-contract, its one dependency. With the `model-json` feature, `model.json`: a model's description as its trainer writes it and `dash --meta` reads it, and the training set and predictions files beside it, read and written back to the bit, with `serde_json`.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
