# dash-burn

The runtime for Dashmag's models that are code. The model is built from code (`dash-models`, over `dash-mag`'s tensor), its weights are loaded from safetensors, and it runs on the device `dash-mag` is built for, one a build: Flex (pure-Rust CPU) by default, CUDA or ROCm with that feature, MLX on macOS — behind the same `dash-core` trait as every other backend.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
