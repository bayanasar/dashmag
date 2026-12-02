# dash-models

Model architectures for Dashmag, written once as Burn modules and run on any Burn device. Parameter paths follow the published PyTorch definitions, so their weights load without a conversion step. First: MobileNetV3-Small with any number of linear heads.

With the `mag` feature, the same architecture over `dash-mag`'s tensor (`dash_models::mag`), written once for every device dash-mag builds for, which reads and writes the same safetensors. For inference it has run on Flex and with `cuda`, its logits the Burn module's bit for bit on both (with `cuda`'s `fusion` and `autotune` within 1.53e-5 of them); on MLX, on an Apple M6, within 2.15e-5 of the Burn module's on Flex, with torch's class from torchvision's weights. For training it is drawn from a seed on the host (`MobileNetV3Small::init`, the Burn module's initialisers' distributions), runs batch norm on the batch's statistics and dropout from a mask the caller draws (`forward_train`), and lists its parameters by name for `dash_mag::vjp` and an optimiser. One training step, the loss and every parameter's gradient, is held to the Burn module's (dash-train's `tests/step.rs`): on Flex the gradients within 87.9 roundings and the loss within 2.2, the widest of three CPUs measured, since the figures depend on the CPU; with `cuda` and on MLX the differences are printed, at most 286.1 and 236.4 roundings. A seed draws the same weights and masks, bit for bit, on all three. The Burn module stays as the reference until it is removed.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
