# dash-models

Model architectures for Dashmag over `dash-mag`'s tensor: one source for every device `dash-mag` builds for (Burn's devices through `dash-ops`, MLX on macOS), the same type trained and run. Parameter paths follow the published PyTorch definitions, and weights are safetensors in torch's names and layouts, so published weights load without a conversion step; with the `pytorch` feature a PyTorch checkpoint (`.pth`) is read directly, with no model built. First: MobileNetV3-Small with any number of linear heads.

For inference, torchvision's checkpoint gives torch's class, 258 @ 11.728306 on the recorded input on Flex, every logit within 2.63e-5 of tract running torch's own export; on Flex its logits are those of the Burn module it replaced, bit for bit, held by a recorded fingerprint. For training it is drawn from a seed on the host (`MobileNetV3Small::init`, in its layers' initialisers' distributions, the same bits on every side), runs batch norm on the batch's statistics and dropout from a mask the caller draws (`forward_train`), and lists its parameters by name for `dash_mag::vjp` and an optimiser.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
