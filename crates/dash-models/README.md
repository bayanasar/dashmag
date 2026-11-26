# dash-models

Model architectures for Dashmag, written once as Burn modules and run on any Burn device. Parameter paths follow the published PyTorch definitions, so their weights load without a conversion step. First: MobileNetV3-Small with any number of linear heads.

With the `mag` feature, the same architecture over `dash-mag`'s tensor (`dash_models::mag`), written once for every device dash-mag builds for, which reads the same safetensors. It runs inference only so far. It has run on Flex and with `cuda`, its logits the Burn module's bit for bit on both (with `cuda`'s `fusion` and `autotune` within 1.53e-5 of them); on MLX, on an Apple M6, within 2.15e-5 of the Burn module's on Flex, with torch's class from torchvision's weights. The Burn module stays as the reference until the training step has moved too.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
