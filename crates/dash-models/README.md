# dash-models

Model architectures for Dashmag over `dash-mag`'s tensor: one source for every device `dash-mag` builds for (Burn's devices through `dash-ops`, MLX on macOS), the same type trained and run. Parameter paths follow the published PyTorch definitions, and weights are safetensors in torch's names and layouts, so published weights load without a conversion step; with the `pytorch` feature a PyTorch checkpoint (`.pth`) is read directly, with no model built. MobileNetV3-Small and ResNet-18, ResNet-34 and ResNet-50, each with any number of linear heads, of classes or of continuous values.

For inference, torchvision's checkpoint gives torch's class, 258 @ 11.728306 on the recorded input on Flex, every logit within 2.63e-5 of tract running torch's own export; on Flex its logits are those of the Burn module it replaced, bit for bit, held by a recorded fingerprint. For training it is drawn from a seed on the host (`MobileNetV3Small::init`, in its layers' initialisers' distributions, the same bits on every side), runs batch norm on the batch's statistics and dropout from a mask the caller draws (`forward_train`), and lists its parameters by name for `dash_mag::vjp` and an optimiser.

ResNet (`dash_models::ResNet`, `resnet18`, `resnet34` and `resnet50` in a `ModelSpec`) has torchvision's parameter paths, with torchvision's `fc` as `heads.0`: its published ImageNet checkpoints give torch's class on every input tried and every logit within 3e-5 of torch's on Flex, on two CPUs, and of tract running torch's export. It trains as MobileNetV3-Small does, but for dropout, which it does not have.

MediaPipe's face detector, BlazeFace, front and back (`dash_models::BlazeFace`), and its face landmark model, Face Mesh (`dash_models::FaceMesh`), are here for inference alone, on the weights of a PyTorch port of MediaPipe's TFLite models (Apache-2.0), read under the port's own names: an image in, the network's raw tensors out (the detector's regressions and score logits by anchor; the mesh's 468 points in the crop's pixels and its face logit). Decoding against anchors, suppressing overlaps, cutting faces out and mapping points back are the application's. Every value is within twice torch's own f32 rounding of the port's on public-domain portraits and the faces cut from them, and of tract running torch's export of the port.

The decoder-only transformer family (`dash_models::decoder`) reads transformers' checkpoints of Llama, Qwen2 and Qwen3.5 by their `config.json`: rotary attention with grouped key-value heads and, in Qwen3.5's text part, three layers of four of linear attention, the gated delta rule after a causal convolution, beside gated attention with norms on its queries and keys. One code reads every size of a family by its configuration; of a checkpoint that also sees images, or predicts several tokens at once, the text part alone is read. It gives a whole forward, a prefill that keeps each layer's state, a decoding step over that state, a step at a fixed capacity that `dash_mag::step::Stepper` records and replays, and LoRA on each projection as PEFT names it. Choosing tokens, and when to stop, are the caller's. Qwen3.5-0.8B's logits in f32 are within 7.1e-5 of transformers', of 30.7, whole and step by step, and its greedy tokens transformers', in f32 and in bf16.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
