# dash-train

A training loop for multi-head classifiers over `dash-mag`, written to the recipe a PyTorch run used. The model is `dash_models::mag::MobileNetV3Small`, over `dash-mag`'s tensor, and the modules training uses are `dash-mag`'s, written once there and checked against values recorded from PyTorch — so that a model trained with them differs from one trained by PyTorch by the noise of training, not by a different recipe: the masked, class-weighted multi-head loss, AdamW, `OneCycleLR`, gradient clipping, macro-F1 and the choice of a calibration shift. Initial weights and dropout's masks are drawn on the host from `dash-mag`'s seeded generator, so a seed gives the same ones on every device.

The step the loop took on the Burn module, before it moved onto `dash-mag`, is kept as the reference its step is held to (`tests/step.rs`), with the Burn-tensor loss and AdamW it used, until the Burn module is removed:

- `loss`: masked, class-weighted cross-entropy over several heads, reduced as PyTorch's weighted mean.
- `optim`: AdamW as `torch.optim.AdamW` computes it, beta1 set per step; with the schedules attached, held to PyTorch over a whole schedule.
- `schedule`: `dash-mag`'s `OneCycleLR` as a Burn scheduler.

The rest is the loop, with its data handling, prediction and a command line. A training loop is the application's, not the library's: these parts are moving to the application that uses them. As they stand:

```text
dash-train cache     --trainset rows.jsonl --root DIR --meta model.json --out CACHE
dash-train train     --cache CACHE --meta model.json --init mobilenet_v3_small-047dcff4.pth --out RUN
dash-train calibrate --model RUN --cache CACHE --head HEAD --class CLASS --out RUN/calibrated
dash-train evaluate  --model RUN --cache CACHE --split val
dash-train predict   --model RUN --cache CACHE --split val --out predictions.jsonl
```

- `cache` decodes every frame once and resizes it whole to the model's input through `dash-image`, the preprocessing inference uses. The arrays are NumPy `.npy`, so a cache written by Python reads here and the other way round.
- `train` runs that recipe on the modules above: `OneCycleLR` per parameter group (backbone and heads), the epoch kept by validation macro-F1, rounded as the recipe rounds it. It writes `model.safetensors` (PyTorch's names) and `model.json`, the description `dash --meta` reads, for the best epoch, and the same two files for every epoch under `epochs/NN/`, so runs can also be compared at a fixed epoch.
- `calibrate` shifts one class's logit by the value best on validation and folds it into the head's bias.
- `predict` writes down what a model answers on each frame of one or more splits — `{"image", "predicted": {head: class}}`, a JSON line a frame — to be scored by whatever holds the truth. It writes every head's top-1, also where the description's `undefined_when` holds and `dash --meta` would print the output as undefined.

What is not reproduced — random streams and the crop's resize filter — is stated in the crate docs. Batch norm's running variance is PyTorch's, the unbiased one.

The loop runs on the device `dash-mag` is built for: Flex, the pure-Rust CPU device, by default; `--features cuda` or `rocm` for that card, chosen among several with `--device N`; MLX on macOS. `fusion` and `autotune` turn on Burn's.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
