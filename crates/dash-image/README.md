# dash-image

Image preprocessing for Dashmag models: JPEG decode, Pillow's luma for a model fed one channel (once, or copied to three), a bilinear resize that reproduces Pillow's byte for byte, a perspective warp of one 8-bit channel by a homography (gaze estimation's data normalisation) that reproduces OpenCV 4's `warpPerspective` byte for byte into a buffer the caller gives, and per-channel normalisation. One implementation, shared by everything that feeds a model.

Part of [Dashmag](https://github.com/bayanasar/dashmag) — a machine-learning library in Rust
on Burn. See the repository for the full picture.

> **Status:** pre-alpha. APIs will change.

Licensed under the Apache License, Version 2.0.
