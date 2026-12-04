#!/usr/bin/env python3
"""Record MediaPipe's face detector (BlazeFace, front and back models) as Zak Murez's PyTorch port
runs it on its published weights, for the tests that hold dash-models' `BlazeFace` to the port,
and export each model to ONNX for tract.

Requires torch, numpy, OpenCV (`opencv-python-headless`, with which the port resizes and crops)
and onnx (the CPU builds are enough). The port is read as published, at the commit the tests were
recorded from, with its weights (Apache-2.0, as MediaPipe's):

    C=65f2549ba35cd61dfd29f402f6c21882a32fabb1
    for f in LICENSE blazebase.py blazeface.py blazeface.pth blazefaceback.pth; do
      curl -LO https://raw.githubusercontent.com/zmurez/MediaPipePyTorch/$C/$f
    done
    python tools/record_face.py <port dir> [out dir]    # default out: fixtures/face

The images are three public-domain portraits from Wikimedia Commons (works of NASA), fetched into
the out dir if they are not there and checked against Commons' SHA-1:

    apollo_11_crew.jpg   https://upload.wikimedia.org/wikipedia/commons/3/3d/Apollo_11_Crew.jpg
    sally_ride_1984.jpg
        https://upload.wikimedia.org/wikipedia/commons/0/0c/Sally_Ride_%281984%29.jpg
    mae_jemison.jpg      https://upload.wikimedia.org/wikipedia/commons/5/55/Mae_Carol_Jemison.jpg

Each image goes through the port's own pipeline (its demo, torch on one thread): `resize_pad`
letterboxes it to 256 x 256 and 128 x 128. Inputs are RGB, NCHW, f32: the port's own scaling,
`/ 255` to [0, 1], and the range MediaPipe's graphs of the time fed the TFLite models
(TfLiteConverterCalculator's default, `zero_center`), [-1, 1], the pixels `/ 127.5 - 1`.

Written, f32 little-endian and row-major unless named `.f64`, for each model `<stem>` (the port's
weight file less `.pth`: `blazeface`, the front model at 128; `blazefaceback`, the back model at
256):

    <stem>.images.input.f32      the three letterboxed images in [0, 1], [3, 3, S, S]
    <stem>.images_pm1.input.f32  the same in [-1, 1]

and the model's raw outputs for each case, `<stem>.<case>.<output>.f32`, and again with the model
and its input in f64, `<stem>.<case>.<output>.f64`, which the tests measure torch's own rounding
against. The outputs are the port's forward pass: `regression` [N, A, 16] and `scores` [N, A, 1],
A anchors. The cases:

    images        the three images in one batch, in [0, 1]
    images_pm1    the same in [-1, 1]
    <image>       each image alone, in [0, 1] (a slice of `images`)
    crop          one image, not square: the front model's rows 16..112 of the Apollo 11 crew,
                  [1, 3, 96, 128]; the back model's columns 48..208 of Mae Jemison,
                  [1, 3, 256, 160] (slices of `images`)

`<stem>.onnx`: torch's legacy exporter, opset 13, as `tools/export_mobilenet.py` exports, at a
batch of one and the model's size. `record.json` lists the versions, each image's size and each
case's shape.
"""
import hashlib
import json
import os
import sys
import urllib.request

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

IMAGES = {
    "apollo_11_crew": ("https://upload.wikimedia.org/wikipedia/commons/3/3d/Apollo_11_Crew.jpg",
                       "869cb2c816bdcfc960ef7cb89c2e4b2c6c5d827c"),
    "sally_ride_1984": (
        "https://upload.wikimedia.org/wikipedia/commons/0/0c/Sally_Ride_%281984%29.jpg",
        "9cf6400376c3924d02a0bdda916f0314f5cc94b2"),
    "mae_jemison": ("https://upload.wikimedia.org/wikipedia/commons/5/55/Mae_Carol_Jemison.jpg",
                    "7ba6b96b03f6e585953a3be15129924d1c486f00"),
}


def write(path, tensor):
    dtype = "<f8" if tensor.dtype == torch.float64 else "<f4"
    tensor.detach().contiguous().numpy().astype(dtype).tofile(path)


def fetch(out, name):
    url, sha1 = IMAGES[name]
    path = os.path.join(out, f"{name}.jpg")
    if not os.path.exists(path):
        request = urllib.request.Request(url, headers={"User-Agent": "dashmag-fixtures/0.1"})
        with urllib.request.urlopen(request) as r, open(path, "wb") as f:
            f.write(r.read())
    with open(path, "rb") as f:
        got = hashlib.sha1(f.read()).hexdigest()
    if got != sha1:
        sys.exit(f"{path}: SHA-1 {got}, Commons gives {sha1}")
    return path


def load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def run(model, x, names, out, stem, case):
    """Writes the model's outputs on `x` in f32, and in f64 with the model and `x` in f64."""
    with torch.no_grad():
        got = model(x)
        wide = model.double()(x.double())
        model.float()
    for name, a, b in zip(names, got, wide):
        write(os.path.join(out, f"{stem}.{case}.{name}.f32"), a)
        write(os.path.join(out, f"{stem}.{case}.{name}.f64"), b)
    return got


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    port = os.path.abspath(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "fixtures/face")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    sys.path.insert(0, port)
    import cv2
    from blazebase import resize_pad
    from blazeface import BlazeFace

    front = load(BlazeFace(back_model=False), os.path.join(port, "blazeface.pth"))
    back = load(BlazeFace(back_model=True), os.path.join(port, "blazefaceback.pth"))

    record = {"torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
              "images": {}, "cases": {}}
    letterboxed = {128: [], 256: []}
    for name in IMAGES:
        frame = np.ascontiguousarray(cv2.imread(fetch(out, name))[:, :, ::-1])
        img256, img128, _, _ = resize_pad(frame)
        letterboxed[256].append(img256)
        letterboxed[128].append(img128)
        record["images"][name] = {"size": list(frame.shape[:2])}

    def pixels(images):
        return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)

    def case(stem, name, x):
        record["cases"].setdefault(stem, {})[name] = list(x.shape)

    for stem, model, size, crop in [
        ("blazeface", front, 128, (slice(0, 1), slice(16, 112), slice(0, 128))),
        ("blazefaceback", back, 256, (slice(2, 3), slice(0, 256), slice(48, 208))),
    ]:
        names = ["regression", "scores"]
        x = model._preprocess(pixels(letterboxed[size]))
        pm1 = pixels(letterboxed[size]).float() / 127.5 - 1.0
        write(os.path.join(out, f"{stem}.images.input.f32"), x)
        write(os.path.join(out, f"{stem}.images_pm1.input.f32"), pm1)
        cases = {"images": x, "images_pm1": pm1}
        for k, name in enumerate(IMAGES):
            cases[name] = x[k:k + 1]
        b, rows, cols = crop
        cases["crop"] = x[b, :, rows, cols].contiguous()
        for name, inp in cases.items():
            case(stem, name, inp)
            _, scores = run(model, inp, names, out, stem, name)
            print(stem, name, list(inp.shape), "max score logit", float(scores.max()))
        torch.onnx.export(model, (cases[next(iter(IMAGES))],), os.path.join(out, f"{stem}.onnx"),
                          input_names=["input"], output_names=names,
                          opset_version=13, dynamo=False)

    with open(os.path.join(out, "record.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
