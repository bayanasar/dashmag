#!/usr/bin/env python3
"""Record MediaPipe's face detector (BlazeFace, front and back models) and face landmark model
(Face Mesh, 468 points) as Zak Murez's PyTorch port runs them on its published weights, for the
tests that hold dash-models' `BlazeFace` and `FaceMesh` to the port, and export each to ONNX for
tract.

Requires torch, numpy, OpenCV (`opencv-python-headless`, with which the port resizes and crops)
and onnx (the CPU builds are enough). The port is read as published, at the commit the tests were
recorded from, with its weights (Apache-2.0, as MediaPipe's):

    C=65f2549ba35cd61dfd29f402f6c21882a32fabb1
    for f in LICENSE blazebase.py blazeface.py blazeface_landmark.py anchors_face_back.npy \\
             blazeface.pth blazefaceback.pth blazeface_landmark.pth; do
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
letterboxes it to 256 x 256 and 128 x 128; the back detector finds its faces at 256 (three, one
and one, five in all) and the port's `detection2roi` and `extract_roi` cut each face out of the
original image at 192 x 192, rotated upright, for the landmark model. Inputs are RGB, NCHW, f32:
the port's own scaling, `/ 255` to [0, 1], and the range MediaPipe's graphs of the time fed the
TFLite models (TfLiteConverterCalculator's default, `zero_center`), [-1, 1]: the detectors'
pixels `/ 127.5 - 1`, the faces' [0, 1] values `x 2 - 1`.

Written, f32 little-endian and row-major unless named `.f64`, for each model `<stem>` (the port's
weight file less `.pth`: `blazeface`, the front model at 128; `blazefaceback`, the back model at
256; `blazeface_landmark`, the landmark model at 192):

    <stem>.images.input.f32      detectors: the three letterboxed images in [0, 1], [3, 3, S, S]
    <stem>.images_pm1.input.f32  detectors: the same in [-1, 1]
    <stem>.faces.input.f32       landmarks: the five faces in [0, 1], [5, 3, 192, 192]
    <stem>.faces_pm1.input.f32   landmarks: the same in [-1, 1]

and the model's raw outputs for each case, `<stem>.<case>.<output>.f32`, and again with the model
and its input in f64, `<stem>.<case>.<output>.f64`, which the tests measure torch's own rounding
against. The detectors' outputs are the port's forward pass: `regression` [N, A, 16] and `scores`
[N, A, 1], A anchors. The landmark model's are the port's network less the last two operations of
its forward pass, the division by 192 and the sigmoid, which MediaPipe's graph runs outside the
model: `landmarks` [N, 468, 3] in the input's pixels and `flag` [N, 1], a logit; the record checks
that the port's forward pass gives exactly those two operations of them. The cases:

    detectors   images        the three images in one batch, in [0, 1]
                images_pm1    the same in [-1, 1]
                <image>       each image alone, in [0, 1] (a slice of `images`)
                crop          one image, not square: the front model's rows 16..112 of the
                              Apollo 11 crew, [1, 3, 96, 128]; the back model's columns 48..208 of
                              Mae Jemison, [1, 3, 256, 160] (slices of `images`)
    landmarks   faces         the five faces in one batch, in [0, 1]
                faces_pm1     the same in [-1, 1]
                face<k>       each face alone, in [0, 1] (a slice of `faces`)

`<stem>.onnx`: torch's legacy exporter, opset 13, as `tools/export_mobilenet.py` exports, at a
batch of one and the model's size (the landmark model's network as recorded, without the two
operations above). `record.json` lists the versions, each image's faces as the port found them and
each case's shape.
"""
import hashlib
import json
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class Raw(nn.Module):
    """The port's landmark network up to its outputs, without the division by 192 and the
    sigmoid its forward pass ends with."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), "constant", 0)
        x = self.model.backbone1(x)
        landmarks = self.model.backbone2a(x).view(-1, 468, 3)
        flag = self.model.backbone2b(x).view(-1, 1)
        return landmarks, flag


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
    from blazebase import denormalize_detections, resize_pad
    from blazeface import BlazeFace
    from blazeface_landmark import BlazeFaceLandmark

    front = load(BlazeFace(back_model=False), os.path.join(port, "blazeface.pth"))
    back = load(BlazeFace(back_model=True), os.path.join(port, "blazefaceback.pth"))
    back.load_anchors(os.path.join(port, "anchors_face_back.npy"))
    mesh = load(BlazeFaceLandmark(), os.path.join(port, "blazeface_landmark.pth"))

    record = {"torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
              "images": {}, "cases": {}}
    letterboxed = {128: [], 256: []}
    faces = []
    for name in IMAGES:
        frame = np.ascontiguousarray(cv2.imread(fetch(out, name))[:, :, ::-1])
        img256, img128, scale, pad = resize_pad(frame)
        letterboxed[256].append(img256)
        letterboxed[128].append(img128)
        detections = back.predict_on_image(img256)
        detections = denormalize_detections(detections, scale, pad)
        xc, yc, size, theta = back.detection2roi(detections)
        crops, _, _ = mesh.extract_roi(frame, xc, yc, theta, size)
        faces.append(crops)
        record["images"][name] = {"size": list(frame.shape[:2]),
                                  "faces": detections[:, :4].tolist()}
        print(name, frame.shape[:2], "faces:", detections.shape[0])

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

    stem, names = "blazeface_landmark", ["landmarks", "flag"]
    raw = Raw(mesh).eval()
    x = torch.cat(faces)
    pm1 = x * 2.0 - 1.0
    write(os.path.join(out, f"{stem}.faces.input.f32"), x)
    write(os.path.join(out, f"{stem}.faces_pm1.input.f32"), pm1)
    cases = {"faces": x, "faces_pm1": pm1}
    for k in range(x.shape[0]):
        cases[f"face{k}"] = x[k:k + 1]
    for name, inp in cases.items():
        case(stem, name, inp)
        landmarks, flag = run(raw, inp, names, out, stem, name)
        # The record is the port's forward pass less its last two operations.
        port_flag, port_landmarks = mesh(inp)
        assert torch.equal(port_flag, flag.sigmoid().view(-1)), name
        assert torch.equal(port_landmarks, landmarks / 192), name
        print(stem, name, list(inp.shape), "flag logits", flag.flatten().tolist())
    torch.onnx.export(raw, (cases["face0"],), os.path.join(out, f"{stem}.onnx"),
                      input_names=["input"], output_names=names,
                      opset_version=13, dynamo=False)

    with open(os.path.join(out, "record.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
