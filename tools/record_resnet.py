#!/usr/bin/env python3
"""Record torchvision's ResNet-18, ResNet-34 and ResNet-50 on its published ImageNet weights, for
the tests that hold dash-models' ResNet to torch, and export each to ONNX for tract.

Requires torch, torchvision and Pillow (the CPU builds are enough). The checkpoints are read as
downloaded, with no hub involved:

    curl -LO https://download.pytorch.org/models/resnet18-f37072fd.pth   # and the three below
    python tools/record_resnet.py <checkpoints dir> [out dir]          # default out: fixtures/resnet

The inputs are the Samoyed of the MobileNetV3-Small fixtures (`dog.jpg`, which
`tools/export_mobilenet.py` downloads, in `$DASH_FIXTURES`, default `fixtures/`), preprocessed by
torchvision's own ImageNet transform, torch on one thread:

    input_1x3x224x224.f32   resized to 256, centre crop 224 (the transform of every checkpoint
                            here but ResNet-50's second weights, which were trained on a resize
                            to 232: they are recorded on this input too, so their logits are
                            torch's on it, not on their own preprocessing; the bits of
                            `fixtures/input_1x3x224x224.f32`)
    input_1x3x448x448.f32   resized to 512, centre crop 448

For each checkpoint `<stem>` (its file name less `.pth`), torch's logits in eval mode, f32,
row-major, each case a file `<stem>.<case>.f32`:

    224       the 224 input, [1, 1000]
    448       the 448 input, [1, 1000]
    197x251   rows 13..210 and columns 29..280 of the 448 input, odd on both axes, [1, 1000]
    batch2    the 224 input and its mirror image (columns reversed), [2, 1000]

and `<stem>.<size>.onnx` at 224 (every checkpoint) and at 448 (ResNet-18, and ResNet-50's first
weights): torch's legacy exporter, opset 13, as `tools/export_mobilenet.py` exports, at a fixed
input shape. `record.json` lists the cases, each checkpoint's torch top-1 per case, and the
versions that wrote them.
"""
import json
import os
import sys

import torch
import torchvision
from PIL import Image
from torchvision.models import resnet18, resnet34, resnet50
from torchvision.transforms._presets import ImageClassification

CHECKPOINTS = {
    "resnet18-f37072fd": (resnet18, [224, 448]),
    "resnet34-b627a593": (resnet34, [224]),
    "resnet50-0676ba61": (resnet50, [224, 448]),
    "resnet50-11ad3fa6": (resnet50, [224]),
}

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def write(path, tensor):
    tensor.detach().contiguous().numpy().astype("<f4").tofile(path)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ckpts = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "fixtures/resnet")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)

    fixtures = os.environ.get("DASH_FIXTURES", os.path.join(ROOT, "fixtures"))
    image = Image.open(os.path.join(fixtures, "dog.jpg")).convert("RGB")
    x224 = ImageClassification(crop_size=224, resize_size=256)(image).unsqueeze(0)
    x448 = ImageClassification(crop_size=448, resize_size=512)(image).unsqueeze(0)
    write(os.path.join(out, "input_1x3x224x224.f32"), x224)
    write(os.path.join(out, "input_1x3x448x448.f32"), x448)
    cases = {
        "224": x224,
        "448": x448,
        "197x251": x448[:, :, 13:210, 29:280].contiguous(),
        "batch2": torch.cat([x224, x224.flip(3)]).contiguous(),
    }

    record = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cases": {k: list(v.shape) for k, v in cases.items()},
        "top1": {},
    }
    for stem, (build, onnx_sizes) in CHECKPOINTS.items():
        model = build()
        state = torch.load(os.path.join(ckpts, f"{stem}.pth"), map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        top1 = {}
        with torch.no_grad():
            for case, x in cases.items():
                logits = model(x)
                write(os.path.join(out, f"{stem}.{case}.f32"), logits)
                top1[case] = logits.argmax(1).tolist()
        record["top1"][stem] = top1
        print(stem, top1)
        for size in onnx_sizes:
            x = x224 if size == 224 else x448
            torch.onnx.export(model, (x,), os.path.join(out, f"{stem}.{size}.onnx"),
                              input_names=["input"], output_names=["logits"],
                              opset_version=13, dynamo=False)
    with open(os.path.join(out, "record.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
