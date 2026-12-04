#!/usr/bin/env python3
"""Record OpenCV's perspective warp of a single-channel 8-bit image, for the tests that hold
dash-image's `warp_perspective` to it.

Requires numpy and OpenCV's Python package (`opencv-python-headless`). Usage, from the
repository's root, once under OpenCV 4 and once under OpenCV 5:

    python tools/record_warp.py

writes into crates/dash-image/tests/fixtures/warp/:

    source_128x96.u8          the source, 128 x 96 pixels, row-major: a gradient, a checkerboard's
                              edges, a disc and noise from a fixed seed, so that every level and
                              every kind of edge occurs; the same bytes on every run
    cases.json                each case: the source region (all of it, or a few pixels of it to
                              test a narrow source and a row stride), the 3x3 matrix row-major,
                              whether it maps the output to the source (`WARP_INVERSE_MAP`) or,
                              as `cv2.warpPerspective` takes it by default, the source to the
                              output, the output's width and height and the border's level; each
                              matrix entry as a float64 and as its bits, an integer a reader takes
                              exactly
    <case>.opencv<N>.u8       `cv2.warpPerspective(region, m, (width, height),
                              flags=INTER_LINEAR [| WARP_INVERSE_MAP],
                              borderMode=BORDER_CONSTANT, borderValue=border)` under OpenCV N,
                              row-major
    opencv<N>.json            the OpenCV version that wrote them

OpenCV 4 (recorded under 4.14.0) blends at 1/32 of a pixel in 15-bit fixed point; OpenCV 5
(5.1.0) at the position computed in float32 and in float32 arithmetic. dash-image follows the
first, read from OpenCV 4.13's and 4.14's source, which compute this warp alike; `tests/warp.rs`
says how near it is to the second.

The source and the matrices are made here from fixed numbers and a fixed seed, so a rerun
writes the same `source_128x96.u8` and `cases.json`; the script refuses to overwrite them with
anything else.
"""
import json
import os
import struct
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "crates/dash-image/tests/fixtures/warp")
W, H = 128, 96


def source():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = 30.0 + 1.1 * xx + 0.7 * yy
    img += 60.0 * (((xx // 16) + (yy // 16)) % 2)
    img[(xx - 84.0) ** 2 + (yy - 38.0) ** 2 < 15.0**2] = 235.0
    img[(xx - 30.0) ** 2 + (yy - 70.0) ** 2 < 9.0**2] = 4.0
    img += np.random.default_rng(202).normal(0.0, 7.0, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def rotation(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def gaze_normalisation(out_w, out_h, focal_n, head_yaw, head_pitch, head_roll, centre):
    """Zhang, Sugano and Bulling's data normalisation (ETRA 2018): the matrix that takes the
    camera's image of the face to a virtual camera looking straight at it from a fixed distance,
    `C_n S R C^-1`, for a camera of focal length 150 px centred on this source."""
    camera = np.array([[150.0, 0.0, W / 2], [0.0, 150.0, H / 2], [0.0, 0.0, 1.0]])
    centre = np.asarray(centre, dtype=np.float64)
    distance = np.linalg.norm(centre)
    head = rotation(1, head_yaw) @ rotation(0, head_pitch) @ rotation(2, head_roll)
    z = centre / distance
    x = np.cross(head[:, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    s = np.diag([1.0, 1.0, 600.0 / distance])
    c_n = np.array([[focal_n, 0.0, out_w / 2], [0.0, focal_n, out_h / 2], [0.0, 0.0, 1.0]])
    return c_n @ s @ r @ np.linalg.inv(camera)


def about(cx, cy, degrees, scale):
    """Rotation by `degrees` and scaling about (cx, cy), then (cx, cy) moved to the origin."""
    c, s = np.cos(np.radians(degrees)) * scale, np.sin(np.radians(degrees)) * scale
    return np.array([[c, -s, -cx * c + cy * s], [s, c, -cx * s - cy * c], [0.0, 0.0, 1.0]])


def translate(tx, ty):
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def cases():
    """(name, region (x, y, w, h), matrix, inverse map, out width, out height, border)."""
    whole = (0, 0, W, H)
    return [
        ("identity", whole, np.eye(3), False, 64, 48, 0),
        ("translate_whole", whole, translate(-17.0, -9.0), False, 64, 48, 0),
        ("translate_out", whole, translate(23.0, -71.0), False, 64, 48, 77),
        ("translate_subpixel", whole, translate(-10.37, -5.81), False, 64, 48, 0),
        ("scale_down", whole, np.diag([0.43, 0.61, 1.0]), False, 50, 40, 0),
        ("scale_up", whole, translate(-30.0, -20.0) @ np.diag([2.5, 2.5, 1.0]) @ translate(-0.2, 0.0), False, 96, 80, 0),
        ("crop_scale_inverse", whole, np.array([[0.75, 0.0, 21.5], [0.0, 1.25, 7.25], [0.0, 0.0, 1.0]]), True, 70, 41, 0),
        ("rotate", whole, translate(48.0, 36.0) @ about(64.0, 48.0, 17.0, 1.2), False, 96, 72, 0),
        ("rotate_white_border", whole, translate(40.0, 40.0) @ about(64.0, 48.0, -63.0, 0.7), False, 80, 80, 255),
        ("gaze_eye", whole, gaze_normalisation(60, 36, 300.0, 12.0, -8.0, 6.0, [30.0, -20.0, 600.0]), False, 60, 36, 0),
        ("gaze_face", whole, gaze_normalisation(112, 112, 160.0, -25.0, 15.0, -10.0, [-60.0, 35.0, 450.0]), False, 112, 112, 0),
        ("perspective_strong", whole, np.array([[1.0, 0.2, -5.0], [0.1, 1.0, -3.0], [0.004, 0.006, 1.0]]), False, 100, 70, 0),
        # The homogeneous coordinate crosses 0 between rows 20 and 21: above, the source seen
        # through a negative one, below through a positive one.
        ("horizon", whole, np.array([[1.0, 0.0, -45.0], [0.0, 1.0, -30.0], [0.0, 0.02, -0.41]]), True, 90, 70, 128),
        ("short_rows", whole, np.array([[0.5, 0.03, 3.0], [-0.02, 0.4, 40.0], [0.0001, 0.0002, 1.0]]), True, 230, 5, 0),
        ("tall", whole, translate(8.0, 75.0) @ about(64.0, 48.0, 5.0, 0.9), False, 17, 150, 0),
        # Positions exactly halfway between two 32nds of a pixel, rounded half to even: down
        # on the crop's columns and rows, up and down on the rotation's.
        ("tie_crop", whole, np.array([[0.5, 0.0, 5.0 + 1 / 64], [0.0, 1.0, 2.0 + 1 / 64], [0.0, 0.0, 1.0]]), True, 70, 40, 0),
        ("tie_rotate", whole, np.array([[0.0, -1.0, 60.0 + 1 / 64], [1.0, 0.0, -10.0 - 1 / 64], [0.0, 0.0, 1.0]]), False, 60, 50, 0),
        # Positions halfway between two 32nds in real arithmetic, from entries no float64 holds,
        # so that the order of OpenCV's sums and its blocks of columns decide the rounding: on
        # the axis-aligned maps, and on the same maps with an entry of 1e-300, which moves no
        # position but takes the general path.
        ("near_tie_blocks", whole, np.array([[0.1, 0.0, 3 + 1 / 64], [0.0, 1.3, 5 + 1 / 64], [0.0, 0.0, 1.0]]), True, 150, 10, 0),
        ("near_tie_blocks_general", whole, np.array([[0.1, 0.0, 3 + 1 / 64], [1e-300, 1.3, 5 + 1 / 64], [0.0, 0.0, 1.0]]), True, 150, 10, 0),
        ("near_tie_columns", whole, np.array([[1.1, 0.0, 3 + 1 / 64], [0.0, 0.1, 5 + 1 / 64], [0.0, 0.0, 1.0]]), True, 150, 40, 0),
        ("near_tie_columns_general", whole, np.array([[1.1, 0.0, 3 + 1 / 64], [1e-300, 0.1, 5 + 1 / 64], [0.0, 0.0, 1.0]]), True, 150, 40, 0),
        ("near_tie_sum", whole, np.array([[-0.1, 0.6, 19 + 1 / 64], [-0.7, 0.9, 20 + 1 / 64], [0.0, 0.0, 1.0]]), True, 150, 40, 0),
        # The same for the homogeneous coordinate, on outputs of three blocks of columns: W of
        # the block's first column plus M6 times the column past it, which another order rounds
        # otherwise where a position is halfway in real arithmetic. The first has perspective
        # along x alone (M6 the only one of M1, M3, M6 and M7 not 0); the second along both, so
        # that W0's own sum is in it.
        ("near_tie_w", whole, np.array([[0.9, 0.0, 5 + 1 / 64], [0.0, 0.8, 5 + 1 / 64], [0.01, 0.0, 1.0]]), True, 150, 40, 0),
        ("near_tie_w0", whole, np.array([[0.8, 0.0, 20 + 1 / 64], [0.0, 1.2, 5 + 1 / 64], [0.01, 0.02, 1.0]]), True, 150, 40, 0),
        # A homogeneous coordinate so small that 32 over it is infinite: the positions are
        # infinite, or NaN where the numerator is 0, and every one outside the source.
        ("vanishing_w", whole, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-308]]), True, 20, 10, 99),
        # A homogeneous coordinate of 0, which OpenCV takes to the position (0, 0).
        ("zero_w", whole, np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 4.0], [0.0, 0.0, 0.0]]), True, 20, 10, 99),
        ("narrow_source", (40, 30, 1, 4), translate(1.5, 0.5) @ np.diag([2.0, 2.0, 1.0]), False, 6, 10, 200),
        ("tiny_source", (70, 20, 3, 2), translate(0.5, 0.5) @ np.diag([3.3, 3.3, 1.0]), False, 13, 9, 0),
    ]


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def write_once(path, data, mode):
    """Write `data`, or check that the file holds it already."""
    if os.path.exists(path):
        old = open(path, "rb" if "b" in mode else "r").read()
        if old != data:
            sys.exit(f"{path} differs from what this run makes; refusing to overwrite it")
        return
    open(path, mode).write(data)


def main():
    os.makedirs(OUT, exist_ok=True)
    src = source()
    write_once(os.path.join(OUT, f"source_{W}x{H}.u8"), src.tobytes(), "wb")
    major = cv2.__version__.split(".")[0]
    recorded = []
    for name, (x, y, w, h), m, inverse, out_w, out_h, border in cases():
        recorded.append({
            "name": name,
            "region": [x, y, w, h],
            "matrix": [float(v) for v in m.reshape(-1)],
            "matrix_bits": [bits(v) for v in m.reshape(-1)],
            "inverse_map": inverse,
            "width": out_w,
            "height": out_h,
            "border": border,
        })
    # The cases first, so that no output is written for a case the file does not hold.
    write_once(os.path.join(OUT, "cases.json"), json.dumps(recorded, indent=1) + "\n", "w")
    for name, (x, y, w, h), m, inverse, out_w, out_h, border in cases():
        region = np.ascontiguousarray(src[y : y + h, x : x + w])
        flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if inverse else 0)
        out = cv2.warpPerspective(
            region, m, (out_w, out_h), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border,
        )
        assert out.shape == (out_h, out_w) and out.dtype == np.uint8
        open(os.path.join(OUT, f"{name}.opencv{major}.u8"), "wb").write(out.tobytes())
        print(f"{name}: {w}x{h} -> {out_w}x{out_h}, OpenCV {cv2.__version__}")
    json.dump({"opencv": cv2.__version__}, open(os.path.join(OUT, f"opencv{major}.json"), "w"))
    open(os.path.join(OUT, f"opencv{major}.json"), "a").write("\n")


if __name__ == "__main__":
    main()
