//! The perspective warp held to OpenCV's, on the cases `tools/record_warp.py` recorded in
//! `tests/fixtures/warp`, and the degenerate maps held to a plain crop.

use std::path::PathBuf;

use dash_image::{
    Channels, GrayView, Homography, Rgb8, gray_to_nchw, to_nchw_as, warp_perspective,
};

/// `tests/fixtures/warp`, or `DASH_WARP_FIXTURES` for a binary run away from its sources.
fn fixtures() -> PathBuf {
    std::env::var_os("DASH_WARP_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/warp"))
}

const W: usize = 128;
const H: usize = 96;

fn source() -> Vec<u8> {
    let data = std::fs::read(fixtures().join("source_128x96.u8")).unwrap();
    assert_eq!(data.len(), W * H);
    data
}

struct Case {
    name: String,
    region: [usize; 4],
    matrix: [f64; 9],
    inverse_map: bool,
    width: usize,
    height: usize,
    border: u8,
}

fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(fixtures().join("cases.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cases: Vec<Case> = json
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let region: Vec<usize> = c["region"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            // The matrix by its bits, which serde_json reads exactly as integers.
            let bits: Vec<f64> = c["matrix_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| f64::from_bits(v.as_u64().unwrap()))
                .collect();
            Case {
                name: c["name"].as_str().unwrap().into(),
                region: region.try_into().unwrap(),
                matrix: bits.try_into().unwrap(),
                inverse_map: c["inverse_map"].as_bool().unwrap(),
                width: c["width"].as_u64().unwrap() as usize,
                height: c["height"].as_u64().unwrap() as usize,
                border: c["border"].as_u64().unwrap() as u8,
            }
        })
        .collect();
    assert_eq!(cases.len(), 28);
    cases
}

fn warp(data: &[u8], case: &Case) -> Vec<u8> {
    let [x, y, w, h] = case.region;
    let src = GrayView::new(data, W, H, W)
        .unwrap()
        .crop(x, y, w, h)
        .unwrap();
    let map = if case.inverse_map {
        Homography::from_inverse(case.matrix)
    } else {
        Homography::new(case.matrix)
    }
    .unwrap();
    let mut out = vec![0; case.width * case.height];
    warp_perspective(&src, &map, &mut out, case.width, case.height, case.border).unwrap();
    out
}

fn recorded(case: &Case, opencv: u32) -> Vec<u8> {
    let path = fixtures().join(format!("{}.opencv{opencv}.u8", case.name));
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), case.width * case.height, "{}", case.name);
    bytes
}

/// OpenCV 4.14's `cv2.warpPerspective` with `INTER_LINEAR` and `BORDER_CONSTANT`, byte for byte,
/// on every recorded case: identity, translations whole, sub-pixel and out of the source, scales
/// down and up, an axis-aligned crop given as the inverse map, rotations with a black and a white
/// border, two gaze normalisations (an eye, a face), a strong perspective, a map whose horizon
/// crosses the output, outputs of 5 rows and of 17 columns (OpenCV's blocks of columns are 204
/// and 17 wide there, 64 or the whole row elsewhere), positions exactly halfway between two
/// 32nds of a pixel on the axis-aligned path and the general one (rounded half to even),
/// positions that are halfway in real arithmetic from entries no float64 holds (so that the order
/// of OpenCV's sums and its blocks of columns decide the rounding: another order moves 28, 56
/// and 1 of their pixels) on both paths, the same for the homogeneous coordinate `W` on outputs
/// three blocks of columns wide, one with perspective along x alone (`M6` the only one of `M1`,
/// `M3`, `M6` and `M7` not 0, which the axis-aligned path would read as no perspective) and one
/// along both (`W` computed from the pixel's column rather than as the block's `W0` plus `M6`
/// times the column past it moves 19 and 5 of their pixels, `W0`'s own sum in another order 5 of
/// the second's), a homogeneous coordinate so small that the positions are infinite or NaN (all
/// outside) and one of 0 (all at the source's first pixel), and sources one pixel wide and 3 x 2
/// read through a stride.
#[test]
fn opencv_4_byte_for_byte() {
    let data = source();
    for case in cases() {
        let got = warp(&data, &case);
        let want = recorded(&case, 4);
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(
            differ, 0,
            "{}: {differ} pixels differ from OpenCV 4",
            case.name
        );
    }
}

/// OpenCV 5's levels against OpenCV 4's, and so against these: at most 4 apart on the recorded
/// cases but one. OpenCV 5 (5.1 here) reads each pixel at the position computed in float32,
/// where OpenCV 4 rounds it to 1/32 of a pixel, and blends in float32. Where float32 holds OpenCV
/// 5's position to a small part of 1/64 of a pixel, as it does on these maps, the two positions
/// are about 1/64 of a pixel apart at most on each axis, and a bilinear blend changes by at most
/// 255 levels a pixel along each, so the two can differ by `2 x 255 / 64` levels plus each one's
/// rounding: 8. A map whose entries are large enough loses whole pixels in float32 and has no
/// such bound. The recorded cases reach 4, on the sharpest edges. The one apart is a homogeneous
/// coordinate of 0: OpenCV 4 takes it to the position (0, 0), OpenCV 5 divides by it and puts
/// the border.
#[test]
fn opencv_5_within_4_levels() {
    const LEVELS: u8 = 4;
    let data = source();
    let mut worst = 0;
    for case in cases() {
        let got = warp(&data, &case);
        let want = recorded(&case, 5);
        if case.name == "zero_w" {
            let first = data[case.region[1] * W + case.region[0]];
            assert!(got.iter().all(|&p| p == first), "OpenCV 4 reads (0, 0)");
            assert!(
                want.iter().all(|&p| p == case.border),
                "OpenCV 5 puts the border"
            );
            continue;
        }
        let max = got
            .iter()
            .zip(&want)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        eprintln!(
            "{}: at most {max} from OpenCV 5, {differ} of {} pixels differ",
            case.name,
            got.len()
        );
        assert!(max <= LEVELS, "{}: {max} levels from OpenCV 5", case.name);
        worst = worst.max(max);
    }
    assert_eq!(worst, LEVELS, "the bound is what the cases reach");
}

fn crop_of(data: &[u8], x: usize, y: usize, w: usize, h: usize) -> Vec<u8> {
    (y..y + h)
        .flat_map(|r| data[r * W + x..r * W + x + w].iter().copied())
        .collect()
}

fn run(data: &[u8], map: &Homography, w: usize, h: usize, border: u8) -> Vec<u8> {
    let src = GrayView::new(data, W, H, W).unwrap();
    let mut out = vec![0; w * h];
    warp_perspective(&src, map, &mut out, w, h, border).unwrap();
    out
}

fn translate(tx: f64, ty: f64) -> [f64; 9] {
    [1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0]
}

/// The identity, and translations by whole pixels, given either way, are the crop they move to:
/// the same bytes, the border where the output leaves the source.
#[test]
fn identity_and_whole_translations_are_the_crop() {
    let data = source();
    let identity = Homography::new(translate(0.0, 0.0)).unwrap();
    assert_eq!(run(&data, &identity, W, H, 0), data);
    assert_eq!(
        run(&data, &identity, 50, 31, 0),
        crop_of(&data, 0, 0, 50, 31)
    );
    for (x, y, w, h) in [
        (17, 9, 64, 48),
        (0, 0, 128, 1),
        (127, 95, 1, 1),
        (3, 60, 125, 36),
    ] {
        let (tx, ty) = (-(x as f64), -(y as f64));
        let want = crop_of(&data, x, y, w, h);
        let forward = Homography::new(translate(tx, ty)).unwrap();
        let inverse = Homography::from_inverse(translate(-tx, -ty)).unwrap();
        let cropped = Homography::crop(x as f64, y as f64, w as f64, h as f64, w, h).unwrap();
        for map in [forward, inverse, cropped] {
            assert_eq!(run(&data, &map, w, h, 0), want, "{w}x{h} at ({x}, {y})");
        }
    }
    // Partly out of the source: the crop where it is in, the border elsewhere.
    let map = Homography::new(translate(10.0, -90.0)).unwrap();
    let got = run(&data, &map, 40, 20, 77);
    for (v, row) in got.chunks(40).enumerate() {
        for (u, &px) in row.iter().enumerate() {
            let (x, y) = (u as i64 - 10, v as i64 + 90);
            let want = if (0..W as i64).contains(&x) && (0..H as i64).contains(&y) {
                data[y as usize * W + x as usize]
            } else {
                77
            };
            assert_eq!(px, want, "({u}, {v})");
        }
    }
}

/// A scale by a whole factor down reads every `k`th pixel of the crop, and a scale of 1 is the
/// crop itself; with a factor along x and another along y, every `kx`th column of every `ky`th
/// row.
#[test]
fn whole_scales_are_the_crop_sampled() {
    let data = source();
    for k in [1usize, 2, 3, 5] {
        for (x, y) in [(0usize, 0usize), (7, 11)] {
            let (w, h) = ((W - x) / k, (H - y) / k);
            let want: Vec<u8> = (0..h)
                .flat_map(|v| (0..w).map(move |u| (u, v)))
                .map(|(u, v)| data[(y + k * v) * W + x + k * u])
                .collect();
            let s = 1.0 / k as f64;
            let forward = [
                s,
                0.0,
                -(x as f64) * s,
                0.0,
                s,
                -(y as f64) * s,
                0.0,
                0.0,
                1.0,
            ];
            let maps = [
                Homography::new(forward).unwrap(),
                Homography::crop(x as f64, y as f64, (k * w) as f64, (k * h) as f64, w, h).unwrap(),
            ];
            for map in maps {
                assert!(map.is_axis_aligned());
                assert_eq!(run(&data, &map, w, h, 0), want, "1/{k} at ({x}, {y})");
            }
        }
    }
    // Two scales that differ, as an eye region cut to 60 x 36 has them: every `kx`th column and
    // every `ky`th row of the crop, so that neither scale can stand for the other.
    let (w, h) = (60, 36);
    for (kx, ky, x, y) in [(2usize, 1usize, 3usize, 50usize), (1, 2, 7, 11)] {
        let want: Vec<u8> = (0..h)
            .flat_map(|v| (0..w).map(move |u| (u, v)))
            .map(|(u, v)| data[(y + ky * v) * W + x + kx * u])
            .collect();
        let (sx, sy) = (1.0 / kx as f64, 1.0 / ky as f64);
        let forward = [
            sx,
            0.0,
            -(x as f64) * sx,
            0.0,
            sy,
            -(y as f64) * sy,
            0.0,
            0.0,
            1.0,
        ];
        let cropped =
            Homography::crop(x as f64, y as f64, (kx * w) as f64, (ky * h) as f64, w, h).unwrap();
        for map in [Homography::new(forward).unwrap(), cropped] {
            assert!(map.is_axis_aligned());
            assert_eq!(
                run(&data, &map, w, h, 0),
                want,
                "1/{kx} by 1/{ky} at ({x}, {y})"
            );
        }
        assert_eq!(
            cropped.inverse(),
            [
                kx as f64, 0.0, x as f64, 0.0, ky as f64, y as f64, 0.0, 0.0, 1.0
            ]
        );
    }
}

/// A scale up by 2 reads every pixel of the crop and, between two, their mean rounded half up:
/// OpenCV's weights at half a pixel are halves.
#[test]
fn a_scale_by_2_is_the_crop_and_its_midpoints() {
    let data = source();
    let map = Homography::new([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let (w, h) = (2 * W - 1, 2 * H - 1);
    let got = run(&data, &map, w, h, 0);
    let px = |x: usize, y: usize| u32::from(data[y * W + x]);
    for v in 0..h {
        for u in 0..w {
            let (x, y) = (u / 2, v / 2);
            let want = match (u % 2, v % 2) {
                (0, 0) => px(x, y),
                (1, 0) => (px(x, y) + px(x + 1, y)).div_ceil(2),
                (0, 1) => (px(x, y) + px(x, y + 1)).div_ceil(2),
                _ => (px(x, y) + px(x + 1, y) + px(x, y + 1) + px(x + 1, y + 1) + 2) / 4,
            };
            assert_eq!(u32::from(got[v * w + u]), want, "({u}, {v})");
        }
    }
}

/// What it cannot take is refused, before anything is written.
#[test]
fn refusals() {
    let data = [0u8; 12];
    assert!(GrayView::new(&data, 0, 3, 4).is_err());
    assert!(GrayView::new(&data, 4, 0, 4).is_err());
    assert!(
        GrayView::new(&data, 5, 2, 4).is_err(),
        "a stride shorter than a row"
    );
    assert!(
        GrayView::new(&data, 4, 4, 4).is_err(),
        "more rows than the data"
    );
    assert!(
        GrayView::new(&data, 2, 3, 5).is_ok(),
        "the last row ends at its last pixel"
    );
    assert!(GrayView::new(&vec![0; 32767], 32767, 1, 32767).is_err());
    let src = GrayView::new(&data, 4, 3, 4).unwrap();
    assert!(src.crop(1, 1, 4, 1).is_err());
    assert!(src.crop(0, 2, 4, 2).is_err());
    assert_eq!(src.crop(1, 1, 3, 2).unwrap().row(1), &data[9..12]);
    // Rows past the view's last are not the view's, though the data holds them.
    let two_rows = GrayView::new(&data, 4, 2, 4).unwrap();
    assert!(two_rows.crop(0, 1, 4, 2).is_err());
    let first = src.crop(0, 0, 4, 1).unwrap();
    assert!(std::panic::catch_unwind(|| first.row(1)).is_err());
    // Sizes whose arithmetic would overflow, and empty crops, are refused, not a panic.
    assert!(GrayView::new(&[7], 1, 2, usize::MAX).is_err());
    let one = GrayView::new(&[7], 1, 1, 8).unwrap();
    assert!(one.crop(0, 1, 1, 0).is_err());
    assert!(one.crop(0, 0, 0, 1).is_err());
    assert!(one.crop(usize::MAX, 0, 1, 1).is_err());
    assert!(one.crop(0, usize::MAX, 1, 1).is_err());

    let singular = [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0];
    assert!(Homography::new(singular).is_err());
    assert!(Homography::new([f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).is_err());
    assert!(
        Homography::from_inverse([1.0, 0.0, f64::INFINITY, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).is_err()
    );
    assert!(Homography::crop(0.0, 0.0, 0.0, 1.0, 1, 1).is_err());
    assert!(Homography::crop(0.0, 0.0, 1.0, 1.0, 1, 0).is_err());
    assert!(Homography::crop(0.0, 0.0, f64::NAN, 1.0, 1, 1).is_err());

    let map = Homography::new(translate(0.0, 0.0)).unwrap();
    let mut out = [7u8; 6];
    assert!(warp_perspective(&src, &map, &mut out, 2, 2, 0).is_err());
    assert!(warp_perspective(&src, &map, &mut out, 0, 6, 0).is_err());
    assert!(warp_perspective(&src, &map, &mut out, 6, 0, 0).is_err());
    assert_eq!(out, [7; 6]);
    assert!(warp_perspective(&src, &map, &mut out, 3, 2, 0).is_ok());
}

/// Each of `M1`, `M3`, `M6` and `M7` alone takes a map off the axis-aligned path, which reads
/// `M0`, `M2`, `M4`, `M5` and `M8` only: a rotation or shear along either axis, or a perspective
/// along either. Any of the other five, or a zero of either sign, leaves it on.
#[test]
fn each_of_rotation_shear_and_perspective_leaves_the_axis_aligned_path() {
    let crop = [0.8, 0.0, 3.0, 0.0, 1.2, 5.0, 0.0, 0.0, 1.0];
    for i in 0..9 {
        let mut m = crop;
        m[i] += 0.01;
        let off = [1, 3, 6, 7].contains(&i);
        assert_eq!(
            Homography::from_inverse(m).unwrap().is_axis_aligned(),
            !off,
            "M{i} of {m:?}"
        );
        if off {
            m[i] = -0.0;
            assert!(
                Homography::from_inverse(m).unwrap().is_axis_aligned(),
                "M{i} -0"
            );
        }
    }
}

/// The inverse is `cv::invert`'s, taken from a matrix and given back.
#[test]
fn the_map_is_the_matrix_inverted() {
    let m = [0.9, -0.2, 14.0, 0.15, 1.1, -3.0, 0.001, -0.002, 1.0];
    let inv = Homography::new(m).unwrap().inverse();
    for r in 0..3 {
        for c in 0..3 {
            let p: f64 = (0..3).map(|k| m[3 * r + k] * inv[3 * k + c]).sum();
            let want = if r == c { 1.0 } else { 0.0 };
            assert!((p - want).abs() < 1e-14, "({r}, {c}): {p}");
        }
    }
    assert_eq!(Homography::from_inverse(m).unwrap().inverse(), m);
    // A determinant of 1e-301 is not 0: OpenCV inverts it, and so does this.
    let tiny = [1e-150, 0.0, 0.0, 0.0, 1e-151, 0.0, 0.0, 0.0, 1.0];
    let inv = Homography::new(tiny).unwrap().inverse();
    assert!((inv[0] / 1e150 - 1.0).abs() < 1e-15 && (inv[4] / 1e151 - 1.0).abs() < 1e-15);
    assert!(!Homography::new(m).unwrap().is_axis_aligned());
}

/// The warp's pixels normalised for a model fed one channel or the same channel three times:
/// the values `to_nchw_as` gives them, written into the caller's buffer.
#[test]
fn one_channel_is_normalised_into_the_callers_buffer() {
    let data = source();
    let pixels = &data[..60 * 36];
    let rgb = Rgb8 {
        width: 60,
        height: 36,
        data: pixels.iter().flat_map(|&p| [p, p, p]).collect(),
    };
    for (channels, mean, std) in [
        (Channels::Gray, vec![0.45f32], vec![0.226f32]),
        (
            Channels::GrayAsRgb,
            vec![0.485, 0.456, 0.406],
            vec![0.229, 0.224, 0.225],
        ),
    ] {
        let want = to_nchw_as(&rgb, channels, &mean, &std).unwrap();
        let mut out = vec![f32::NAN; want.len()];
        gray_to_nchw(pixels, channels, &mean, &std, &mut out).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&out), bits(&want), "{channels:?}");
    }
    let mut out = vec![0f32; 3 * 4];
    assert!(gray_to_nchw(&[0; 4], Channels::Rgb, &[0.0; 3], &[1.0; 3], &mut out).is_err());
    assert!(gray_to_nchw(&[0; 4], Channels::GrayAsRgb, &[0.0], &[1.0], &mut out).is_err());
    assert!(gray_to_nchw(&[0; 4], Channels::Gray, &[0.0], &[1.0], &mut out).is_err());
    assert!(gray_to_nchw(&[0; 4], Channels::GrayAsRgb, &[0.0; 3], &[1.0; 3], &mut out).is_ok());
}
