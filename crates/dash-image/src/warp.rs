//! A perspective warp of one 8-bit channel, gray or infrared: a 3x3 homography, bilinear, the
//! pixels outside the source a constant.
//!
//! Appearance-based gaze estimation normalises its input first (Zhang, Sugano and Bulling,
//! ETRA 2018): a homography computed from the head pose takes the face or an eye to a virtual
//! camera, and the network sees that camera's image. Training and inference must produce the
//! same pixels, so both take them from here.
//!
//! The warp is OpenCV 4's `cv2.warpPerspective(src, m, (width, height), flags=INTER_LINEAR,
//! borderMode=BORDER_CONSTANT, borderValue=border)` byte for byte, as OpenCV 4.14.0 computes it on
//! x86-64 (the version `tests/warp.rs` holds it to; the arithmetic below was read from 4.13's and
//! 4.14's source, which compute this warp alike):
//!
//! - the matrix inverted as `cv::invert` inverts a 3x3 in float64, its cofactors times the
//!   reciprocal of its determinant (or taken as it is, given as the output-to-source map, as
//!   `WARP_INVERSE_MAP` takes it);
//! - each output pixel's source position in float64, in OpenCV's order of operations, from the
//!   first column of the block of output OpenCV computes it in, times 32 over the homogeneous
//!   coordinate, rounded half to even: a position in 1/32 of a pixel;
//! - the four pixels around it blended with OpenCV's 15-bit weights, `(32 - fy)(32 - fx) 32` and
//!   the like for a fraction `fx / 32`, `fy / 32`, rounded half up; a pixel with no neighbour in
//!   the source is the border, one with some has the border for the missing ones.
//!
//! Everything after the position is integer arithmetic, and the position's float64 arithmetic
//! is IEEE's, which Rust neither fuses nor reorders, so every platform gives the same bytes.
//! OpenCV 5 computes the position and the blend in float32 instead, without the 1/32 grid; its
//! output differs from OpenCV 4's, and from this, by the levels `tests/warp.rs` states.
//!
//! An axis-aligned matrix, a crop and a scale with no rotation or perspective, takes a faster
//! path: each column's position is computed once and each row's once, by the same arithmetic,
//! so the bytes are the general path's.
//!
//! The caller gives the output buffer, and nothing is allocated but a refusal's message.

/// A single-channel 8-bit image, borrowed: `height` rows of `width` pixels, row `r` starting at
/// `data[r * stride]`.
#[derive(Clone, Copy, Debug)]
pub struct GrayView<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

/// OpenCV keeps a source position in 16 bits; an image must be narrower and shorter.
const MAX_SIDE: usize = i16::MAX as usize;

impl<'a> GrayView<'a> {
    /// `data` holds `height` rows of `width` pixels, each `stride` bytes after the last; the last
    /// row may end at its last pixel. Both sides at least 1 and less than 32767.
    pub fn new(data: &'a [u8], width: usize, height: usize, stride: usize) -> Result<Self, String> {
        if width == 0 || height == 0 || width >= MAX_SIDE || height >= MAX_SIDE {
            return Err(format!(
                "a {width}x{height} image: each side must be at least 1 and less than {MAX_SIDE}"
            ));
        }
        if stride < width {
            return Err(format!(
                "a row stride of {stride} for rows of {width} pixels"
            ));
        }
        let needed = (height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width));
        if needed.is_none_or(|needed| data.len() < needed) {
            return Err(format!(
                "{} bytes for {height} rows of {width} pixels a stride of {stride} apart",
                data.len()
            ));
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }

    /// Its width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Its height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The `width x height` region whose top-left pixel is `(x, y)`, the same bytes; both sides
    /// at least 1.
    pub fn crop(&self, x: usize, y: usize, width: usize, height: usize) -> Result<Self, String> {
        let inside =
            |at: usize, n: usize, of: usize| at.checked_add(n).is_some_and(|end| end <= of);
        if width == 0
            || height == 0
            || !inside(x, width, self.width)
            || !inside(y, height, self.height)
        {
            return Err(format!(
                "a {width}x{height} region at ({x}, {y}) of a {}x{} image",
                self.width, self.height
            ));
        }
        let start = y * self.stride + x;
        Self::new(&self.data[start..], width, height, self.stride)
    }

    /// Row `r`, its `width` pixels.
    ///
    /// # Panics
    ///
    /// If `r` is not less than the height.
    pub fn row(&self, r: usize) -> &'a [u8] {
        assert!(r < self.height, "row {r} of {} rows", self.height);
        &self.data[r * self.stride..r * self.stride + self.width]
    }

    fn at(&self, x: i32, y: i32) -> u8 {
        self.data[y as usize * self.stride + x as usize]
    }
}

/// Where each output pixel is read from in the source: the output-to-source map, row-major,
/// `(x, y, w) = M (u, v, 1)` read at `(x / w, y / w)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Homography {
    inverse: [f64; 9],
}

impl Homography {
    /// From `m`, row-major, mapping the source to the output, as `cv2.warpPerspective(src, m,
    /// ...)` takes it by default; inverted as `cv::invert` inverts a 3x3 in float64. A matrix
    /// with an entry that is not finite, or whose determinant is 0, is refused (OpenCV warps the
    /// latter with a matrix of zeros).
    pub fn new(m: [f64; 9]) -> Result<Self, String> {
        finite(&m)?;
        let s = |r: usize, c: usize| m[3 * r + c];
        let det = s(0, 0) * (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1))
            - s(0, 1) * (s(1, 0) * s(2, 2) - s(1, 2) * s(2, 0))
            + s(0, 2) * (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0));
        if det == 0.0 {
            return Err(format!("the homography {m:?} is singular"));
        }
        let d = 1.0 / det;
        let inverse = [
            (s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1)) * d,
            (s(0, 2) * s(2, 1) - s(0, 1) * s(2, 2)) * d,
            (s(0, 1) * s(1, 2) - s(0, 2) * s(1, 1)) * d,
            (s(1, 2) * s(2, 0) - s(1, 0) * s(2, 2)) * d,
            (s(0, 0) * s(2, 2) - s(0, 2) * s(2, 0)) * d,
            (s(0, 2) * s(1, 0) - s(0, 0) * s(1, 2)) * d,
            (s(1, 0) * s(2, 1) - s(1, 1) * s(2, 0)) * d,
            (s(0, 1) * s(2, 0) - s(0, 0) * s(2, 1)) * d,
            (s(0, 0) * s(1, 1) - s(0, 1) * s(1, 0)) * d,
        ];
        finite(&inverse)?;
        Ok(Self { inverse })
    }

    /// From `m`, row-major, mapping the output to the source, as `cv2.warpPerspective` takes it
    /// with `WARP_INVERSE_MAP`. An entry that is not finite is refused.
    pub fn from_inverse(m: [f64; 9]) -> Result<Self, String> {
        finite(&m)?;
        Ok(Self { inverse: m })
    }

    /// The axis-aligned crop of `width x height` source pixels whose top-left corner is `(x, y)`,
    /// scaled to `out_width x out_height`: output pixel `(u, v)` is read at
    /// `(x + u width / out_width, y + v height / out_height)`, the map
    /// `[[width / out_width, 0, x], [0, height / out_height, y], [0, 0, 1]]` as
    /// `WARP_INVERSE_MAP` takes it. Sizes must be positive and finite.
    pub fn crop(
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        out_width: usize,
        out_height: usize,
    ) -> Result<Self, String> {
        if !(width > 0.0 && height > 0.0 && out_width > 0 && out_height > 0) {
            return Err(format!(
                "a crop of {width}x{height} to {out_width}x{out_height}: sizes must be positive"
            ));
        }
        let (sx, sy) = (width / out_width as f64, height / out_height as f64);
        Self::from_inverse([sx, 0.0, x, 0.0, sy, y, 0.0, 0.0, 1.0])
    }

    /// The output-to-source map, row-major.
    pub fn inverse(&self) -> [f64; 9] {
        self.inverse
    }

    /// Whether each output column reads one source column, and each row one row: no rotation,
    /// shear or perspective.
    pub fn is_axis_aligned(&self) -> bool {
        let m = &self.inverse;
        m[1] == 0.0 && m[3] == 0.0 && m[6] == 0.0 && m[7] == 0.0
    }
}

fn finite(m: &[f64; 9]) -> Result<(), String> {
    if m.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!(
            "the homography {m:?} has an entry that is not finite"
        ))
    }
}

/// OpenCV's `INTER_BITS`: positions in 1/32 of a pixel.
const INTER_BITS: u32 = 5;
const INTER_TAB_SIZE: i32 = 1 << INTER_BITS;
/// OpenCV's `INTER_REMAP_COEF_BITS`: the weights sum to `1 << 15`.
const COEF_BITS: u32 = 15;
/// OpenCV's `BLOCK_SZ`: it computes positions for blocks of at most 32 x 32 output pixels.
const BLOCK: usize = 32;

/// The source pixel at or before a position and the fraction past it, in 32nds: OpenCV's
/// `saturate_cast<int>` of the position times 32 (rounded half to even, a NaN taken as the
/// greatest), its integer part, its fraction as `& 31`. OpenCV keeps the integer part in 16 bits,
/// saturated; a source is narrower and shorter than 32767, so a position past that is outside it
/// either way, and the part is kept whole.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tap {
    at: i32,
    frac: i32,
}

/// `(numerator)(32 / w)`, held to an `int`, as OpenCV's `warpPerspectiveBlockline`: `as`
/// saturates as its clamp to `INT_MIN` and `INT_MAX` does.
fn tap(numerator: f64, scale: f64) -> Tap {
    let f = numerator * scale;
    // std::min and std::max as OpenCV calls them take a NaN to INT_MAX.
    let fixed = if f.is_nan() {
        i32::MAX
    } else {
        f.round_ties_even() as i32
    };
    Tap {
        at: fixed >> INTER_BITS,
        frac: fixed & (INTER_TAB_SIZE - 1),
    }
}

/// `32 / w`, or 0 where `w` is 0.
fn scale_of(w: f64) -> f64 {
    if w != 0.0 {
        INTER_TAB_SIZE as f64 / w
    } else {
        0.0
    }
}

/// The four weights OpenCV's `initInterTab2D` gives a fraction `(fx, fy)` in 32nds: the
/// products of the one-dimensional weights `(32 - f, f) / 32`, times `1 << 15`. At `(0, 0)` the
/// first is 1 x `1 << 15`, which a `short` holds as 32767; the sum's 1 short goes to the
/// fourth (the table's correction looks at entries past the four), which changes no 8-bit
/// value.
fn weights(fx: i32, fy: i32) -> [i32; 4] {
    if fx == 0 && fy == 0 {
        return [32767, 0, 0, 1];
    }
    let (gx, gy) = (INTER_TAB_SIZE - fx, INTER_TAB_SIZE - fy);
    let unit = (1 << COEF_BITS) / (INTER_TAB_SIZE * INTER_TAB_SIZE);
    [
        gy * gx * unit,
        gy * fx * unit,
        fy * gx * unit,
        fy * fx * unit,
    ]
}

/// One output pixel from its source taps: OpenCV's `remapBilinear` for one channel with a
/// constant border.
#[inline]
fn sample(src: &GrayView, x: Tap, y: Tap, border: u8) -> u8 {
    let (w, h) = (src.width as i32, src.height as i32);
    let (sx, sy) = (x.at, y.at);
    let k = weights(x.frac, y.frac);
    let v = if (sx as u32) < (w - 1) as u32 && (sy as u32) < (h - 1) as u32 {
        [
            src.at(sx, sy),
            src.at(sx + 1, sy),
            src.at(sx, sy + 1),
            src.at(sx + 1, sy + 1),
        ]
    } else if sx >= w || sx + 1 < 0 || sy >= h || sy + 1 < 0 {
        return border;
    } else {
        let px = |x: i32, y: i32| {
            if (0..w).contains(&x) && (0..h).contains(&y) {
                src.at(x, y)
            } else {
                border
            }
        };
        [
            px(sx, sy),
            px(sx + 1, sy),
            px(sx, sy + 1),
            px(sx + 1, sy + 1),
        ]
    };
    let sum: i32 = v.iter().zip(k).map(|(&p, w)| i32::from(p) * w).sum();
    ((sum + (1 << (COEF_BITS - 1))) >> COEF_BITS).clamp(0, 255) as u8
}

/// The width of the blocks OpenCV computes positions in: `min(32 * 32 / min(16, height),
/// width)`.
fn block_width(width: usize, height: usize) -> usize {
    (BLOCK * BLOCK / (BLOCK / 2).min(height)).min(width)
}

/// Warps `src` into `out`, `width x height` pixels row-major (`out.len()` exactly their
/// product): each output pixel is the bilinear blend of the four source pixels around where `h`
/// reads it, `border` standing in for those outside the source. OpenCV 4's
/// `cv2.warpPerspective` with `INTER_LINEAR` and `BORDER_CONSTANT`, byte for byte (the module's
/// documentation says how). Allocates nothing, unless it refuses: its message is formatted.
pub fn warp_perspective(
    src: &GrayView,
    h: &Homography,
    out: &mut [u8],
    width: usize,
    height: usize,
    border: u8,
) -> Result<(), String> {
    check_output(out, width, height)?;
    if h.is_axis_aligned() {
        warp_axis_aligned(src, h, out, width, height, border);
    } else {
        warp_general(src, h, out, width, height, border);
    }
    Ok(())
}

fn check_output(out: &[u8], width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "an output of {width}x{height}: both sides must be at least 1"
        ));
    }
    if Some(out.len()) != width.checked_mul(height) {
        return Err(format!(
            "an output buffer of {} bytes for {width}x{height} pixels",
            out.len()
        ));
    }
    Ok(())
}

/// Every pixel's position computed as OpenCV computes it: per row and per block of columns, the
/// block's first column's `M (x, y, 1)`, then for each column `x1` past it
/// `(X0 + M0 x1)(32 / (W0 + M6 x1))`.
fn warp_general(
    src: &GrayView,
    h: &Homography,
    out: &mut [u8],
    width: usize,
    height: usize,
    border: u8,
) {
    let m = &h.inverse;
    let bw = block_width(width, height);
    for (v, row) in out.chunks_exact_mut(width).enumerate() {
        let y = v as f64;
        for (b, block) in row.chunks_mut(bw).enumerate() {
            let x = (b * bw) as f64;
            let x0 = m[0] * x + m[1] * y + m[2];
            let y0 = m[3] * x + m[4] * y + m[5];
            let w0 = m[6] * x + m[7] * y + m[8];
            for (x1, px) in block.iter_mut().enumerate() {
                let x1 = x1 as f64;
                let scale = scale_of(w0 + m[6] * x1);
                let tx = tap(x0 + m[0] * x1, scale);
                let ty = tap(y0 + m[3] * x1, scale);
                *px = sample(src, tx, ty, border);
            }
        }
    }
}

/// Columns at a time, on the stack.
const COLUMNS: usize = 64;

/// The general path's arithmetic where `M1`, `M3`, `M6` and `M7` are 0: a column's position
/// does not depend on the row nor a row's on the column, so each is computed once, by the same
/// operations (a term that is 0 adds nothing, and only the sign of a zero could differ, which
/// rounds to the same position).
fn warp_axis_aligned(
    src: &GrayView,
    h: &Homography,
    out: &mut [u8],
    width: usize,
    height: usize,
    border: u8,
) {
    let m = &h.inverse;
    let bw = block_width(width, height);
    let scale = scale_of(m[8]);
    let mut columns = [Tap::default(); COLUMNS];
    for first in (0..width).step_by(COLUMNS) {
        let n = COLUMNS.min(width - first);
        for (i, tx) in columns[..n].iter_mut().enumerate() {
            let u = first + i;
            let (x, x1) = ((u / bw * bw) as f64, (u % bw) as f64);
            *tx = tap((m[0] * x + m[2]) + m[0] * x1, scale);
        }
        for v in 0..height {
            let ty = tap(m[4] * v as f64 + m[5], scale);
            let row = &mut out[v * width + first..v * width + first + n];
            for (px, &tx) in row.iter_mut().zip(&columns[..n]) {
                *px = sample(src, tx, ty, border);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(w: usize, h: usize) -> Vec<u8> {
        (0..w * h).map(|i| ((i * 7919) % 251) as u8).collect()
    }

    #[test]
    fn the_axis_aligned_path_is_the_general_path() {
        let data = pattern(37, 29);
        let src = GrayView::new(&data, 37, 29, 37).unwrap();
        let maps = [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.37, 0.0, 3.3, 0.0, 1.71, -2.25, 0.0, 0.0, 1.0],
            [2.5, -0.0, -4.0, 0.0, 0.4, 7.9, -0.0, 0.0, 1.3],
            [-1.1, 0.0, 30.0, 0.0, -0.9, 20.0, 0.0, 0.0, 0.7],
            [0.031, 0.0, 0.0, 0.0, 0.029, 0.0, 0.0, 0.0, 1.0],
        ];
        for m in maps {
            let h = Homography::from_inverse(m).unwrap();
            assert!(h.is_axis_aligned());
            for (w, ht) in [(45, 33), (130, 7), (64, 16), (65, 17), (3, 200)] {
                let (mut a, mut b) = (vec![0; w * ht], vec![0; w * ht]);
                warp_general(&src, &h, &mut a, w, ht, 9);
                warp_axis_aligned(&src, &h, &mut b, w, ht, 9);
                assert_eq!(a, b, "{m:?} to {w}x{ht}");
            }
        }
    }

    #[test]
    fn the_weights_are_opencvs_table() {
        for fy in 0..32 {
            for fx in 0..32 {
                let w = weights(fx, fy);
                // initInterTab2D: the float products times 32768, saturated to a short.
                let one = |f: i32| [1.0 - f as f32 / 32.0, f as f32 / 32.0];
                let (ty, tx) = (one(fy), one(fx));
                let mut want = [0i32; 4];
                for k1 in 0..2 {
                    for k2 in 0..2 {
                        want[2 * k1 + k2] = ((ty[k1] * tx[k2] * 32768.0).round() as i32).min(32767);
                    }
                }
                let sum: i32 = want.iter().sum();
                if sum != 32768 {
                    want[3] += 32768 - sum;
                }
                assert_eq!(w, want, "({fx}, {fy})");
            }
        }
    }
}
