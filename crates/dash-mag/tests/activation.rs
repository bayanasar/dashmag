//! `relu`, `hard_sigmoid` and `hard_swish` against their definitions in f64, their gradients
//! through `vjp` against their derivatives, the boundaries' gradients torch's, and on Flex the bits
//! of Burn's own.

mod common;

use dash_mag::activation::{hard_sigmoid, hard_swish, relu};
use dash_mag::{DType, Tensor, vjp};

/// A rounding of f32 at `magnitude`.
fn rounding(magnitude: f64) -> f64 {
    magnitude * f64::from(f32::EPSILON) / 2.0
}

/// Every whole 1/16 from -8 to 8, the boundaries' neighbours, and values far out on both sides.
fn inputs() -> Vec<f32> {
    let mut x: Vec<f32> = (-128..=128).map(|i| i as f32 / 16.0).collect();
    for edge in [-3f32, 3.0] {
        x.push(f32::from_bits(edge.to_bits() - 1));
        x.push(f32::from_bits(edge.to_bits() + 1));
    }
    x.extend([
        -0.0,
        1e-30,
        -1e-30,
        1e4,
        -1e4,
        0.1,
        -0.1,
        2.9,
        -2.9,
        1.0 / 3.0,
    ]);
    x
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_f32().unwrap()
}

fn def_hard_sigmoid(x: f64) -> f64 {
    (x / 6.0 + 0.5).clamp(0.0, 1.0)
}

#[test]
fn values_are_their_definitions() {
    let x = inputs();
    let t = Tensor::from_f32(&x, &[x.len()]).unwrap();
    let (r, s, w) = (
        f32s(&relu(&t).unwrap()),
        f32s(&hard_sigmoid(&t).unwrap()),
        f32s(&hard_swish(&t).unwrap()),
    );
    let mut worst = (0f64, 0f64);
    for (i, &v) in x.iter().enumerate() {
        let v64 = f64::from(v);
        // relu is exact, and its zeros are +0.
        let want = if v > 0.0 { v } else { 0.0 };
        assert_eq!(r[i].to_bits(), want.to_bits(), "relu({v})");
        // hard_sigmoid: 1/6 rounded to f32, the product and the sum rounded: three roundings of
        // the ramp's magnitude.
        let magnitude = v64.abs() / 6.0 + 0.5;
        let err = (f64::from(s[i]) - def_hard_sigmoid(v64)).abs() / rounding(magnitude);
        assert!(
            err <= 3.0,
            "hard_sigmoid({v}) = {}: {err:.2} roundings",
            s[i]
        );
        worst.0 = worst.0.max(err);
        // hard_swish: those, carried through the product with x, and the product's own.
        let magnitude = v64.abs() * magnitude;
        let want = v64 * def_hard_sigmoid(v64);
        let err = if magnitude == 0.0 {
            f64::from(w[i]).abs()
        } else {
            (f64::from(w[i]) - want).abs() / rounding(magnitude)
        };
        assert!(err <= 4.0, "hard_swish({v}) = {}: {err:.2} roundings", w[i]);
        worst.1 = worst.1.max(err);
    }
    eprintln!(
        "largest error, in roundings: hard_sigmoid {:.2}, hard_swish {:.2}",
        worst.0, worst.1
    );
    // Outside the ramp, the pieces are exact.
    for (i, &v) in x.iter().enumerate() {
        if v <= -3.0 {
            assert_eq!(s[i], 0.0, "hard_sigmoid({v})");
            assert_eq!(w[i], 0.0, "hard_swish({v})");
        }
        if v >= 3.0 {
            assert_eq!(s[i], 1.0, "hard_sigmoid({v})");
            assert_eq!(w[i], v, "hard_swish({v})");
        }
    }
}

#[test]
fn a_nan_goes_through_as_a_nan() {
    let t = Tensor::from_f32(&[f32::NAN, 1.0], &[2]).unwrap();
    for f in [relu, hard_sigmoid, hard_swish] {
        let y = f32s(&f(&t).unwrap());
        assert!(y[0].is_nan(), "{y:?}");
        assert!(!y[1].is_nan(), "{y:?}");
    }
}

/// In bf16 and f16, the arithmetic is in f32 and the output is f32's rounded once.
#[test]
fn a_narrow_dtype_is_f32_rounded_once() {
    // Values each dtype holds exactly.
    let x: Vec<f32> = (-48..=48).map(|i| i as f32 / 8.0).collect();
    let f32_in = Tensor::from_f32(&x, &[x.len()]).unwrap();
    for dtype in [DType::BF16, DType::F16] {
        let narrow = f32_in.as_dtype(dtype).unwrap();
        for f in [relu, hard_sigmoid, hard_swish] {
            let got = f(&narrow).unwrap();
            assert_eq!(got.dtype(), dtype);
            let want = f(&f32_in).unwrap().as_dtype(dtype).unwrap();
            assert_eq!(common::bits(&got), common::bits(&want), "{dtype:?}");
        }
    }
}

#[test]
fn an_integer_tensor_is_refused() {
    let t = Tensor::from_i32(&[1, -1], &[2]).unwrap();
    assert!(relu(&t).is_err());
    assert!(hard_sigmoid(&t).is_err());
    assert!(hard_swish(&t).is_err());
}

/// The gradient of `sum(f(x) * c)` for each, against the derivative of the piece each `x` is on,
/// and on the boundaries the gradients torch's `relu` and `hardsigmoid` give, 0, and for
/// `hard_swish` those of the constant pieces. Which piece is the rounded ramp's: one f32 below 3
/// is past its top (`hard_sigmoid` there is 1), where torch, comparing `x` with 3, is not.
#[test]
fn gradients_are_their_derivatives() {
    let x = inputs();
    let n = x.len();
    let c: Vec<f32> = common::values(7, n).iter().map(|v| v + 1.5).collect();
    let xt = Tensor::from_f32(&x, &[n]).unwrap();
    let ct = Tensor::from_f32(&c, &[n]).unwrap();
    let grad = |f: fn(&Tensor) -> dash_mag::Result<Tensor>| {
        let (_, g) = vjp(
            |p| Ok(vec![f(&p[0])?]),
            std::slice::from_ref(&xt),
            &[Some(ct.clone())],
        )
        .unwrap();
        f32s(&g[0])
    };
    let (gr, gs, gw) = (grad(relu), grad(hard_sigmoid), grad(hard_swish));
    let s = f32s(&hard_sigmoid(&xt).unwrap());
    let mut worst = (0f64, 0f64);
    for i in 0..n {
        let (v, ci) = (f64::from(x[i]), f64::from(c[i]));
        // On the ramp where its value, as rounded, is: the f32 just below 3 rounds to 1 there,
        // and takes the upper piece's derivative.
        let on_ramp = s[i] > 0.0 && s[i] < 1.0;
        // relu: 1 above 0, else 0, exactly.
        let want = if v > 0.0 { ci } else { 0.0 };
        assert_eq!(f64::from(gr[i]), want, "relu'({v})");
        // hard_sigmoid: 1/6 on the ramp, else 0; c times 1/6 rounded to f32, rounded.
        let want = if on_ramp { ci / 6.0 } else { 0.0 };
        let err = (f64::from(gs[i]) - want).abs() / rounding(ci / 6.0);
        assert!(err <= 2.0, "hard_sigmoid'({v}) = {}: {want}", gs[i]);
        worst.0 = worst.0.max(err);
        // hard_swish: x/3 + 1/2 on the ramp, 0 below it and 1 above it; summed from the two
        // terms of the product's derivative, each a few roundings of its own magnitude.
        let (want, magnitude) = if on_ramp {
            (ci * (v / 3.0 + 0.5), ci * (v.abs() / 3.0 + 0.5))
        } else if v < 0.0 {
            (0.0, 0.0)
        } else {
            (ci, ci)
        };
        let err = if magnitude == 0.0 {
            f64::from(gw[i]).abs()
        } else {
            (f64::from(gw[i]) - want).abs() / rounding(magnitude)
        };
        assert!(err <= 6.0, "hard_swish'({v}) = {}: {want}", gw[i]);
        worst.1 = worst.1.max(err);
    }
    eprintln!(
        "largest gradient error, in roundings: hard_sigmoid {:.2}, hard_swish {:.2}",
        worst.0, worst.1
    );
    // The boundaries, exactly.
    let at = |v: f32| {
        x.iter()
            .position(|&y| y == v && y.is_sign_positive() == v.is_sign_positive())
    };
    let (zero, low, high) = (at(0.0).unwrap(), at(-3.0).unwrap(), at(3.0).unwrap());
    assert_eq!(gr[zero], 0.0, "relu'(0) is torch's");
    assert_eq!(gs[low], 0.0, "hard_sigmoid'(-3) is torch's");
    assert_eq!(gs[high], 0.0, "hard_sigmoid'(3) is torch's");
    assert_eq!(gw[low], 0.0, "hard_swish'(-3), the lower piece's");
    assert_eq!(gw[high], c[high], "hard_swish'(3), the upper piece's");
}

/// On Flex, the outputs are the bits of Burn's own `relu`, `hard_sigmoid(x, 1/6, 1/2)` and
/// `hard_swish`, which the Burn module runs.
#[cfg(all(not(target_os = "macos"), not(any(feature = "cuda", feature = "rocm"))))]
#[test]
fn on_flex_the_bits_of_burns_own() {
    use burn::tensor::activation as burn_act;
    use burn::tensor::{Device, Tensor as Burn, TensorData};

    let mut x = inputs();
    x.extend(common::values(3, 4096).iter().map(|v| v * 9.0));
    let n = x.len();
    let t = Tensor::from_f32(&x, &[n]).unwrap();
    let burn = || Burn::<1>::from_data(TensorData::new(x.clone(), [n]), &Device::flex());
    let bits = |b: Burn<1>| -> Vec<u32> {
        let v = b.into_data().try_to_vec::<f32>().unwrap();
        v.iter().map(|v| v.to_bits()).collect()
    };
    assert_eq!(
        common::bits(&relu(&t).unwrap()),
        bits(burn_act::relu(burn()))
    );
    assert_eq!(
        common::bits(&hard_sigmoid(&t).unwrap()),
        bits(burn_act::hard_sigmoid(burn(), 1.0 / 6.0, 0.5))
    );
    assert_eq!(
        common::bits(&hard_swish(&t).unwrap()),
        bits(burn_act::hard_swish(burn()))
    );
}
