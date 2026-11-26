//! The seeded generator and dropout: a seed is the same values on every side, recorded here from an
//! implementation of xoshiro256++ and SplitMix64 written apart from this one (in Python, integer
//! arithmetic and IEEE f64), and dropout is the mask times `1 / (1 - p)` with that mask's gradient.

use dash_mag::dropout::dropout;
use dash_mag::random::Rng;
use dash_mag::{DType, Tensor, vjp};

/// SplitMix64's first output from 0, the published value, is the first word of the state.
#[test]
fn the_state_is_splitmix64s() {
    // xoshiro256++'s first output is rotl(s0 + s3, 23) + s0; with the four words from SplitMix64
    // these are the recorded outputs, which need the state to be SplitMix64's first four.
    let mut r = Rng::new(7);
    let got: Vec<u64> = (0..4).map(|_| r.next_u64()).collect();
    assert_eq!(
        got,
        [
            0x0e2c_1a00_2aae_913d,
            0x2c0f_c8dd_fa4e_9e14,
            0xb7b3_11b3_b0d4_5872,
            0x6d5d_9f6a_6318_013c
        ]
    );
}

/// A uniform draw keeps all 53 bits, and a shuffle is Fisher and Yates' from the end, as recorded.
#[test]
fn uniform_draws_and_a_shuffle_are_the_recorded_ones() {
    let mut r = Rng::new(9);
    let got: Vec<u64> = (0..3).map(|_| r.uniform().to_bits()).collect();
    assert_eq!(
        got,
        [
            0x3fe3_2b44_7be4_1585,
            0x3fdb_80cd_1b3a_eab0,
            0x3fc9_6d5b_8088_d994
        ]
    );
    let mut order: Vec<usize> = (0..8).collect();
    Rng::new(9).shuffle(&mut order);
    assert_eq!(order, [5, 2, 6, 0, 7, 1, 3, 4]);
}

/// The values a tensor is made of are drawn and rounded on the host, so they are these bits on
/// every side.
#[test]
fn a_seed_gives_the_same_bits_on_every_side() {
    let t = Rng::new(7).uniform_tensor(&[2, 3], -0.5, 0.25).unwrap();
    assert_eq!(t.dtype(), DType::F32);
    assert_eq!(t.shape(), [2, 3]);
    let bits: Vec<u32> = t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        bits,
        [
            0xbeea_bdd9,
            0xbebd_e853,
            0x3d1c_64d4,
            0xbe37_e722,
            0x3e64_172c,
            0xbe1a_56ee
        ]
    );
    let keep = Rng::new(11).bernoulli_keep(&[16], 0.2).unwrap();
    assert_eq!(
        keep.to_f32().unwrap(),
        [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0
        ]
    );
}

#[test]
fn draws_stay_in_their_ranges_and_a_shuffle_is_a_permutation() {
    let mut r = Rng::new(3);
    assert!((0..1000).all(|_| r.below(3) < 3 && (0.0..1.0).contains(&r.uniform())));
    let v = r
        .uniform_tensor(&[1000], -0.125, 0.5)
        .unwrap()
        .to_f32()
        .unwrap();
    assert!(v.iter().all(|x| (-0.125..0.5).contains(x)));
    let mut order: Vec<usize> = (0..100).collect();
    r.shuffle(&mut order);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..100).collect::<Vec<_>>());
    assert_ne!(order, sorted);
    let (mut a, mut b) = (Rng::new(5), Rng::new(5));
    let mut forked = a.fork();
    assert_eq!(a.next_u64(), {
        b.next_u64();
        b.next_u64()
    });
    assert_ne!(forked.next_u64(), Rng::new(5).next_u64());
}

/// Each element is dropped with probability `p`: over 65536 draws the share dropped is within 5
/// standard deviations of `p` (0.2 ± 0.0078).
#[test]
fn a_mask_drops_a_share_p() {
    let keep = Rng::new(1)
        .bernoulli_keep(&[64, 1024], 0.2)
        .unwrap()
        .to_f32()
        .unwrap();
    assert!(keep.iter().all(|&k| k == 0.0 || k == 1.0));
    let dropped = keep.iter().filter(|&&k| k == 0.0).count() as f64 / keep.len() as f64;
    let sd = (0.2f64 * 0.8 / keep.len() as f64).sqrt();
    assert!((dropped - 0.2).abs() < 5.0 * sd, "{dropped}");
    let none = Rng::new(1).bernoulli_keep(&[100], 0.0).unwrap();
    assert!(none.to_f32().unwrap().iter().all(|&k| k == 1.0));
    assert!(Rng::new(1).bernoulli_keep(&[1], 1.5).is_err());
}

/// The kept elements are `x · 1 · (1 / (1 - p))`, each product rounded to f32 as the host rounds
/// it, the dropped ones 0; the gradient is the mask times the scale.
#[test]
fn dropout_is_the_mask_times_the_scale_and_so_is_its_gradient() {
    let p = 0.3;
    let mut r = Rng::new(2);
    let x = r.uniform_tensor(&[4, 8], -2.0, 2.0).unwrap();
    let keep = r.bernoulli_keep(&[4, 8], p).unwrap();
    let scale = (1.0 / (1.0 - p)) as f32;
    let (xs, ks) = (x.to_f32().unwrap(), keep.to_f32().unwrap());
    let want: Vec<u32> = xs
        .iter()
        .zip(&ks)
        .map(|(x, k)| ((x * k) * scale).to_bits())
        .collect();
    let got = dropout(&x, &keep, p).unwrap().to_f32().unwrap();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
    assert!(ks.contains(&0.0) && ks.contains(&1.0));

    let ones = Tensor::ones(&[4, 8], DType::F32).unwrap();
    let (_, grads) = vjp(
        |p_| Ok(vec![dropout(&p_[0], &keep, p)?]),
        std::slice::from_ref(&x),
        &[Some(ones)],
    )
    .unwrap();
    let g = grads[0].to_f32().unwrap();
    let want: Vec<f32> = ks.iter().map(|k| k * scale).collect();
    assert_eq!(g, want);
}

#[test]
fn dropout_refuses_what_it_cannot_apply() {
    let x = Tensor::ones(&[2, 3], DType::F32).unwrap();
    let keep = Tensor::ones(&[3, 2], DType::F32).unwrap();
    assert!(dropout(&x, &keep, 0.2).is_err());
    let keep = Tensor::ones(&[2, 3], DType::F32).unwrap();
    assert!(dropout(&x, &keep, 1.0).is_err());
    assert!(dropout(&x, &keep, -0.1).is_err());
    let ints = Tensor::from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    assert!(dropout(&ints, &keep, 0.2).is_err());
    assert!(dropout(&x, &keep, 0.0).is_ok());
}
