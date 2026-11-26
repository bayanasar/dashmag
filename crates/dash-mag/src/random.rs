//! A seeded generator on the host, for what a model draws: its initial weights and dropout's masks.
//!
//! The values are drawn and rounded here, on the host, in integer and IEEE f64 arithmetic alone,
//! and uploaded as tensors; no side draws its own. So a seed gives the same bits on every side and
//! machine, whatever the device, its thread count or its own generator, and a run that draws in
//! the same order draws the same values.
//!
//! The generator is xoshiro256++ (Blackman and Vigna), seeded through SplitMix64: small, fast and
//! the same on every platform. It is not cryptographic.

use crate::tensor::Tensor;
use crate::{Result, refuse};

/// xoshiro256++ from a seed: the same sequence on every platform.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// The generator whose state is the first four outputs of SplitMix64 from `seed`.
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in `[0, 1)`: the top 53 bits of one draw, times 2^-53.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in `[lo, hi)`, as `lo + (hi - lo) · u`.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }

    /// `v` in an order drawn uniformly (Fisher and Yates, from the end).
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }

    /// An independent generator, for a stream that must not depend on how much of this one
    /// another consumer has used.
    pub fn fork(&mut self) -> Rng {
        Rng::new(self.next_u64())
    }

    /// An f32 tensor of `shape`, each value drawn by [`Self::range`] in f64 and rounded once to
    /// f32, in row-major order.
    pub fn uniform_tensor(&mut self, shape: &[usize], lo: f64, hi: f64) -> Result<Tensor> {
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return refuse(format!("uniform_tensor: [{lo}, {hi}) is not a range"));
        }
        let n = shape.iter().product();
        let values: Vec<f32> = (0..n).map(|_| self.range(lo, hi) as f32).collect();
        Tensor::from_f32(&values, shape)
    }

    /// An f32 tensor of `shape` holding 1 where a draw [`Self::uniform`] is at least `p` and 0
    /// elsewhere, in row-major order: each value 0 with probability `p`, one draw each.
    pub fn bernoulli_keep(&mut self, shape: &[usize], p: f64) -> Result<Tensor> {
        if !(0.0..=1.0).contains(&p) {
            return refuse(format!("bernoulli_keep: p {p} is from 0 to 1"));
        }
        let n = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|_| if self.uniform() >= p { 1.0 } else { 0.0 })
            .collect();
        Tensor::from_f32(&values, shape)
    }
}
