//! Sampling the next token on the device, for a decoder's step: from the logits `[B, V]` of one
//! position per sequence, one token id per row, with its log-probability under three
//! distributions: the model's, the model's at the temperature, and the one it was drawn from.
//! Temperature, top-k, top-p and masked ids as the options say; greedy decoding at temperature 0.
//!
//! # Definition
//!
//! For each row with logits `z` (bf16, f16 or f32, widened to f32 exactly) and `U` the vocabulary
//! less the masked ids, which as in [`crate::logprob`] take no part in anything, as if their
//! logits were `-inf`:
//!
//! ```text
//! m        = max_{i in U} z_i
//! lse      = m + ln sum_{i in U} exp(z_i - m)
//! logprob  = z_t - lse                                     for the token t drawn
//! ```
//!
//! `logprob` is the token's log-probability under the model's own distribution, the log-softmax of
//! the raw logits at temperature 1 over `U`: the number `chosen_logprob` ([`crate::logprob`])
//! gives for that token.
//!
//! **Greedy** ([`SampleOptions::temperature`] 0): `t` is the lowest id `i` in `U` with `z_i = m`,
//! which is Burn's `argmax` over the row with the masked logits at `-inf`; top-k and top-p change
//! nothing. The distribution drawn from is the point mass at `t`, so `sampling_logprob = 0`; the
//! model's distribution at temperature 0 is taken as the same point mass (the limit of the softmax
//! of `z / T` as `T` falls to 0 where the row's largest logit is not tied), so
//! `tempered_logprob = 0` too.
//!
//! **Sampling** (temperature `T > 0`), with `tau = 1 / T` rounded to f32 (at most `f32::MAX`:
//! [`SampleOptions::inverse_temperature`]), the options' `k` ([`SampleOptions::top_k`]) and `p`
//! ([`SampleOptions::top_p`]):
//!
//! ```text
//! s_i  = (z_i - m) * tau,      w_i = exp(s_i)        tempered logits (s_i <= 0) and weights
//! K    = U                                           if k = 0 or k >= |U|
//!      = { i in U : z_i >= z_(k) }                   else; z_(k) the k-th largest logit in U
//! P    = K                                           if p = 1
//!      = { i in K : z_i >= v }                       else; v the largest logit in K with
//!                                                      sum_{j in K, z_j >= v} w_j >= p W,
//!                                                      W = sum_{j in K} w_j
//! t    = argmax_{i in P} (s_i + g_i)                 ties to the lowest id
//! tempered_logprob = s_t - ln sum_{i in U} w_i
//! sampling_logprob = s_t - ln sum_{i in P} w_i
//! ```
//!
//! `g_i` is a standard Gumbel variate (below), so `t` is drawn from the softmax of the tempered
//! logits over `P` (the Gumbel-max trick: the largest of `s_i + g_i` falls on `i` with probability
//! `w_i / sum_P w`), and `sampling_logprob` is the token's log-probability under that
//! distribution; `tempered_logprob` is its log-probability under the softmax of the tempered
//! logits over all of `U`, nothing cut: the log-softmax of `z / T`, to the rounding of `tau`.
//! Top-k keeps every token tied with the `k`-th largest logit, so `|K| >= k`; top-p keeps the top
//! tokens of `K` until their tempered mass first reaches `p` of `K`'s, with every token tied with
//! the last one: top-k first, then top-p over what it keeps, both after the temperature, the order
//! of Hugging Face's samplers and vLLM's. `p = 0` keeps the largest logit and its ties; `p = 1`
//! keeps `K` whole. Both cuts compare logits, so the temperature does not move them (`s` is a
//! non-decreasing function of `z`); the masses that place `v` are the tempered ones, `w`, summed
//! in f32.
//!
//! The three side by side, at the token `t`, with what each is for:
//!
//! ```text
//! logprob           log softmax(z)      over U   the model's log-probability of the token
//! tempered_logprob  log softmax(z / T)  over U   RL's importance ratio at the rollout temperature
//! sampling_logprob  log softmax(z / T)  over P   the distribution the token was drawn from
//! ```
//!
//! RL trainers such as TRL's GRPO trainer and verl's actor divide the logits by the rollout
//! temperature before their log-softmax and cut nothing, so the ratio of their log-probability to
//! the rollout's wants `tempered_logprob`. The kernel and the reference return the same bits where
//! two of them are the same number, the one taken from the other rather than computed again:
//! `tempered_logprob` is `logprob` at temperature 1 (`tau = 1`), and `sampling_logprob` is
//! `tempered_logprob` where nothing is cut (`k = 0` or `k >= |U|`, and `p = 1`); so at temperature
//! 1 with nothing cut the three are one number.
//!
//! A row whose logits in `U` are all `-inf` has no distribution: its token is its lowest id in
//! `U`, and the three log-probabilities are NaN. Logits are otherwise finite, or `-inf` for a token
//! the model rules out (which is never drawn, and keeps its place in the cuts' counts); NaN and
//! `+inf` give unspecified results.
//!
//! # Random numbers
//!
//! `g_i` comes from the 32-bit word `x` that Philox4x32-10 (Salmon et al., "Parallel random
//! numbers: as easy as 1, 2, 3", 2011; cuRAND's and PyTorch's generator on the GPU) gives for the
//! key `(seed mod 2^32, seed / 2^32)` and the counter `(i / 4, row, offset mod 2^32, offset /
//! 2^32)`, word `i % 4`. `x` stands for the uniform `u = (x + 1/2) / 2^32` in `(0, 1)`, and
//! `g = -ln E` with `E = -ln u`, computed from `a = (2y + 1) / 2^33` (rounded to f32) as
//!
//! ```text
//! E = -ln a              y = x,       when x < 2^31  (u < 1/2, a = u)
//! E = -ln_1p(-a)         y = !x,      otherwise      (u > 1/2, a = 1 - u)
//! ```
//!
//! so that `E` keeps its precision where `u` nears 1. `g` lies within `[-3.13, 22.9]`: a token
//! whose tempered logit is more than 26.0 below the row's largest (a probability below `5.1e-12`
//! of the top token's) is never drawn.
//!
//! Two implementations draw the same tokens only if they agree on these words and on `a` to the
//! bit, so both are functions here, which every implementation calls on the host and holds its
//! device's own to: [`philox4x32_10`], [`key_and_offset`], [`row_words`] and [`gumbel_input`].
//!
//! The same seed, offset and logits give the same tokens and the same log-probabilities, bit for
//! bit, on every run on one device and build. A decoding loop keeps one seed and advances the
//! offset every step; the rows of one call draw independent numbers (the row is in the counter),
//! and so do calls with different offsets.
//!
//! # A row's own options
//!
//! `sample_each` takes one [`SampleOptions`] a row, for sequences that share a batch and nothing
//! else: row `b` is what `sample` gives for that row's logits alone, `[1, V]`, under its own
//! options, bit for bit on one device and build. The counter's row is then 0 in every row, so
//! that what a row draws depends on its own seed, offset and logits and on neither its place in
//! the batch nor its neighbours. With a seed of the sequence's own and the token's position in it
//! for the offset, a sequence draws the same numbers wherever it runs, and one that broke off goes
//! on with those it would have drawn. Rows that share a seed and an offset draw the same numbers.
//!
//! The sample is not differentiable.

/// How `sample` draws. The defaults draw from the model's distribution as it is: temperature
/// 1, no top-k, no top-p, no masked id, seed and offset 0.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleOptions {
    /// `T >= 0`, finite: the logits are divided by it before the softmax drawn from. 0 is greedy
    /// decoding (the argmax).
    pub temperature: f32,
    /// Keep the `top_k` largest logits (and every token tied with the last); 0 keeps all.
    pub top_k: usize,
    /// In `0..=1`: keep the top tokens until their tempered probability reaches `top_p` (and
    /// every token tied with the last); 1 keeps all.
    pub top_p: f32,
    /// The generator's key.
    pub seed: u64,
    /// The generator's counter: advance it every step, keeping the seed. The position of the token
    /// drawn, in a sequence that keeps a seed of its own.
    pub offset: u64,
    /// Token ids taken out of the distribution, in any order, each `< V`: never drawn, and in no
    /// sum or count (as [`crate::logprob`]'s).
    pub masked: Vec<u32>,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            offset: 0,
            masked: Vec::new(),
        }
    }
}

impl SampleOptions {
    /// Greedy decoding: the argmax of each row.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }

    /// Whether a row of `vocab` logits can be drawn from as these say; if not, why.
    pub fn check(&self, vocab: usize) -> Result<(), String> {
        if vocab == 0 {
            return Err("the vocabulary is empty".into());
        }
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!(
                "the temperature must be finite and >= 0, got {}",
                self.temperature
            ));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(format!("top_p must be within 0..=1, got {}", self.top_p));
        }
        let mut masked = self.masked.clone();
        masked.sort_unstable();
        masked.dedup();
        match masked.last() {
            Some(&last) if last as usize >= vocab => Err(format!(
                "masked token id {last} is outside the vocabulary of {vocab}"
            )),
            Some(_) if masked.len() >= vocab => {
                Err("every token of the vocabulary is masked".into())
            }
            _ => Ok(()),
        }
    }

    /// Whether these options decode greedily.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// `tau`, which the tempered logits are multiplied by: `1 / T` rounded to f32, and `f32::MAX`
    /// where that overflows (a `T` of `2^-128` or less). Greedy decoding uses none.
    pub fn inverse_temperature(&self) -> f32 {
        (1.0 / self.temperature).min(f32::MAX)
    }

    /// These options with [`masked`](Self::masked) in its normal form, the ids ascending and each
    /// once: what an implementation counts `U` from and looks an id up in. They mean the same.
    pub fn normalised(&self) -> Self {
        let mut options = self.clone();
        options.masked.sort_unstable();
        options.masked.dedup();
        options
    }
}

/// Philox4x32-10's round multipliers.
const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
/// The Weyl sequence that bumps its key between rounds.
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Philox4x32-10: the four words of `counter` under `key`, ten rounds, the key bumped by the Weyl
/// sequence before each but the first. Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as
/// easy as 1, 2, 3" (SC 2011), and their Random123 library, whose known-answer vectors the tests
/// check.
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let mut c = counter;
    let mut k = key;
    for round in 0..10 {
        if round > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let p0 = u64::from(M0) * u64::from(c[0]);
        let p1 = u64::from(M1) * u64::from(c[2]);
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ k[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ k[1],
            p0 as u32,
        ];
    }
    c
}

/// The generator's key for `seed`, and the upper half of its counter for `offset`: the low word
/// of each, then the high.
pub fn key_and_offset(seed: u64, offset: u64) -> ([u32; 2], [u32; 2]) {
    (
        [seed as u32, (seed >> 32) as u32],
        [offset as u32, (offset >> 32) as u32],
    )
}

/// The words of row `row` of a `[B, V]` sample, one for each of its `v` tokens in order: token
/// `i`'s is word `i % 4` of the counter whose first word is `i / 4`.
pub fn row_words(seed: u64, offset: u64, row: u32, v: usize) -> impl Iterator<Item = u32> {
    let (key, [lo, hi]) = key_and_offset(seed, offset);
    (0..v.div_ceil(4))
        .flat_map(move |group| philox4x32_10([group as u32, row, lo, hi], key))
        .take(v)
}

/// What the Gumbel variate of the word `x` is computed from, signed by its branch: `a` where
/// `x < 2^31` (and `E = -ln a`), `-a` otherwise (and `E = -ln_1p(-a)`), with
/// `a = (2y + 1) / 2^33` rounded to f32 and `y` the word or its complement.
pub fn gumbel_input(x: u32) -> f32 {
    let upper = x >> 31 == 1;
    let y = if upper { !x } else { x };
    // (2y + 1) < 2^32 rounds to f32 to nearest, ties to even, as a device's conversion does; the
    // scaling by 2^-33 is exact.
    let a = ((y << 1) | 1) as f32 * f32::from_bits(0x2F00_0000);
    if upper { -a } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random123's known-answer vectors for Philox4x32-10 (`kat_vectors`).
    #[test]
    fn philox_gives_random123s_known_answers() {
        let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
            (
                [0; 4],
                [0; 2],
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
            ),
            (
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ),
        ];
        for (counter, key, want) in cases {
            assert_eq!(philox4x32_10(counter, key), want, "{counter:x?} {key:x?}");
        }
    }

    /// Token `i` of row `r` takes word `i % 4` of the counter `(i / 4, r, offset)` under the key
    /// `seed`, each 64-bit number its low word first; a row of any length, the last group partial.
    #[test]
    fn a_rows_words_are_the_counters_the_definition_names() {
        let (seed, offset) = ((7 << 32) | 5, (3 << 32) | 9);
        for v in [0, 1, 4, 11] {
            let words: Vec<u32> = row_words(seed, offset, 2, v).collect();
            let want: Vec<u32> = (0..v)
                .map(|i| philox4x32_10([i as u32 / 4, 2, 9, 3], [5, 7])[i % 4])
                .collect();
            assert_eq!(words, want, "a row of {v}");
        }
    }

    /// The scale is 2^-33, and the inputs stay within (0, 1/2] in magnitude at both ends.
    #[test]
    fn gumbel_inputs_stay_inside_the_open_interval() {
        assert_eq!(f32::from_bits(0x2F00_0000), 2f32.powi(-33));
        for x in [0, 1, (1 << 31) - 1, 1 << 31, u32::MAX - 1, u32::MAX] {
            let a = gumbel_input(x).abs();
            assert!(a > 0.0 && a <= 0.5, "{x:#x}: {a}");
        }
        assert_eq!(gumbel_input(0), 2f32.powi(-33));
        assert_eq!(gumbel_input(u32::MAX), -(2f32.powi(-33)));
    }

    /// `1 / T` to the nearest f32, finite whatever the temperature.
    #[test]
    fn the_inverse_temperature_is_finite() {
        let tau = |temperature: f32| {
            SampleOptions {
                temperature,
                ..SampleOptions::default()
            }
            .inverse_temperature()
        };
        assert_eq!(tau(1.0), 1.0);
        for t in [0.7f32, 0.8, 1.2, 3.0] {
            assert_eq!(tau(t), (1.0 / f64::from(t)) as f32, "T = {t}");
        }
        assert_eq!(tau(2f32.powi(-127)), 2f32.powi(127));
        assert_eq!(tau(2f32.powi(-128)), f32::MAX);
        assert_eq!(tau(f32::from_bits(1)), f32::MAX);
    }

    /// The masked ids ascending, each once, and nothing else changed.
    #[test]
    fn the_normal_form_changes_the_masked_ids_alone() {
        let options = SampleOptions {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            seed: 6,
            offset: 1 << 40,
            masked: vec![9, 2, 9, 0, 2],
        };
        let want = SampleOptions {
            masked: vec![0, 2, 9],
            ..options.clone()
        };
        assert_eq!(options.normalised(), want);
        assert_eq!(want.normalised(), want);
    }
}
