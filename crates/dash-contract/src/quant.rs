//! A linear layer over weights quantized to 4 bits by group, as GPTQ stores them: `y = x W (+
//! bias)` with `W` dequantized from its packed form, for inference. The weights stay packed in
//! memory; only the activations are a float dtype.
//!
//! ```text
//! g(i)    = i / group                                   the group of input row i
//! q[i, o] = (qweight[i / 8, o] >> 4 (i % 8)) & 15       nibble i % 8 of a word, low bits first
//! W[i, o] = (q[i, o] - zero) · scales[g(i), o]          exact in f32
//! y[n, o] = sum_i x[n, i] W[i, o] (+ bias[o])           [N, out]
//! ```
//!
//! # Layout, as the checkpoint stores it
//!
//! For a projection of `in` inputs to `out` outputs (`in` a multiple of `group`, `out` of 8):
//!
//! - `qweight`: `[in / 8, out]`, `i32`, eight 4-bit values per word packed along `in`, value
//!   `i % 8` in bits `4 (i % 8)` to `4 (i % 8) + 3` of word `i / 8`.
//! - `scales`: `[in / group, out]`, f16, one per group of `group` input rows and output column.
//! - `qzeros`: `[in / group, out / 8]`, `i32`, the groups' zero points packed along `out` the
//!   same way.
//! - `g_idx`: `[in]`, `i32`, each input row's group. Only `g_idx[i] = i / group` is taken (GPTQ's
//!   `desc_act: false`); a reordered one is refused.
//!
//! # Zero points
//!
//! Symmetric quantization (`sym: true`) fixes the zero at `2^(bits - 1)`, 8 for 4 bits, and every
//! [`QuantFormat`] here takes it so. What a file stores for it comes in two conventions, which its
//! tensors' names and shapes do not tell apart:
//!
//! - the zero itself, every word of `qzeros` `0x88888888` ([`QuantFormat::Symmetric`]);
//! - GPTQ v1's `zero - 1`, every word `0x77777777` ([`QuantFormat::SymmetricV1`]), which
//!   GPTQModel, AutoGPTQ and AutoRound write by default and their readers add 1 back to.
//!
//! The caller names the one a file is in, and `qzeros` is checked against it rather than read
//! ([`QuantFormat::check_zeros`]): every stored zero must be that convention's, and a file in the
//! other is refused with an error that says which it holds. Read one scale step off, every weight
//! would be wrong by its group's scale.
//! Asymmetric zeros are not taken yet.
//!
//! # Dtypes and rounding
//!
//! - `x`: `[.., in]`, bf16, f16 or f32, its leading dimensions any flattening of `N` rows.
//! - `bias`: `[out]`, any float dtype, or none.
//! - The output: `[.., out]` in `x`'s dtype.
//!
//! The definition is the product in f32: `q - zero` is a small integer and `scales` an f16 value,
//! so each `W[i, o]` is exact in f32, and `y` is that product with `x` read exactly into f32,
//! accumulated in f32, the bias added in f32 and rounded once to `x`'s dtype. An implementation
//! may round `W` to `x`'s dtype before its products (as the tensor cores need), and the product to
//! `x`'s dtype before the bias is added; it may also round the scales to `x`'s dtype before `W` is
//! formed, which from bf16 makes each weight `(q - zero)` times the scale rounded to bf16, within
//! one bf16 unit of `W` rounded rather than `W` rounded (MLX's side does, so that its quantized
//! matmul runs in `x`'s dtype). It is held to the definition within the bounds its tests record.
//!
//! # Backward
//!
//! The weight is frozen: `qweight` and `scales` have no gradient. For `dy` `[N, out]`, the
//! gradient of `y`:
//!
//! ```text
//! dx[n, i] = sum_o dy[n, o] W[i, o]      [N, in]
//! dbias[o] = sum_n dy[n, o]              [out]
//! ```
//!
//! Each in f32, `dy` read exactly into it and `W` exact in it, rounded once: `dx` to `x`'s dtype,
//! `dbias` to the bias's. As in the forward, an implementation may round the scales and `W` to
//! `x`'s dtype before its products (as the tensor cores need), and may sum in any order; it may
//! not round a partial sum to `x`'s dtype. It is held to the definition within the bounds its
//! tests record. This is what LoRA trained over a quantized base needs: the adapters of a layer
//! below take their gradients through `x`.

/// How the packed weights encode their values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantFormat {
    /// GPTQ's symmetric 4-bit format: groups of [`QuantOptions::group`] input rows, the zero fixed
    /// at 8 and stored as 8, checked against `qzeros`.
    #[default]
    Symmetric,
    /// The same weights, the zero still 8, but stored as GPTQ v1 stores it, one less: every stored
    /// zero is 7, and checked to be.
    SymmetricV1,
}

impl QuantFormat {
    /// What this convention stores in `qzeros` for the zero 8.
    pub const fn stored_zero(self) -> u32 {
        match self {
            Self::Symmetric => QuantOptions::SYMMETRIC_ZERO,
            Self::SymmetricV1 => QuantOptions::SYMMETRIC_ZERO - 1,
        }
    }

    /// Checks the words of a `qzeros`, eight 4-bit zeros each, against this convention: every one
    /// is its stored zero, or the error says which convention the words are in instead, or that
    /// they are in neither.
    pub fn check_zeros(self, words: &[u32]) -> Result<(), String> {
        let of = |format: Self| format.stored_zero() * 0x1111_1111;
        let Some(i) = words.iter().position(|&w| w != of(self)) else {
            return Ok(());
        };
        let other = match self {
            Self::Symmetric => Self::SymmetricV1,
            Self::SymmetricV1 => Self::Symmetric,
        };
        let wanted = format!(
            "QuantFormat::{self:?} stores every zero as {}",
            self.stored_zero()
        );
        Err(if words.iter().all(|&w| w == of(other)) {
            format!(
                "{wanted}, but every stored zero here is {} ({:#010x}): this file is in \
                 QuantFormat::{other:?}'s convention",
                other.stored_zero(),
                of(other)
            )
        } else {
            format!(
                "{wanted}, but word {i} of qzeros is {:#010x}, and the words are not all \
                 QuantFormat::{other:?}'s {:#010x} either: not a symmetric 4-bit weight",
                words[i],
                of(other)
            )
        })
    }
}

/// The arguments of `quantized_linear` that have a usual default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantOptions {
    /// Input rows per group of scales (GPTQ's `group_size`). Default: 128.
    pub group: usize,
    /// The format. Default: [`QuantFormat::Symmetric`].
    pub format: QuantFormat,
}

impl Default for QuantOptions {
    fn default() -> Self {
        Self {
            group: 128,
            format: QuantFormat::Symmetric,
        }
    }
}

impl QuantOptions {
    /// The options with groups of `group` input rows.
    pub fn with_group(self, group: usize) -> Self {
        Self { group, ..self }
    }

    /// The options in the convention `format`.
    pub fn with_format(self, format: QuantFormat) -> Self {
        Self { format, ..self }
    }

    /// The zero point of every [`QuantFormat`]: `2^(bits - 1)` for 4 bits, whatever is stored.
    pub const SYMMETRIC_ZERO: u32 = 8;
}

#[cfg(test)]
mod tests {
    use super::QuantFormat::{Symmetric, SymmetricV1};

    #[test]
    fn every_stored_zero_is_of_the_convention_named() {
        assert!(Symmetric.check_zeros(&[0x8888_8888; 5]).is_ok());
        assert!(SymmetricV1.check_zeros(&[0x7777_7777; 5]).is_ok());
        // The other convention throughout: the error names it.
        let why = Symmetric.check_zeros(&[0x7777_7777; 5]).unwrap_err();
        assert!(why.contains("in QuantFormat::SymmetricV1's"), "{why}");
        let why = SymmetricV1.check_zeros(&[0x8888_8888; 5]).unwrap_err();
        assert!(why.contains("in QuantFormat::Symmetric's"), "{why}");
        // One nibble of one word, in either: neither convention, and the word is named.
        for (format, word) in [(Symmetric, 0x8888_8878), (SymmetricV1, 0x7777_7787)] {
            let good = format.stored_zero() * 0x1111_1111;
            let why = format.check_zeros(&[good, good, word]).unwrap_err();
            assert!(why.contains("word 2"), "{why}");
            assert!(why.contains("not a symmetric"), "{why}");
        }
    }
}
