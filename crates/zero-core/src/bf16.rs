//! Brain floating-point (bfloat16) scalar and slice conversion.
//!
//! bfloat16 keeps the top 16 bits of an IEEE-754 f32 (1 sign, 8 exponent,
//! 7 mantissa bits). Conversion uses round-to-nearest-even, matching CUDA's
//! `__float2bfloat16_rn` / PyTorch's bf16 cast.

/// A scalar bfloat16 value stored as its raw 16 bits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    pub const ZERO: Bf16 = Bf16(0x0000);
    pub const ONE: Bf16 = Bf16(0x3f80);

    /// Convert f32 to bf16 with round-to-nearest-even.
    #[inline]
    pub fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        // Canonicalise NaN to a quiet NaN (preserve sign) instead of letting
        // the rounding bias overflow the exponent into infinity.
        if x.is_nan() {
            return Bf16(((bits >> 16) | 0x0040) as u16);
        }
        let lsb = (bits >> 16) & 1;
        let rounding_bias = 0x7fff + lsb;
        Bf16((bits.wrapping_add(rounding_bias) >> 16) as u16)
    }

    /// Convert bf16 back to f32 (exact widening).
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }

    #[inline]
    pub fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub fn from_bits(bits: u16) -> Self {
        Bf16(bits)
    }
}

impl From<f32> for Bf16 {
    fn from(x: f32) -> Self {
        Bf16::from_f32(x)
    }
}

impl From<Bf16> for f32 {
    fn from(x: Bf16) -> Self {
        x.to_f32()
    }
}

/// Convert a slice of f32 into bf16.
pub fn f32_to_bf16_slice(src: &[f32]) -> Vec<Bf16> {
    src.iter().map(|&x| Bf16::from_f32(x)).collect()
}

/// Convert a slice of bf16 into f32.
pub fn bf16_to_f32_slice(src: &[Bf16]) -> Vec<f32> {
    src.iter().map(|x| x.to_f32()).collect()
}

#[cfg(test)]
#[path = "bf16_tests.rs"]
mod tests;
