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
mod tests {
    use super::*;

    #[test]
    fn known_values_roundtrip() {
        for &(f, bits) in &[
            (0.0f32, 0x0000u16),
            (-0.0f32, 0x8000),
            (1.0, 0x3f80),
            (1.5, 0x3fc0),
            (-2.0, 0xc000),
            (0.5, 0x3f00),
        ] {
            let b = Bf16::from_f32(f);
            assert_eq!(b.bits(), bits, "f={f}");
            assert_eq!(b.to_f32().to_bits(), f.to_bits(), "f={f}");
        }
        // Widening bf16 0x3f81 gives the f32 with the low 16 bits zeroed.
        assert_eq!(Bf16(0x3f81).to_f32().to_bits(), 0x3f81_0000);
    }

    #[test]
    fn round_to_nearest_even() {
        // Exactly halfway between 0x3f80 and 0x3f81 -> even 0x3f80.
        assert_eq!(Bf16::from_f32(f32::from_bits(0x3f80_8000)).bits(), 0x3f80);
        // Exactly halfway between 0x3f81 and 0x3f82 -> even 0x3f82.
        assert_eq!(Bf16::from_f32(f32::from_bits(0x3f81_8000)).bits(), 0x3f82);
        // Just above halfway rounds up.
        assert_eq!(Bf16::from_f32(f32::from_bits(0x3f80_8001)).bits(), 0x3f81);
        // Just below halfway rounds down.
        assert_eq!(Bf16::from_f32(f32::from_bits(0x3f80_7fff)).bits(), 0x3f80);
    }

    #[test]
    fn specials() {
        assert_eq!(Bf16::from_f32(f32::INFINITY).bits(), 0x7f80);
        assert_eq!(Bf16::from_f32(f32::NEG_INFINITY).bits(), 0xff80);
        assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
        // Largest finite bf16 stays finite.
        let max = Bf16::from_f32(f32::from_bits(0x7f7f_0000));
        assert_eq!(max.bits(), 0x7f7f);
        assert!(max.to_f32().is_finite());
        // f32::MAX is above the bf16 overflow midpoint, so RNE gives +inf
        // (same behaviour as CUDA `__float2bfloat16_rn` / PyTorch).
        assert_eq!(Bf16::from_f32(f32::MAX).bits(), 0x7f80);
    }

    #[test]
    fn slice_conversions() {
        let xs = [0.0f32, 1.0, -1.25, 3.5];
        let bs = f32_to_bf16_slice(&xs);
        assert_eq!(bs.len(), xs.len());
        let back = bf16_to_f32_slice(&bs);
        for (a, b) in xs.iter().zip(&back) {
            assert!((a - b).abs() <= a.abs() * 0.008);
        }
    }
}
