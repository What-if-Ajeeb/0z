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
