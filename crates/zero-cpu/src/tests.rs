use super::*;

#[test]
fn matmul_identity() {
    let x = [1.0, 2.0, 3.0];
    let mut w = [0.0f32; 9];
    for i in 0..3 {
        w[i * 3 + i] = 1.0;
    }
    let mut y = [0.0; 3];
    matmul(&x, &w, 3, 3, &mut y);
    assert_eq!(y, x);
}

#[test]
fn rmsnorm_unit_weight() {
    let x = [3.0, 4.0];
    let w = [1.0, 1.0];
    let mut out = [0.0; 2];
    // rms = sqrt((9+16)/2) = sqrt(12.5)
    rmsnorm(&x, &w, 0.0, &mut out);
    let r = 12.5f32.sqrt();
    assert!((out[0] - 3.0 / r).abs() < 1e-6);
    assert!((out[1] - 4.0 / r).abs() < 1e-6);
}

#[test]
fn softmax_sums_to_one() {
    let mut x = [1.0, 2.0, 3.0];
    softmax(&mut x);
    let s: f32 = x.iter().sum();
    assert!((s - 1.0).abs() < 1e-6);
    assert!(x[2] > x[1] && x[1] > x[0]);
}

#[test]
fn rope_preserves_norm() {
    let mut x = [0.3, -0.7, 1.1, 0.2];
    let before: f32 = x.iter().map(|v| v * v).sum();
    rope(&mut x, 1, 4, 7, 10000.0);
    let after: f32 = x.iter().map(|v| v * v).sum();
    assert!((before - after).abs() < 1e-4);
}

#[test]
fn rope_position_zero_is_identity() {
    let orig = [0.3, -0.7, 1.1, 0.2];
    let mut x = orig;
    rope(&mut x, 1, 4, 0, 10000.0);
    for i in 0..4 {
        assert!((x[i] - orig[i]).abs() < 1e-6);
    }
}
