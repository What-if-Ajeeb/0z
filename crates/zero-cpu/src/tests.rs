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

fn pseudo_random(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*seed >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
}

fn scalar_matmul_reference(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for k in 0..in_dim {
        let xk = x[k];
        if xk == 0.0 {
            continue;
        }
        let row = &w[k * out_dim..(k + 1) * out_dim];
        for o in 0..out_dim {
            y[o] += xk * row[o];
        }
    }
    y
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    let max_abs = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= tol,
        "max abs diff {max_abs} exceeds tolerance {tol}"
    );
}

#[test]
fn matmul_matches_scalar_reference_with_zero_and_tail_lanes() {
    let (in_dim, out_dim) = (17, 23);
    let mut seed = 0x1234_5678_9abc_def0;
    let mut x: Vec<f32> = (0..in_dim).map(|_| pseudo_random(&mut seed)).collect();
    x[3] = 0.0;
    x[11] = 0.0;
    let w: Vec<f32> = (0..in_dim * out_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let expected = scalar_matmul_reference(&x, &w, in_dim, out_dim);
    let mut y = vec![0.0f32; out_dim];
    matmul(&x, &w, in_dim, out_dim, &mut y);
    assert_close(&y, &expected, 1e-5);

    // Explicitly exercise the portable scalar kernel as well.
    let mut scalar = vec![0.0f32; out_dim];
    scalar_chunk(&x, &w, in_dim, out_dim, 0, &mut scalar);
    assert_eq!(scalar, expected);
}

#[test]
fn matmul_parallel_path_matches_scalar_reference_and_is_deterministic() {
    let (in_dim, out_dim) = (512, 4096);
    assert!(in_dim * out_dim >= PARALLEL_MIN_WORK);
    let mut seed = 0x0f0f_0f0f_dead_beef;
    let x: Vec<f32> = (0..in_dim).map(|_| pseudo_random(&mut seed)).collect();
    let w: Vec<f32> = (0..in_dim * out_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let expected = scalar_matmul_reference(&x, &w, in_dim, out_dim);
    let mut first = vec![0.0f32; out_dim];
    let mut second = vec![0.0f32; out_dim];
    matmul(&x, &w, in_dim, out_dim, &mut first);
    matmul(&x, &w, in_dim, out_dim, &mut second);
    assert_close(&first, &expected, 1e-3);
    assert_eq!(first, second);
}

#[test]
fn matmul_handles_zero_dimensions() {
    let mut y = [1.0f32, 2.0, 3.0];
    matmul(&[], &[], 0, 3, &mut y);
    assert_eq!(y, [0.0, 0.0, 0.0]);
}

#[test]
fn matmul_selects_supported_runtime_kernel() {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        assert_eq!(select_kernel(), Kernel::Neon);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert_eq!(select_kernel(), Kernel::Avx2);
    }
}

#[test]
fn neon_fast_paths_match_scalar_reference_exactly() {
    let mut seed = 0x0bad_f00d_cafe_babeu64;
    let len = 37;

    // add_scaled (exercises NEON unrolled + scalar tail)
    let mut dst: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let src: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let mut expected_dst = dst.clone();
    let scale = -0.375f32;
    for i in 0..len {
        expected_dst[i] += scale * src[i];
    }
    add_scaled(&mut dst, &src, scale);
    assert_eq!(dst, expected_dst);

    // rmsnorm (scalar mean, vectorized apply)
    let x: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let weight: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let eps = 1e-5f32;
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / len as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    let expected_rms: Vec<f32> = (0..len).map(|i| x[i] * inv * weight[i]).collect();
    let mut rms = vec![0.0f32; len];
    rmsnorm(&x, &weight, eps, &mut rms);
    assert_eq!(rms, expected_rms);

    // softmax normalization scaling
    let mut sm: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let mut expected_sm = sm.clone();
    softmax(&mut sm);
    let max = expected_sm
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    let mut sum = 0.0f32;
    for v in expected_sm.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in expected_sm.iter_mut() {
        *v *= inv_sum;
    }
    assert_eq!(sm, expected_sm);

    // rope hoisted angles across multiple heads
    let mut rope_fast: Vec<f32> = (0..5 * 6).map(|_| pseudo_random(&mut seed)).collect();
    let mut rope_ref = rope_fast.clone();
    let (n_heads, head_dim, pos, theta) = (5usize, 6usize, 13usize, 10000.0f32);
    let half = head_dim / 2;
    for h in 0..n_heads {
        let head = &mut rope_ref[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
    rope(&mut rope_fast, n_heads, head_dim, pos, theta);
    assert_eq!(rope_fast, rope_ref);
}

#[test]
fn dot4_matches_individual_dot_products_exactly() {
    let mut seed = 0xfeed_face_1234_5678;
    let len = 37;
    let a: Vec<f32> = (0..len).map(|_| pseudo_random(&mut seed)).collect();
    let rows: Vec<Vec<f32>> = (0..4)
        .map(|_| (0..len).map(|_| pseudo_random(&mut seed)).collect())
        .collect();
    let got = dot4(&a, &rows[0], &rows[1], &rows[2], &rows[3]);
    for i in 0..4 {
        assert_eq!(got[i], dot(&a, &rows[i]));
    }
}
