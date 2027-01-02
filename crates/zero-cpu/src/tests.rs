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
fn rope_table_matches_rope_bitwise() {
    let n_heads = 3;
    let head_dim = 8;
    let mut seed = 0xfeed_beef_1234_5678u64;
    let base: Vec<f32> = (0..n_heads * head_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let table = RopeTable::new(head_dim, 32, 10_000.0);
    for pos in [0usize, 1, 7, 31] {
        let mut a = base.clone();
        let mut b = base.clone();
        rope(&mut a, n_heads, head_dim, pos, 10_000.0);
        table.apply(&mut b, n_heads, pos);
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "RoPE mismatch at pos {pos}"
        );
    }
}

#[test]
fn attention_last_into_matches_attention_last() {
    let (n_q, n_kv, head_dim, seq) = (4usize, 2usize, 8usize, 9usize);
    let kv_dim = n_kv * head_dim;
    let mut seed = 0x1122_3344_5566_7788u64;
    let q: Vec<f32> = (0..n_q * head_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let k: Vec<f32> = (0..seq * kv_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let v: Vec<f32> = (0..seq * kv_dim)
        .map(|_| pseudo_random(&mut seed))
        .collect();
    let mut a = vec![0.0f32; n_q * head_dim];
    let mut b = vec![0.0f32; n_q * head_dim];
    attention_last(&q, &k, &v, n_q, n_kv, head_dim, seq, &mut a);
    let mut scores = vec![0.0f32; seq];
    attention_last_into(&q, &k, &v, n_q, n_kv, head_dim, seq, &mut b, &mut scores);
    assert_eq!(a, b);
}

#[test]
fn matmul_batch_matches_sequential_rows_with_zeros_and_tails() {
    for &(rows, in_dim, out_dim) in &[(3usize, 17usize, 23usize), (5, 33, 47), (4, 64, 128)] {
        let mut seed = 0xabcd_ef01_2345_6789u64 ^ ((rows * 31 + out_dim) as u64);
        let mut x: Vec<f32> = (0..rows * in_dim)
            .map(|_| pseudo_random(&mut seed))
            .collect();
        x[2] = 0.0;
        x[in_dim + 1] = 0.0;
        let w: Vec<f32> = (0..in_dim * out_dim)
            .map(|_| pseudo_random(&mut seed))
            .collect();
        let mut batch = vec![0.0f32; rows * out_dim];
        matmul_batch(&x, rows, &w, in_dim, out_dim, &mut batch);
        let mut again = vec![0.0f32; rows * out_dim];
        matmul_batch(&x, rows, &w, in_dim, out_dim, &mut again);
        assert_eq!(batch, again, "batch matmul must be deterministic");
        for r in 0..rows {
            let mut expected = vec![0.0f32; out_dim];
            matmul(
                &x[r * in_dim..(r + 1) * in_dim],
                &w,
                in_dim,
                out_dim,
                &mut expected,
            );
            assert_eq!(
                &batch[r * out_dim..(r + 1) * out_dim],
                &expected[..],
                "row {r} mismatch for {rows}x{in_dim}x{out_dim}"
            );
            let scalar =
                scalar_matmul_reference(&x[r * in_dim..(r + 1) * in_dim], &w, in_dim, out_dim);
            assert_close(&batch[r * out_dim..(r + 1) * out_dim], &scalar, 1e-4);
        }
    }
}
