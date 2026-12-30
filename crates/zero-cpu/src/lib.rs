//! CPU kernels for 0z (reference fp32 implementations; NEON/AVX2 comes in P5).
//!
//! Matrix layout convention used throughout: activations are row vectors and
//! weight matrices are row-major `[in_dim, out_dim]`, so `y = x @ W`.

/// `y[o] = sum_k x[k] * w[k * out_dim + o]`.
pub fn matmul(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), out_dim);
    y.fill(0.0);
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
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// `dst[i] += scale * src[i]`.
pub fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    for i in 0..dst.len() {
        dst[i] += scale * src[i];
    }
}

/// SiLU activation `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// Softmax in place (numerically stable).
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// RMSNorm: `out[i] = x[i] / rms(x) * weight[i]`, `rms = sqrt(mean(x^2) + eps)`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Apply rotary position embeddings in place (LLaMA rotate-half convention).
///
/// `x` is `n_heads * head_dim`, laid out head by head.
pub fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    debug_assert_eq!(x.len(), n_heads * head_dim);
    debug_assert!(head_dim % 2 == 0);
    let half = head_dim / 2;
    for h in 0..n_heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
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
}

/// Causal single-query attention over cached keys/values.
///
/// - `q`: `[n_q_heads * head_dim]`
/// - `k_cache`, `v_cache`: `[(pos + 1) * kv_dim]`, laid out `[t * kv_dim + kv_head * head_dim + d]`
/// - writes `[n_q_heads * head_dim]` into `out`.
#[allow(clippy::too_many_arguments)]
pub fn attention_last(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    out: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_q_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..n_q_heads {
        let kv_h = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for t in 0..seq_len {
            let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            scores[t] = dot(qh, kh) * scale;
        }
        softmax(&mut scores);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in 0..seq_len {
            let p = scores[t];
            let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            for d in 0..head_dim {
                oh[d] += p * vh[d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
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
}
