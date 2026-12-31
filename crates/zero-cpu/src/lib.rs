//! CPU kernels for 0z.
//!
//! Matrix layout convention used throughout: activations are row vectors and
//! weight matrices are row-major `[in_dim, out_dim]`, so `y = x @ W`.
//!
//! Large `matmul` calls are split across output columns (preserving the
//! per-output accumulation order) and use runtime-detected SIMD (AVX2 on
//! x86_64, NEON on aarch64) with a portable scalar fallback. Elementwise and
//! normalization kernels likewise have runtime-detected NEON fast paths that
//! preserve the scalar operation order bit-for-bit.

/// Minimum multiply-add count before `matmul` spins up worker threads.
///
/// Keep this well above the tiny-model matmul sizes so thread startup does not
/// dominate inference of the default demo/chat models.
const PARALLEL_MIN_WORK: usize = 1 << 21;
/// Minimum multiply-adds each worker should receive.
const PARALLEL_MIN_WORK_PER_THREAD: usize = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

fn select_kernel() -> Kernel {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Kernel::Neon;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}

fn worker_count(work: usize, out_dim: usize) -> usize {
    if work < PARALLEL_MIN_WORK {
        return 1;
    }
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let by_work = (work / PARALLEL_MIN_WORK_PER_THREAD).max(1);
    let by_out = (out_dim / 8).max(1);
    available.min(by_work).min(by_out).max(1)
}

/// Scalar kernel over a contiguous output-column slice `y` starting at
/// `out_start`. Accumulates `k` in ascending order, with the same per-output
/// operation order as the original single-threaded reference.
fn scalar_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    let len = y.len();
    for (k, &xk) in x.iter().enumerate().take(in_dim) {
        if xk == 0.0 {
            continue;
        }
        let row = &w[k * out_dim + out_start..k * out_dim + out_start + len];
        for o in 0..len {
            y[o] += xk * row[o];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    use std::arch::aarch64::*;

    let len = y.len();
    let y_ptr = y.as_mut_ptr();
    let w_ptr = w.as_ptr();
    unsafe {
        for (k, &xk) in x.iter().enumerate().take(in_dim) {
            if xk == 0.0 {
                continue;
            }
            let row = w_ptr.add(k * out_dim + out_start);
            let xv = vdupq_n_f32(xk);
            let mut o = 0;
            while o + 16 <= len {
                let y0 = vld1q_f32(y_ptr.add(o));
                let y1 = vld1q_f32(y_ptr.add(o + 4));
                let y2 = vld1q_f32(y_ptr.add(o + 8));
                let y3 = vld1q_f32(y_ptr.add(o + 12));
                let y0 = vaddq_f32(y0, vmulq_f32(xv, vld1q_f32(row.add(o))));
                let y1 = vaddq_f32(y1, vmulq_f32(xv, vld1q_f32(row.add(o + 4))));
                let y2 = vaddq_f32(y2, vmulq_f32(xv, vld1q_f32(row.add(o + 8))));
                let y3 = vaddq_f32(y3, vmulq_f32(xv, vld1q_f32(row.add(o + 12))));
                vst1q_f32(y_ptr.add(o), y0);
                vst1q_f32(y_ptr.add(o + 4), y1);
                vst1q_f32(y_ptr.add(o + 8), y2);
                vst1q_f32(y_ptr.add(o + 12), y3);
                o += 16;
            }
            while o + 4 <= len {
                let y0 = vld1q_f32(y_ptr.add(o));
                let y0 = vaddq_f32(y0, vmulq_f32(xv, vld1q_f32(row.add(o))));
                vst1q_f32(y_ptr.add(o), y0);
                o += 4;
            }
            while o < len {
                *y_ptr.add(o) += xk * *row.add(o);
                o += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    use std::arch::x86_64::*;

    let len = y.len();
    let y_ptr = y.as_mut_ptr();
    let w_ptr = w.as_ptr();
    unsafe {
        for (k, &xk) in x.iter().enumerate().take(in_dim) {
            if xk == 0.0 {
                continue;
            }
            let row = w_ptr.add(k * out_dim + out_start);
            let xv = _mm256_set1_ps(xk);
            let mut o = 0;
            while o + 32 <= len {
                let y0 = _mm256_loadu_ps(y_ptr.add(o));
                let y1 = _mm256_loadu_ps(y_ptr.add(o + 8));
                let y2 = _mm256_loadu_ps(y_ptr.add(o + 16));
                let y3 = _mm256_loadu_ps(y_ptr.add(o + 24));
                let y0 = _mm256_add_ps(y0, _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o))));
                let y1 = _mm256_add_ps(y1, _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 8))));
                let y2 = _mm256_add_ps(y2, _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 16))));
                let y3 = _mm256_add_ps(y3, _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 24))));
                _mm256_storeu_ps(y_ptr.add(o), y0);
                _mm256_storeu_ps(y_ptr.add(o + 8), y1);
                _mm256_storeu_ps(y_ptr.add(o + 16), y2);
                _mm256_storeu_ps(y_ptr.add(o + 24), y3);
                o += 32;
            }
            while o + 8 <= len {
                let y0 = _mm256_loadu_ps(y_ptr.add(o));
                let y0 = _mm256_add_ps(y0, _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o))));
                _mm256_storeu_ps(y_ptr.add(o), y0);
                o += 8;
            }
            while o < len {
                *y_ptr.add(o) += xk * *row.add(o);
                o += 1;
            }
        }
    }
}

#[inline]
unsafe fn run_chunk(
    kernel: Kernel,
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    match kernel {
        Kernel::Scalar => scalar_chunk(x, w, in_dim, out_dim, out_start, y),
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon_chunk(x, w, in_dim, out_dim, out_start, y) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2_chunk(x, w, in_dim, out_dim, out_start, y) },
    }
}

/// `y[o] = sum_k x[k] * w[k * out_dim + o]`.
pub fn matmul(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), out_dim);
    y.fill(0.0);
    if in_dim == 0 || out_dim == 0 {
        return;
    }

    let kernel = select_kernel();
    let work = in_dim.saturating_mul(out_dim);
    let threads = worker_count(work, out_dim);
    if threads <= 1 {
        unsafe {
            run_chunk(kernel, x, w, in_dim, out_dim, 0, y);
        }
        return;
    }

    let mut chunk = out_dim.div_ceil(threads);
    // Align chunks to the 8-lane SIMD width when possible.
    chunk = chunk.next_multiple_of(8);
    if chunk == 0 {
        chunk = out_dim;
    }

    std::thread::scope(|scope| {
        let mut parts = y.chunks_mut(chunk).enumerate();
        if let Some((index, first)) = parts.next() {
            for (i, part) in parts {
                let offset = i * chunk;
                scope.spawn(move || unsafe {
                    run_chunk(kernel, x, w, in_dim, out_dim, offset, part);
                });
            }
            unsafe {
                run_chunk(kernel, x, w, in_dim, out_dim, index * chunk, first);
            }
        }
    });
}

#[inline]
fn has_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;

    let len = dst.len();
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let scale_v = vdupq_n_f32(scale);
    let mut i = 0;
    unsafe {
        while i + 16 <= len {
            let d0 = vld1q_f32(dst_ptr.add(i));
            let d1 = vld1q_f32(dst_ptr.add(i + 4));
            let d2 = vld1q_f32(dst_ptr.add(i + 8));
            let d3 = vld1q_f32(dst_ptr.add(i + 12));
            let s0 = vld1q_f32(src_ptr.add(i));
            let s1 = vld1q_f32(src_ptr.add(i + 4));
            let s2 = vld1q_f32(src_ptr.add(i + 8));
            let s3 = vld1q_f32(src_ptr.add(i + 12));
            vst1q_f32(dst_ptr.add(i), vaddq_f32(d0, vmulq_f32(scale_v, s0)));
            vst1q_f32(dst_ptr.add(i + 4), vaddq_f32(d1, vmulq_f32(scale_v, s1)));
            vst1q_f32(dst_ptr.add(i + 8), vaddq_f32(d2, vmulq_f32(scale_v, s2)));
            vst1q_f32(dst_ptr.add(i + 12), vaddq_f32(d3, vmulq_f32(scale_v, s3)));
            i += 16;
        }
        while i + 4 <= len {
            let d0 = vld1q_f32(dst_ptr.add(i));
            let s0 = vld1q_f32(src_ptr.add(i));
            vst1q_f32(dst_ptr.add(i), vaddq_f32(d0, vmulq_f32(scale_v, s0)));
            i += 4;
        }
        while i < len {
            *dst_ptr.add(i) += scale * *src_ptr.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_rmsnorm_apply(x: &[f32], weight: &[f32], inv: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;

    let len = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = weight.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let inv_v = vdupq_n_f32(inv);
    let mut i = 0;
    unsafe {
        while i + 16 <= len {
            let x0 = vld1q_f32(x_ptr.add(i));
            let x1 = vld1q_f32(x_ptr.add(i + 4));
            let x2 = vld1q_f32(x_ptr.add(i + 8));
            let x3 = vld1q_f32(x_ptr.add(i + 12));
            let w0 = vld1q_f32(w_ptr.add(i));
            let w1 = vld1q_f32(w_ptr.add(i + 4));
            let w2 = vld1q_f32(w_ptr.add(i + 8));
            let w3 = vld1q_f32(w_ptr.add(i + 12));
            vst1q_f32(out_ptr.add(i), vmulq_f32(vmulq_f32(x0, inv_v), w0));
            vst1q_f32(out_ptr.add(i + 4), vmulq_f32(vmulq_f32(x1, inv_v), w1));
            vst1q_f32(out_ptr.add(i + 8), vmulq_f32(vmulq_f32(x2, inv_v), w2));
            vst1q_f32(out_ptr.add(i + 12), vmulq_f32(vmulq_f32(x3, inv_v), w3));
            i += 16;
        }
        while i + 4 <= len {
            let x0 = vld1q_f32(x_ptr.add(i));
            let w0 = vld1q_f32(w_ptr.add(i));
            vst1q_f32(out_ptr.add(i), vmulq_f32(vmulq_f32(x0, inv_v), w0));
            i += 4;
        }
        while i < len {
            *out_ptr.add(i) = *x_ptr.add(i) * inv * *w_ptr.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_scale_in_place(x: &mut [f32], scale: f32) {
    use std::arch::aarch64::*;

    let len = x.len();
    let ptr = x.as_mut_ptr();
    let scale_v = vdupq_n_f32(scale);
    let mut i = 0;
    unsafe {
        while i + 16 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            let x2 = vld1q_f32(ptr.add(i + 8));
            let x3 = vld1q_f32(ptr.add(i + 12));
            vst1q_f32(ptr.add(i), vmulq_f32(x0, scale_v));
            vst1q_f32(ptr.add(i + 4), vmulq_f32(x1, scale_v));
            vst1q_f32(ptr.add(i + 8), vmulq_f32(x2, scale_v));
            vst1q_f32(ptr.add(i + 12), vmulq_f32(x3, scale_v));
            i += 16;
        }
        while i + 4 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            vst1q_f32(ptr.add(i), vmulq_f32(x0, scale_v));
            i += 4;
        }
        while i < len {
            *ptr.add(i) *= scale;
            i += 1;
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

/// Four independent dot products over the same vector `a`, keeping each
/// row's `k` accumulation order identical to [`dot`].
///
/// The four accumulator chains are interleaved so the FP pipeline can hide
/// multiply/add latency without changing any individual row's rounding.
#[inline]
pub fn dot4(a: &[f32], b0: &[f32], b1: &[f32], b2: &[f32], b3: &[f32]) -> [f32; 4] {
    debug_assert_eq!(a.len(), b0.len());
    debug_assert_eq!(a.len(), b1.len());
    debug_assert_eq!(a.len(), b2.len());
    debug_assert_eq!(a.len(), b3.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for i in 0..a.len() {
        let ai = a[i];
        s0 += ai * b0[i];
        s1 += ai * b1[i];
        s2 += ai * b2[i];
        s3 += ai * b3[i];
    }
    [s0, s1, s2, s3]
}

/// `dst[i] += scale * src[i]`.
pub fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    if has_neon() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon_add_scaled(dst, src, scale) };
            return;
        }
    }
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
    if has_neon() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon_scale_in_place(x, inv) };
            return;
        }
    }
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
    if has_neon() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { neon_rmsnorm_apply(x, weight, inv, out) };
            return;
        }
    }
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
    // The rotation angle for pair `i` is shared by every head, so compute
    // theta.powf + sin_cos once per pair and apply it across all heads.
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
        let angle = pos as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        let mut base = i;
        for _ in 0..n_heads {
            let x0 = x[base];
            let x1 = x[base + half];
            x[base] = x0 * cos - x1 * sin;
            x[base + half] = x0 * sin + x1 * cos;
            base += head_dim;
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
        let mut t = 0;
        while t + 4 <= seq_len {
            let base = t * kv_dim + kv_h * head_dim;
            let k0 = &k_cache[base..base + head_dim];
            let k1 = &k_cache[base + kv_dim..base + kv_dim + head_dim];
            let k2 = &k_cache[base + 2 * kv_dim..base + 2 * kv_dim + head_dim];
            let k3 = &k_cache[base + 3 * kv_dim..base + 3 * kv_dim + head_dim];
            let s = dot4(qh, k0, k1, k2, k3);
            scores[t] = s[0] * scale;
            scores[t + 1] = s[1] * scale;
            scores[t + 2] = s[2] * scale;
            scores[t + 3] = s[3] * scale;
            t += 4;
        }
        while t < seq_len {
            let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            scores[t] = dot(qh, kh) * scale;
            t += 1;
        }
        softmax(&mut scores);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in 0..seq_len {
            let p = scores[t];
            let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            add_scaled(oh, vh, p);
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
