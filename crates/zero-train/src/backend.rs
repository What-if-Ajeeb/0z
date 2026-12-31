//! Backend abstraction for the buffer-based training graph.
//!
//! The device training graph (`device.rs`) is generic over [`TrainBackend`]:
//! [`CpuBackend`] is a pure-Rust reference used for tests and parity checks,
//! while `GpuBackend` (`gpu_backend.rs`) maps the same operations to our CUDA
//! kernels in `zero-gpu`.

use zero_cpu::{dot, softmax, swiglu};

/// A contiguous f32 buffer on the CPU.
#[derive(Debug, Clone, Default)]
pub struct CpuBuf {
    pub data: Vec<f32>,
}

/// Result type used by backend operations.
pub type BResult<T> = Result<T, String>;

/// Low-level tensor operations needed to train the looped MoE model.
///
/// Matrix convention (same as `zero-gpu` kernels): row-major, activations are
/// rows, weights are `[in_dim, out_dim]`, `C[M, N] = op(A) @ op(B)` where
/// `op(A) = A^T` if `trans_a` (A stored `[K, M]`) and `op(B) = B^T` if
/// `trans_b` (B stored `[N, K]`).
pub trait TrainBackend {
    type Buf: Clone;

    fn alloc_zeros(&self, len: usize) -> BResult<Self::Buf>;
    fn upload(&self, data: &[f32]) -> BResult<Self::Buf>;
    fn download(&self, buf: &Self::Buf) -> BResult<Vec<f32>>;
    fn len(&self, buf: &Self::Buf) -> usize;

    fn zero(&self, buf: &mut Self::Buf) -> BResult<()>;
    fn copy(&self, dst: &mut Self::Buf, src: &Self::Buf) -> BResult<()>;
    /// `dst += src`
    fn add(&self, dst: &mut Self::Buf, src: &Self::Buf) -> BResult<()>;
    /// `dst += scale * src`
    fn add_scaled(&self, dst: &mut Self::Buf, src: &Self::Buf, scale: f32) -> BResult<()>;
    /// `buf *= scale`
    fn scale(&self, buf: &mut Self::Buf, scale: f32) -> BResult<()>;
    /// Sum of squared elements, accumulated in f64 on the host.
    fn sum_sq(&self, buf: &Self::Buf) -> BResult<f64>;

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        out: &mut Self::Buf,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> BResult<()>;

    /// `out = rmsnorm(x, w)` over rows of length `cols`.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_fwd(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        out: &mut Self::Buf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()>;

    /// Writes `dx`, accumulates `dw += ...`.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_bwd(
        &self,
        x: &Self::Buf,
        w: &Self::Buf,
        dy: &Self::Buf,
        dx: &mut Self::Buf,
        dw: &mut Self::Buf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()>;

    /// Out-of-place RoPE forward.
    #[allow(clippy::too_many_arguments)]
    fn rope_fwd(
        &self,
        x: &Self::Buf,
        out: &mut Self::Buf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()>;

    /// Out-of-place RoPE backward (inverse rotation).
    #[allow(clippy::too_many_arguments)]
    fn rope_bwd(
        &self,
        dy: &Self::Buf,
        dx: &mut Self::Buf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()>;

    fn swiglu_fwd(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        out: &mut Self::Buf,
        n: usize,
    ) -> BResult<()>;

    /// Writes `dgate` and `dup`.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_bwd(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        dout: &Self::Buf,
        dgate: &mut Self::Buf,
        dup: &mut Self::Buf,
        n: usize,
    ) -> BResult<()>;

    /// Causal GQA attention forward: `out[t, q_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_fwd(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        out: &mut Self::Buf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()>;

    /// Causal GQA attention backward: writes `dq`, `dk`, `dv` (overwrite).
    #[allow(clippy::too_many_arguments)]
    fn attention_bwd(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        out: &Self::Buf,
        dout: &Self::Buf,
        dq: &mut Self::Buf,
        dk: &mut Self::Buf,
        dv: &mut Self::Buf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()>;

    /// Row gather: `out[r, :] = table[ids[r], :]`.
    fn gather_rows(
        &self,
        table: &Self::Buf,
        ids: &[u32],
        out: &mut Self::Buf,
        cols: usize,
    ) -> BResult<()>;

    /// Row scatter-add: `dst[ids[r], :] += src[r, :]` (accumulates).
    fn scatter_add_rows(
        &self,
        dst: &mut Self::Buf,
        ids: &[u32],
        src: &Self::Buf,
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// Weighted row scatter-add: `dst[ids[r], :] += weights[r] * src[r, :]`.
    #[allow(clippy::too_many_arguments)]
    fn scatter_add_weighted_rows(
        &self,
        dst: &mut Self::Buf,
        ids: &[u32],
        weights: &[f32],
        src: &Self::Buf,
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// In place: `buf[r, :] *= weights[r]`.
    fn scale_rows(
        &self,
        buf: &mut Self::Buf,
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// `out[r] = dot(a[r], b[r])`.
    fn row_dot(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        out: &mut Self::Buf,
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// `out[r, j] = x[r, j] + table[row, j]`.
    #[allow(clippy::too_many_arguments)]
    fn row_broadcast_add(
        &self,
        x: &Self::Buf,
        table: &Self::Buf,
        row: usize,
        out: &mut Self::Buf,
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// `dw[row, j] += sum_r dy[r, j]`.
    #[allow(clippy::too_many_arguments)]
    fn row_sum_add(
        &self,
        dy: &Self::Buf,
        dw: &mut Self::Buf,
        row: usize,
        rows: usize,
        cols: usize,
    ) -> BResult<()>;

    /// Weighted-mean cross-entropy loss over `t` rows of `logits [t, v]`.
    /// `mask` is an optional per-row weight (0 = ignore prompt/context token);
    /// the loss is normalized by the sum of weights (or `t` when `mask` is None).
    fn cross_entropy_fwd(
        &self,
        logits: &Self::Buf,
        targets: &[u32],
        mask: Option<&[f32]>,
        t: usize,
        v: usize,
    ) -> BResult<f32>;

    /// Writes `dlogits = grad_scale * mask[i] / sum(mask) * (softmax - onehot)`
    /// (or `/ t` when `mask` is None).
    #[allow(clippy::too_many_arguments)]
    fn cross_entropy_bwd(
        &self,
        logits: &Self::Buf,
        targets: &[u32],
        mask: Option<&[f32]>,
        dlogits: &mut Self::Buf,
        t: usize,
        v: usize,
        grad_scale: f32,
    ) -> BResult<()>;

    /// Decoupled weight-decay AdamW update, matching `optim::AdamW`.
    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        &self,
        param: &mut Self::Buf,
        grad: &Self::Buf,
        m: &mut Self::Buf,
        v: &mut Self::Buf,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        grad_scale: f32,
    ) -> BResult<()>;
}

fn check_len(buf: &CpuBuf, need: usize, what: &str) -> BResult<()> {
    if buf.data.len() != need {
        Err(format!(
            "cpu backend {what}: expected {need} elements, got {}",
            buf.data.len()
        ))
    } else {
        Ok(())
    }
}

/// Pure-Rust reference implementation of [`TrainBackend`].
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl TrainBackend for CpuBackend {
    type Buf = CpuBuf;

    fn alloc_zeros(&self, len: usize) -> BResult<CpuBuf> {
        Ok(CpuBuf {
            data: vec![0.0; len],
        })
    }

    fn upload(&self, data: &[f32]) -> BResult<CpuBuf> {
        Ok(CpuBuf {
            data: data.to_vec(),
        })
    }

    fn download(&self, buf: &CpuBuf) -> BResult<Vec<f32>> {
        Ok(buf.data.clone())
    }

    fn len(&self, buf: &CpuBuf) -> usize {
        buf.data.len()
    }

    fn zero(&self, buf: &mut CpuBuf) -> BResult<()> {
        buf.data.fill(0.0);
        Ok(())
    }

    fn copy(&self, dst: &mut CpuBuf, src: &CpuBuf) -> BResult<()> {
        check_len(dst, src.data.len(), "copy dst")?;
        dst.data.copy_from_slice(&src.data);
        Ok(())
    }

    fn add(&self, dst: &mut CpuBuf, src: &CpuBuf) -> BResult<()> {
        check_len(dst, src.data.len(), "add")?;
        for (d, s) in dst.data.iter_mut().zip(&src.data) {
            *d += *s;
        }
        Ok(())
    }

    fn add_scaled(&self, dst: &mut CpuBuf, src: &CpuBuf, scale: f32) -> BResult<()> {
        check_len(dst, src.data.len(), "add_scaled")?;
        for (d, s) in dst.data.iter_mut().zip(&src.data) {
            *d += scale * *s;
        }
        Ok(())
    }

    fn scale(&self, buf: &mut CpuBuf, scale: f32) -> BResult<()> {
        for x in buf.data.iter_mut() {
            *x *= scale;
        }
        Ok(())
    }

    fn sum_sq(&self, buf: &CpuBuf) -> BResult<f64> {
        Ok(buf.data.iter().map(|&x| (x as f64) * (x as f64)).sum())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        a: &CpuBuf,
        b: &CpuBuf,
        out: &mut CpuBuf,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> BResult<()> {
        check_len(out, m * n, "gemm out")?;
        if trans_a {
            check_len(a, k * m, "gemm A (transposed)")?;
        } else {
            check_len(a, m * k, "gemm A")?;
        }
        if trans_b {
            check_len(b, n * k, "gemm B (transposed)")?;
        } else {
            check_len(b, k * n, "gemm B")?;
        }
        if !accum {
            out.data.fill(0.0);
        }
        for i in 0..m {
            for p in 0..k {
                let av = if trans_a {
                    a.data[p * m + i]
                } else {
                    a.data[i * k + p]
                };
                if av == 0.0 {
                    continue;
                }
                for j in 0..n {
                    let bv = if trans_b {
                        b.data[j * k + p]
                    } else {
                        b.data[p * n + j]
                    };
                    out.data[i * n + j] += av * bv;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_fwd(
        &self,
        x: &CpuBuf,
        w: &CpuBuf,
        out: &mut CpuBuf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()> {
        check_len(x, rows * cols, "rmsnorm x")?;
        check_len(w, cols, "rmsnorm w")?;
        check_len(out, rows * cols, "rmsnorm out")?;
        for r in 0..rows {
            let xr = &x.data[r * cols..(r + 1) * cols];
            let mean_sq: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            let or = &mut out.data[r * cols..(r + 1) * cols];
            for j in 0..cols {
                or[j] = xr[j] * inv * w.data[j];
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_bwd(
        &self,
        x: &CpuBuf,
        w: &CpuBuf,
        dy: &CpuBuf,
        dx: &mut CpuBuf,
        dw: &mut CpuBuf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()> {
        check_len(x, rows * cols, "rmsnorm_bwd x")?;
        check_len(w, cols, "rmsnorm_bwd w")?;
        check_len(dy, rows * cols, "rmsnorm_bwd dy")?;
        check_len(dx, rows * cols, "rmsnorm_bwd dx")?;
        check_len(dw, cols, "rmsnorm_bwd dw")?;
        for r in 0..rows {
            let xr = &x.data[r * cols..(r + 1) * cols];
            let dyr = &dy.data[r * cols..(r + 1) * cols];
            let mean_sq: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            let mut dot_g_y = 0.0f32;
            for j in 0..cols {
                let y = xr[j] * inv * w.data[j];
                dot_g_y += dyr[j] * y;
                dw.data[j] += dyr[j] * xr[j] * inv;
            }
            let coeff = dot_g_y / (cols as f32 * (mean_sq + eps));
            let dxr = &mut dx.data[r * cols..(r + 1) * cols];
            for j in 0..cols {
                let ghat = dyr[j] * w.data[j];
                dxr[j] = ghat * inv - xr[j] * coeff;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_fwd(
        &self,
        x: &CpuBuf,
        out: &mut CpuBuf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()> {
        let cols = n_heads * head_dim;
        check_len(x, rows * cols, "rope x")?;
        check_len(out, rows * cols, "rope out")?;
        out.data.copy_from_slice(&x.data);
        for r in 0..rows {
            zero_cpu::rope(
                &mut out.data[r * cols..(r + 1) * cols],
                n_heads,
                head_dim,
                pos_offset + r,
                theta,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_bwd(
        &self,
        dy: &CpuBuf,
        dx: &mut CpuBuf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()> {
        let cols = n_heads * head_dim;
        check_len(dy, rows * cols, "rope_bwd dy")?;
        check_len(dx, rows * cols, "rope_bwd dx")?;
        let half = head_dim / 2;
        for r in 0..rows {
            let pos = pos_offset + r;
            for h in 0..n_heads {
                let base = r * cols + h * head_dim;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                    let (sin, cos) = (pos as f32 * freq).sin_cos();
                    let g0 = dy.data[base + i];
                    let g1 = dy.data[base + half + i];
                    dx.data[base + i] = g0 * cos + g1 * sin;
                    dx.data[base + half + i] = -g0 * sin + g1 * cos;
                }
            }
        }
        Ok(())
    }

    fn swiglu_fwd(&self, gate: &CpuBuf, up: &CpuBuf, out: &mut CpuBuf, n: usize) -> BResult<()> {
        check_len(gate, n, "swiglu gate")?;
        check_len(up, n, "swiglu up")?;
        check_len(out, n, "swiglu out")?;
        swiglu(&gate.data, &up.data, &mut out.data);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu_bwd(
        &self,
        gate: &CpuBuf,
        up: &CpuBuf,
        dout: &CpuBuf,
        dgate: &mut CpuBuf,
        dup: &mut CpuBuf,
        n: usize,
    ) -> BResult<()> {
        check_len(gate, n, "swiglu_bwd gate")?;
        check_len(up, n, "swiglu_bwd up")?;
        check_len(dout, n, "swiglu_bwd dout")?;
        check_len(dgate, n, "swiglu_bwd dgate")?;
        check_len(dup, n, "swiglu_bwd dup")?;
        for i in 0..n {
            let x = gate.data[i];
            let sig = 1.0 / (1.0 + (-x).exp());
            let silu_x = x * sig;
            let dsilu = sig * (1.0 + x * (1.0 - sig));
            dgate.data[i] = dout.data[i] * up.data[i] * dsilu;
            dup.data[i] = dout.data[i] * silu_x;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_fwd(
        &self,
        q: &CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        out: &mut CpuBuf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()> {
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        check_len(q, t * q_dim, "attention q")?;
        check_len(k, t * kv_dim, "attention k")?;
        check_len(v, t * kv_dim, "attention v")?;
        check_len(out, t * q_dim, "attention out")?;
        if n_kv == 0 || !n_q.is_multiple_of(n_kv) {
            return Err("attention: n_kv must divide n_q".into());
        }
        let group = n_q / n_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        out.data.fill(0.0);
        for row in 0..t {
            for h in 0..n_q {
                let kv_h = h / group;
                let qo = row * q_dim + h * head_dim;
                let qh = &q.data[qo..qo + head_dim];
                let mut scores = vec![0.0f32; row + 1];
                for (s, score) in scores.iter_mut().enumerate() {
                    let ko = s * kv_dim + kv_h * head_dim;
                    *score = dot(qh, &k.data[ko..ko + head_dim]) * scale;
                }
                softmax(&mut scores);
                let oh = &mut out.data[qo..qo + head_dim];
                for (s, &p) in scores.iter().enumerate() {
                    let vo = s * kv_dim + kv_h * head_dim;
                    for dd in 0..head_dim {
                        oh[dd] += p * v.data[vo + dd];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_bwd(
        &self,
        q: &CpuBuf,
        k: &CpuBuf,
        v: &CpuBuf,
        out: &CpuBuf,
        dout: &CpuBuf,
        dq: &mut CpuBuf,
        dk: &mut CpuBuf,
        dv: &mut CpuBuf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()> {
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        check_len(q, t * q_dim, "attention_bwd q")?;
        check_len(k, t * kv_dim, "attention_bwd k")?;
        check_len(v, t * kv_dim, "attention_bwd v")?;
        check_len(out, t * q_dim, "attention_bwd out")?;
        check_len(dout, t * q_dim, "attention_bwd dout")?;
        check_len(dq, t * q_dim, "attention_bwd dq")?;
        check_len(dk, t * kv_dim, "attention_bwd dk")?;
        check_len(dv, t * kv_dim, "attention_bwd dv")?;
        if n_kv == 0 || !n_q.is_multiple_of(n_kv) {
            return Err("attention_bwd: n_kv must divide n_q".into());
        }
        let group = n_q / n_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        dq.data.fill(0.0);
        dk.data.fill(0.0);
        dv.data.fill(0.0);
        for row in 0..t {
            for h in 0..n_q {
                let kv_h = h / group;
                let qo = row * q_dim + h * head_dim;
                let qh = &q.data[qo..qo + head_dim];
                let mut scores = vec![0.0f32; row + 1];
                for (s, score) in scores.iter_mut().enumerate() {
                    let ko = s * kv_dim + kv_h * head_dim;
                    *score = dot(qh, &k.data[ko..ko + head_dim]) * scale;
                }
                softmax(&mut scores);
                let dout_h = &dout.data[qo..qo + head_dim];
                let mut dp = vec![0.0f32; row + 1];
                let mut sum_p_dp = 0.0f32;
                for s in 0..=row {
                    let vo = s * kv_dim + kv_h * head_dim;
                    dp[s] = dot(dout_h, &v.data[vo..vo + head_dim]);
                    sum_p_dp += scores[s] * dp[s];
                }
                let _ = out; // out is only needed for D = dot(dout, out); equivalent to sum_p_dp
                for s in 0..=row {
                    let p = scores[s];
                    let ds = p * (dp[s] - sum_p_dp);
                    let ko = s * kv_dim + kv_h * head_dim;
                    for dd in 0..head_dim {
                        dq.data[qo + dd] += ds * scale * k.data[ko + dd];
                        dk.data[ko + dd] += ds * scale * qh[dd];
                        dv.data[ko + dd] += p * dout_h[dd];
                    }
                }
            }
        }
        Ok(())
    }

    fn gather_rows(
        &self,
        table: &CpuBuf,
        ids: &[u32],
        out: &mut CpuBuf,
        cols: usize,
    ) -> BResult<()> {
        if cols == 0 || !table.data.len().is_multiple_of(cols) {
            return Err("gather_rows: bad table/cols".into());
        }
        let table_rows = table.data.len() / cols;
        check_len(out, ids.len() * cols, "gather_rows out")?;
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= table_rows {
                return Err(format!("gather_rows: id {id} >= rows {table_rows}"));
            }
            let src = &table.data[id * cols..(id + 1) * cols];
            out.data[r * cols..(r + 1) * cols].copy_from_slice(src);
        }
        Ok(())
    }

    fn scatter_add_rows(
        &self,
        dst: &mut CpuBuf,
        ids: &[u32],
        src: &CpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        if ids.len() != rows || cols == 0 || !dst.data.len().is_multiple_of(cols) {
            return Err("scatter_add_rows: bad shapes".into());
        }
        check_len(src, rows * cols, "scatter_add_rows src")?;
        let dst_rows = dst.data.len() / cols;
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= dst_rows {
                return Err(format!("scatter_add_rows: id {id} >= rows {dst_rows}"));
            }
            let src_row = &src.data[r * cols..(r + 1) * cols];
            let dst_row = &mut dst.data[id * cols..(id + 1) * cols];
            for j in 0..cols {
                dst_row[j] += src_row[j];
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_add_weighted_rows(
        &self,
        dst: &mut CpuBuf,
        ids: &[u32],
        weights: &[f32],
        src: &CpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        if ids.len() != rows
            || weights.len() != rows
            || cols == 0
            || !dst.data.len().is_multiple_of(cols)
        {
            return Err("scatter_add_weighted_rows: bad shapes".into());
        }
        check_len(src, rows * cols, "scatter_add_weighted_rows src")?;
        let dst_rows = dst.data.len() / cols;
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= dst_rows {
                return Err(format!(
                    "scatter_add_weighted_rows: id {id} >= rows {dst_rows}"
                ));
            }
            let w = weights[r];
            let src_row = &src.data[r * cols..(r + 1) * cols];
            let dst_row = &mut dst.data[id * cols..(id + 1) * cols];
            for j in 0..cols {
                dst_row[j] += w * src_row[j];
            }
        }
        Ok(())
    }

    fn scale_rows(
        &self,
        buf: &mut CpuBuf,
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        if weights.len() != rows {
            return Err("scale_rows: weights length mismatch".into());
        }
        check_len(buf, rows * cols, "scale_rows buf")?;
        for r in 0..rows {
            let w = weights[r];
            let row = &mut buf.data[r * cols..(r + 1) * cols];
            for x in row.iter_mut() {
                *x *= w;
            }
        }
        Ok(())
    }

    fn row_dot(
        &self,
        a: &CpuBuf,
        b: &CpuBuf,
        out: &mut CpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        check_len(a, rows * cols, "row_dot a")?;
        check_len(b, rows * cols, "row_dot b")?;
        check_len(out, rows, "row_dot out")?;
        for r in 0..rows {
            out.data[r] = dot(
                &a.data[r * cols..(r + 1) * cols],
                &b.data[r * cols..(r + 1) * cols],
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn row_broadcast_add(
        &self,
        x: &CpuBuf,
        table: &CpuBuf,
        row: usize,
        out: &mut CpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        check_len(x, rows * cols, "row_broadcast_add x")?;
        check_len(out, rows * cols, "row_broadcast_add out")?;
        if table.data.len() < (row + 1) * cols {
            return Err("row_broadcast_add: table too small".into());
        }
        let tr = &table.data[row * cols..(row + 1) * cols];
        for i in 0..rows {
            for j in 0..cols {
                out.data[i * cols + j] = x.data[i * cols + j] + tr[j];
            }
        }
        Ok(())
    }

    fn row_sum_add(
        &self,
        dy: &CpuBuf,
        dw: &mut CpuBuf,
        row: usize,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        check_len(dy, rows * cols, "row_sum_add dy")?;
        if dw.data.len() < (row + 1) * cols {
            return Err("row_sum_add: dw too small".into());
        }
        for i in 0..rows {
            for j in 0..cols {
                dw.data[row * cols + j] += dy.data[i * cols + j];
            }
        }
        Ok(())
    }

    fn cross_entropy_fwd(
        &self,
        logits: &CpuBuf,
        targets: &[u32],
        mask: Option<&[f32]>,
        t: usize,
        v: usize,
    ) -> BResult<f32> {
        check_len(logits, t * v, "ce_fwd logits")?;
        if targets.len() != t {
            return Err("ce_fwd: targets length mismatch".into());
        }
        if let Some(m) = mask {
            if m.len() != t {
                return Err("ce_fwd: mask length mismatch".into());
            }
        }
        let weights: Vec<f32> = match mask {
            Some(m) => m.to_vec(),
            None => vec![1.0; t],
        };
        let denom: f32 = weights.iter().sum();
        let denom = if denom > 0.0 { denom } else { 1.0 };
        let mut loss = 0.0f32;
        for i in 0..t {
            if weights[i] == 0.0 {
                continue;
            }
            let row = &logits.data[i * v..(i + 1) * v];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
            let tgt = targets[i] as usize;
            if tgt >= v {
                return Err(format!("ce_fwd: target {tgt} >= vocab {v}"));
            }
            let logp = (row[tgt] - max) - sum.ln();
            loss -= weights[i] * logp / denom;
        }
        Ok(loss)
    }

    fn cross_entropy_bwd(
        &self,
        logits: &CpuBuf,
        targets: &[u32],
        mask: Option<&[f32]>,
        dlogits: &mut CpuBuf,
        t: usize,
        v: usize,
        grad_scale: f32,
    ) -> BResult<()> {
        check_len(logits, t * v, "ce_bwd logits")?;
        check_len(dlogits, t * v, "ce_bwd dlogits")?;
        if targets.len() != t {
            return Err("ce_bwd: targets length mismatch".into());
        }
        if let Some(m) = mask {
            if m.len() != t {
                return Err("ce_bwd: mask length mismatch".into());
            }
        }
        let weights: Vec<f32> = match mask {
            Some(m) => m.to_vec(),
            None => vec![1.0; t],
        };
        let denom: f32 = weights.iter().sum();
        let denom = if denom > 0.0 { denom } else { 1.0 };
        for i in 0..t {
            if weights[i] == 0.0 {
                for j in 0..v {
                    dlogits.data[i * v + j] = 0.0;
                }
                continue;
            }
            let row = &logits.data[i * v..(i + 1) * v];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let tgt = targets[i] as usize;
            if tgt >= v {
                return Err(format!("ce_bwd: target {tgt} >= vocab {v}"));
            }
            for j in 0..v {
                let mut p = exps[j] / sum;
                if j == tgt {
                    p -= 1.0;
                }
                dlogits.data[i * v + j] = grad_scale * weights[i] * p / denom;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        &self,
        param: &mut CpuBuf,
        grad: &CpuBuf,
        m: &mut CpuBuf,
        v: &mut CpuBuf,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        bc1: f32,
        bc2: f32,
        grad_scale: f32,
    ) -> BResult<()> {
        check_len(param, n, "adamw param")?;
        check_len(grad, n, "adamw grad")?;
        check_len(m, n, "adamw m")?;
        check_len(v, n, "adamw v")?;
        for j in 0..n {
            let gj = grad.data[j] * grad_scale;
            m.data[j] = beta1 * m.data[j] + (1.0 - beta1) * gj;
            v.data[j] = beta2 * v.data[j] + (1.0 - beta2) * gj * gj;
            let mhat = m.data[j] / bc1;
            let vhat = v.data[j] / bc2;
            param.data[j] -= lr * (mhat / (vhat.sqrt() + eps) + weight_decay * param.data[j]);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
