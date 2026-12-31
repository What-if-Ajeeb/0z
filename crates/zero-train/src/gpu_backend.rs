//! CUDA implementation of [`TrainBackend`] on top of `zero-gpu`.
//!
//! Every operation maps to our own CUDA kernels (`crates/zero-gpu/cuda/`).
//! Host-side routing logic (MoE top-k / aux loss) stays in `device.rs`, which
//! only needs to download the small `[T, E]` router logits.

use std::sync::Arc;

use zero_gpu::{CudaDevice, DeviceBuffer, GpuError};

use crate::backend::{BResult, TrainBackend};

/// Shared handle to a device buffer (cloning is cheap and does not duplicate
/// device memory).
#[derive(Clone)]
pub struct GpuBuf {
    inner: Arc<DeviceBuffer>,
}

impl GpuBuf {
    fn buf(&self) -> &DeviceBuffer {
        &self.inner
    }
}

/// A [`TrainBackend`] backed by a CUDA device.
pub struct GpuBackend {
    dev: CudaDevice,
}

impl GpuBackend {
    pub fn new(dev: CudaDevice) -> Self {
        GpuBackend { dev }
    }

    pub fn open(ordinal: usize) -> Result<Self, GpuError> {
        Ok(GpuBackend {
            dev: CudaDevice::open(ordinal)?,
        })
    }

    pub fn device(&self) -> &CudaDevice {
        &self.dev
    }

    #[allow(clippy::arc_with_non_send_sync)]
    fn wrap(&self, buf: DeviceBuffer) -> GpuBuf {
        GpuBuf {
            inner: Arc::new(buf),
        }
    }

    fn check_len(&self, buf: &GpuBuf, need: usize, what: &str) -> BResult<()> {
        if buf.buf().len_bytes() != need * 4 {
            Err(format!(
                "gpu backend {what}: expected {} bytes, got {}",
                need * 4,
                buf.buf().len_bytes()
            ))
        } else {
            Ok(())
        }
    }

    fn upload_i32(&self, data: &[u32]) -> BResult<GpuBuf> {
        let ints: Vec<i32> = data.iter().map(|&v| v as i32).collect();
        Ok(self.wrap(self.dev.alloc_i32(&ints).map_err(err)?))
    }
}

fn err(e: GpuError) -> String {
    e.to_string()
}

impl TrainBackend for GpuBackend {
    type Buf = GpuBuf;

    fn alloc_zeros(&self, len: usize) -> BResult<GpuBuf> {
        if len == 0 {
            return Err("gpu backend: cannot allocate 0 elements".into());
        }
        Ok(self.wrap(self.dev.alloc_zeroed(len * 4).map_err(err)?))
    }

    fn upload(&self, data: &[f32]) -> BResult<GpuBuf> {
        if data.is_empty() {
            return Err("gpu backend: cannot upload empty tensor".into());
        }
        Ok(self.wrap(self.dev.alloc_f32(data).map_err(err)?))
    }

    fn download(&self, buf: &GpuBuf) -> BResult<Vec<f32>> {
        let n = buf.buf().len_bytes() / 4;
        let mut out = vec![0.0f32; n];
        buf.buf().copy_to_f32(&mut out).map_err(err)?;
        Ok(out)
    }

    fn len(&self, buf: &GpuBuf) -> usize {
        buf.buf().len_bytes() / 4
    }

    fn zero(&self, buf: &mut GpuBuf) -> BResult<()> {
        buf.buf().zero().map_err(err)
    }

    fn copy(&self, dst: &mut GpuBuf, src: &GpuBuf) -> BResult<()> {
        self.check_len(dst, self.len(src), "copy")?;
        dst.buf().copy_from_device(src.buf()).map_err(err)
    }

    fn add(&self, dst: &mut GpuBuf, src: &GpuBuf) -> BResult<()> {
        let n = self.len(dst);
        self.check_len(src, n, "add")?;
        self.dev
            .add_scaled_f32(dst.buf(), src.buf(), 1.0, n)
            .map_err(err)
    }

    fn add_scaled(&self, dst: &mut GpuBuf, src: &GpuBuf, scale: f32) -> BResult<()> {
        let n = self.len(dst);
        self.check_len(src, n, "add_scaled")?;
        self.dev
            .add_scaled_f32(dst.buf(), src.buf(), scale, n)
            .map_err(err)
    }

    fn scale(&self, buf: &mut GpuBuf, scale: f32) -> BResult<()> {
        let n = self.len(buf);
        self.dev.scale_f32(buf.buf(), scale, n).map_err(err)
    }

    fn sum_sq(&self, buf: &GpuBuf) -> BResult<f64> {
        let n = self.len(buf);
        self.dev.sum_sq_f32(buf.buf(), n).map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        a: &GpuBuf,
        b: &GpuBuf,
        out: &mut GpuBuf,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        accum: bool,
    ) -> BResult<()> {
        self.dev
            .gemm_f32(
                a.buf(),
                b.buf(),
                out.buf(),
                m,
                k,
                n,
                trans_a,
                trans_b,
                accum,
            )
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_fwd(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        out: &mut GpuBuf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()> {
        self.dev
            .rmsnorm_f32(x.buf(), w.buf(), out.buf(), rows, cols, eps)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_bwd(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        dy: &GpuBuf,
        dx: &mut GpuBuf,
        dw: &mut GpuBuf,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> BResult<()> {
        self.dev
            .rmsnorm_bwd_f32(
                x.buf(),
                w.buf(),
                dy.buf(),
                dx.buf(),
                dw.buf(),
                rows,
                cols,
                eps,
            )
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_fwd(
        &self,
        x: &GpuBuf,
        out: &mut GpuBuf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()> {
        self.check_len(out, self.len(x), "rope_fwd out")?;
        out.buf().copy_from_device(x.buf()).map_err(err)?;
        self.dev
            .rope_f32(out.buf(), rows, n_heads, head_dim, pos_offset, theta)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_bwd(
        &self,
        dy: &GpuBuf,
        dx: &mut GpuBuf,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> BResult<()> {
        self.dev
            .rope_bwd_f32(
                dy.buf(),
                dx.buf(),
                rows,
                n_heads,
                head_dim,
                pos_offset,
                theta,
            )
            .map_err(err)
    }

    fn swiglu_fwd(&self, gate: &GpuBuf, up: &GpuBuf, out: &mut GpuBuf, n: usize) -> BResult<()> {
        self.dev
            .swiglu_f32(gate.buf(), up.buf(), out.buf(), n)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu_bwd(
        &self,
        gate: &GpuBuf,
        up: &GpuBuf,
        dout: &GpuBuf,
        dgate: &mut GpuBuf,
        dup: &mut GpuBuf,
        n: usize,
    ) -> BResult<()> {
        self.dev
            .swiglu_bwd_f32(gate.buf(), up.buf(), dout.buf(), dgate.buf(), dup.buf(), n)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_fwd(
        &self,
        q: &GpuBuf,
        k: &GpuBuf,
        v: &GpuBuf,
        out: &mut GpuBuf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()> {
        self.dev
            .attention_fwd_f32(q.buf(), k.buf(), v.buf(), out.buf(), t, n_q, n_kv, head_dim)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_bwd(
        &self,
        q: &GpuBuf,
        k: &GpuBuf,
        v: &GpuBuf,
        out: &GpuBuf,
        dout: &GpuBuf,
        dq: &mut GpuBuf,
        dk: &mut GpuBuf,
        dv: &mut GpuBuf,
        t: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> BResult<()> {
        self.dev
            .attention_bwd_f32(
                q.buf(),
                k.buf(),
                v.buf(),
                out.buf(),
                dout.buf(),
                dq.buf(),
                dk.buf(),
                dv.buf(),
                t,
                n_q,
                n_kv,
                head_dim,
            )
            .map_err(err)
    }

    fn gather_rows(
        &self,
        table: &GpuBuf,
        ids: &[u32],
        out: &mut GpuBuf,
        cols: usize,
    ) -> BResult<()> {
        let idb = self.upload_i32(ids)?;
        self.dev
            .gather_rows_f32(table.buf(), idb.buf(), out.buf(), ids.len(), cols)
            .map_err(err)
    }

    fn scatter_add_rows(
        &self,
        dst: &mut GpuBuf,
        ids: &[u32],
        src: &GpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        let idb = self.upload_i32(ids)?;
        self.dev
            .scatter_add_rows_f32(dst.buf(), idb.buf(), src.buf(), rows, cols)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_add_weighted_rows(
        &self,
        dst: &mut GpuBuf,
        ids: &[u32],
        weights: &[f32],
        src: &GpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        let idb = self.upload_i32(ids)?;
        let wb = self.wrap(self.dev.alloc_f32(weights).map_err(err)?);
        self.dev
            .scatter_add_weighted_rows_f32(dst.buf(), idb.buf(), wb.buf(), src.buf(), rows, cols)
            .map_err(err)
    }

    fn scale_rows(
        &self,
        buf: &mut GpuBuf,
        weights: &[f32],
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        let wb = self.wrap(self.dev.alloc_f32(weights).map_err(err)?);
        self.dev
            .scale_rows_f32(buf.buf(), wb.buf(), rows, cols)
            .map_err(err)
    }

    fn row_dot(
        &self,
        a: &GpuBuf,
        b: &GpuBuf,
        out: &mut GpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        self.dev
            .row_dot_f32(a.buf(), b.buf(), out.buf(), rows, cols)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn row_broadcast_add(
        &self,
        x: &GpuBuf,
        table: &GpuBuf,
        row: usize,
        out: &mut GpuBuf,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        self.dev
            .row_broadcast_add_f32(x.buf(), table.buf(), out.buf(), row, rows, cols)
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn row_sum_add(
        &self,
        dy: &GpuBuf,
        dw: &mut GpuBuf,
        row: usize,
        rows: usize,
        cols: usize,
    ) -> BResult<()> {
        self.dev
            .row_sum_add_f32(dy.buf(), dw.buf(), row, rows, cols)
            .map_err(err)
    }

    fn cross_entropy_fwd(
        &self,
        logits: &GpuBuf,
        targets: &[u32],
        mask: Option<&[f32]>,
        t: usize,
        v: usize,
    ) -> BResult<f32> {
        if targets.len() != t {
            return Err("gpu backend ce_fwd: targets length mismatch".into());
        }
        let weights: Vec<f32> = match mask {
            Some(m) => {
                if m.len() != t {
                    return Err("gpu backend ce_fwd: mask length mismatch".into());
                }
                m.to_vec()
            }
            None => vec![1.0; t],
        };
        let denom: f32 = weights.iter().sum();
        if denom <= 0.0 {
            return Ok(0.0);
        }
        let tb = self.upload_i32(targets)?;
        let wb = self.upload(&weights)?;
        let losses = self.wrap(self.dev.alloc_zeroed(t * 4).map_err(err)?);
        self.dev
            .cross_entropy_masked_fwd_f32(logits.buf(), tb.buf(), wb.buf(), losses.buf(), t, v)
            .map_err(err)?;
        let mut host = vec![0.0f32; t];
        losses.buf().copy_to_f32(&mut host).map_err(err)?;
        Ok(host.iter().sum::<f32>() / denom)
    }

    fn cross_entropy_bwd(
        &self,
        logits: &GpuBuf,
        targets: &[u32],
        mask: Option<&[f32]>,
        dlogits: &mut GpuBuf,
        t: usize,
        v: usize,
        grad_scale: f32,
    ) -> BResult<()> {
        if targets.len() != t {
            return Err("gpu backend ce_bwd: targets length mismatch".into());
        }
        let weights: Vec<f32> = match mask {
            Some(m) => {
                if m.len() != t {
                    return Err("gpu backend ce_bwd: mask length mismatch".into());
                }
                m.to_vec()
            }
            None => vec![1.0; t],
        };
        let denom: f32 = weights.iter().sum();
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let tb = self.upload_i32(targets)?;
        let wb = self.upload(&weights)?;
        self.dev
            .cross_entropy_masked_bwd_f32(
                logits.buf(),
                tb.buf(),
                wb.buf(),
                dlogits.buf(),
                t,
                v,
                grad_scale,
                inv_denom,
            )
            .map_err(err)
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        &self,
        param: &mut GpuBuf,
        grad: &GpuBuf,
        m: &mut GpuBuf,
        v: &mut GpuBuf,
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
        self.dev
            .adamw_step_f32(
                param.buf(),
                grad.buf(),
                m.buf(),
                v.buf(),
                n,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                bc1,
                bc2,
                grad_scale,
            )
            .map_err(err)
    }
}
