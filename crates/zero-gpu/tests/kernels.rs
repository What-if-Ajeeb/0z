//! Kernel parity tests against simple host references.
//!
//! On machines without a CUDA device (or when built without the `cuda`
//! feature) every test skips with a printed notice so `cargo test` stays green
//! on CPU-only/Termux setups. On a GPU machine these validate every kernel
//! wrapper in `zero_gpu::cuda` end to end.

use zero_gpu::{CudaDevice, DeviceBuffer, GpuError};

fn open_or_skip() -> Option<CudaDevice> {
    match CudaDevice::open(0) {
        Ok(d) => Some(d),
        Err(e) => {
            if !matches!(e, GpuError::FeatureDisabled) {
                eprintln!("skipping CUDA kernel test: {e}");
            }
            None
        }
    }
}

fn upload(dev: &CudaDevice, data: &[f32]) -> DeviceBuffer {
    dev.alloc_f32(data).expect("alloc_f32")
}

fn zeros(dev: &CudaDevice, n: usize) -> DeviceBuffer {
    dev.alloc_zeroed(n * 4).expect("alloc_zeroed")
}

fn download(buf: &DeviceBuffer, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    buf.copy_to_f32(&mut v).expect("copy_to_f32");
    v
}

fn rand_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..n)
        .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str, tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let scale = 1.0 + a.abs().max(b.abs());
        assert!(
            (a - b).abs() <= tol * scale,
            "{what}[{i}]: got {a}, want {b} (tol {tol})"
        );
    }
}

fn softmax_host(row: &[f32]) -> Vec<f32> {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = row.iter().map(|x| (x - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

#[test]
fn kernels_elementwise_and_memory_ops() {
    let Some(dev) = open_or_skip() else { return };

    // memory: upload / download / copy / zero / i32
    let a = rand_vec(1, 37);
    let ab = upload(&dev, &a);
    let acopy = zeros(&dev, 37);
    acopy.copy_from_device(&ab).unwrap();
    assert_eq!(download(&acopy, 37), a);
    let ib = dev.alloc_i32(&[1i32, -2, 300]).unwrap();
    let mut ih = [0i32; 3];
    ib.copy_to_i32(&mut ih).unwrap();
    assert_eq!(ih, [1, -2, 300]);
    acopy.zero().unwrap();
    assert!(download(&acopy, 37).iter().all(|&x| x == 0.0));

    // scale + add_scaled
    let n = 64usize;
    let x = rand_vec(2, n);
    let y = rand_vec(3, n);
    let xb = upload(&dev, &x);
    let yb = upload(&dev, &y);
    dev.add_scaled_f32(&xb, &yb, 0.5, n).unwrap();
    dev.scale_f32(&xb, 2.0, n).unwrap();
    let want: Vec<f32> = x.iter().zip(&y).map(|(a, b)| (a + 0.5 * b) * 2.0).collect();
    assert_close(&download(&xb, n), &want, "add_scaled+scale", 1e-6);

    // cast f32 -> bf16 -> f32
    let v = vec![1.0f32, -2.5, 0.0, 1.234567, -0.000123, 1e3];
    let vb = upload(&dev, &v);
    let bf = dev.alloc_zeroed(v.len() * 2).unwrap();
    dev.cast_f32_to_bf16(&vb, &bf, v.len()).unwrap();
    let back = zeros(&dev, v.len());
    dev.cast_bf16_to_f32(&bf, &back, v.len()).unwrap();
    let got = download(&back, v.len());
    for (i, (a, b)) in got.iter().zip(&v).enumerate() {
        let tol = b.abs() * 0.01 + 1e-5;
        assert!((a - b).abs() <= tol, "cast roundtrip[{i}]: {a} vs {b}");
    }

    // sum_sq (n > 256 to exercise multi-block reduction)
    let n = 1000usize;
    let v = rand_vec(4, n);
    let vb = upload(&dev, &v);
    let got = dev.sum_sq_f32(&vb, n).unwrap();
    let want: f64 = v.iter().map(|&x| x as f64 * x as f64).sum();
    assert!(
        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
        "sum_sq: got {got}, want {want}"
    );

    // adamw
    let n = 33usize;
    let mut p0 = rand_vec(5, n);
    let g0 = rand_vec(6, n);
    let mut m0 = rand_vec(7, n);
    // Second moments are non-negative in real training; abs() keeps the host
    // reference finite so the parity check is meaningful.
    let mut v0: Vec<f32> = rand_vec(8, n).into_iter().map(|x| x.abs()).collect();
    let p = upload(&dev, &p0);
    let g = upload(&dev, &g0);
    let m = upload(&dev, &m0);
    let v = upload(&dev, &v0);
    let (lr, b1, b2, eps, wd, bc1, bc2, gs) = (
        1e-3f32, 0.9f32, 0.95f32, 1e-8f32, 0.01f32, 0.5f32, 0.75f32, 0.8f32,
    );
    dev.adamw_step_f32(&p, &g, &m, &v, n, lr, b1, b2, eps, wd, bc1, bc2, gs)
        .unwrap();
    for j in 0..n {
        let gj = g0[j] * gs;
        m0[j] = b1 * m0[j] + (1.0 - b1) * gj;
        v0[j] = b2 * v0[j] + (1.0 - b2) * gj * gj;
        p0[j] -= lr * ((m0[j] / bc1) / ((v0[j] / bc2).sqrt() + eps) + wd * p0[j]);
    }
    assert_close(&download(&p, n), &p0, "adamw param", 1e-5);
    assert_close(&download(&m, n), &m0, "adamw m", 1e-5);
    assert_close(&download(&v, n), &v0, "adamw v", 1e-5);
}

#[test]
fn kernels_gemm_all_transposes_and_accum() {
    let Some(dev) = open_or_skip() else { return };
    let (m, k, n) = (19usize, 23usize, 17usize);
    let a = rand_vec(11, m * k);
    let b = rand_vec(12, k * n);
    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                expected[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    for &ta in &[false, true] {
        for &tb in &[false, true] {
            let stored_a = if ta {
                let mut t = vec![0.0f32; k * m];
                for i in 0..m {
                    for p in 0..k {
                        t[p * m + i] = a[i * k + p];
                    }
                }
                t
            } else {
                a.clone()
            };
            let stored_b = if tb {
                let mut t = vec![0.0f32; n * k];
                for p in 0..k {
                    for j in 0..n {
                        t[j * k + p] = b[p * n + j];
                    }
                }
                t
            } else {
                b.clone()
            };
            let ab = upload(&dev, &stored_a);
            let bb = upload(&dev, &stored_b);
            let out = zeros(&dev, m * n);
            dev.gemm_f32(&ab, &bb, &out, m, k, n, ta, tb, false)
                .unwrap();
            assert_close(&download(&out, m * n), &expected, "gemm", 1e-4);

            let c0 = rand_vec(13, m * n);
            let cb = upload(&dev, &c0);
            dev.gemm_f32(&ab, &bb, &cb, m, k, n, ta, tb, true).unwrap();
            let want: Vec<f32> = c0.iter().zip(&expected).map(|(c, e)| c + e).collect();
            assert_close(&download(&cb, m * n), &want, "gemm accum", 1e-4);
        }
    }
}

#[test]
fn kernels_rmsnorm_rope_swiglu_fwd_bwd() {
    let Some(dev) = open_or_skip() else { return };
    // RMSNorm forward + backward.
    let (rows, cols) = (5usize, 48usize);
    let eps = 1e-5f32;
    let x = rand_vec(21, rows * cols);
    let w = rand_vec(22, cols);
    let dy = rand_vec(23, rows * cols);
    let xb = upload(&dev, &x);
    let wb = upload(&dev, &w);
    let yb = zeros(&dev, rows * cols);
    dev.rmsnorm_f32(&xb, &wb, &yb, rows, cols, eps).unwrap();
    let mut want_y = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let xr = &x[r * cols..(r + 1) * cols];
        let ms: f32 = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for j in 0..cols {
            want_y[r * cols + j] = xr[j] * inv * w[j];
        }
    }
    assert_close(&download(&yb, rows * cols), &want_y, "rmsnorm fwd", 1e-5);

    let dyb = upload(&dev, &dy);
    let dxb = zeros(&dev, rows * cols);
    let dwb = zeros(&dev, cols);
    dev.rmsnorm_bwd_f32(&xb, &wb, &dyb, &dxb, &dwb, rows, cols, eps)
        .unwrap();
    let mut want_dx = vec![0.0f32; rows * cols];
    let mut want_dw = vec![0.0f32; cols];
    for r in 0..rows {
        let xr = &x[r * cols..(r + 1) * cols];
        let dyr = &dy[r * cols..(r + 1) * cols];
        let ms: f32 = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        let mut dot_gy = 0.0f32;
        for j in 0..cols {
            dot_gy += dyr[j] * xr[j] * inv * w[j];
            want_dw[j] += dyr[j] * xr[j] * inv;
        }
        let coeff = dot_gy / (cols as f32 * (ms + eps));
        for j in 0..cols {
            want_dx[r * cols + j] = dyr[j] * w[j] * inv - xr[j] * coeff;
        }
    }
    assert_close(
        &download(&dxb, rows * cols),
        &want_dx,
        "rmsnorm bwd dx",
        1e-4,
    );
    assert_close(&download(&dwb, cols), &want_dw, "rmsnorm bwd dw", 1e-4);

    // SwiGLU forward + backward.
    let n = 77usize;
    let gate = rand_vec(24, n);
    let up = rand_vec(25, n);
    let dout = rand_vec(26, n);
    let (gb, ub, dob) = (upload(&dev, &gate), upload(&dev, &up), upload(&dev, &dout));
    let outb = zeros(&dev, n);
    dev.swiglu_f32(&gb, &ub, &outb, n).unwrap();
    let mut want_out = vec![0.0f32; n];
    zero_cpu::swiglu(&gate, &up, &mut want_out);
    assert_close(&download(&outb, n), &want_out, "swiglu fwd", 1e-5);
    let dgb = zeros(&dev, n);
    let dub = zeros(&dev, n);
    dev.swiglu_bwd_f32(&gb, &ub, &dob, &dgb, &dub, n).unwrap();
    let mut want_dg = vec![0.0f32; n];
    let mut want_du = vec![0.0f32; n];
    for i in 0..n {
        let g = gate[i];
        let sig = 1.0 / (1.0 + (-g).exp());
        let silu = g * sig;
        want_dg[i] = dout[i] * up[i] * sig * (1.0 + g * (1.0 - sig));
        want_du[i] = dout[i] * silu;
    }
    assert_close(&download(&dgb, n), &want_dg, "swiglu bwd dgate", 1e-4);
    assert_close(&download(&dub, n), &want_du, "swiglu bwd dup", 1e-4);

    // RoPE forward + backward.
    let (rows, n_heads, head_dim) = (4usize, 3usize, 8usize);
    let cols = n_heads * head_dim;
    let x = rand_vec(27, rows * cols);
    let dy = rand_vec(28, rows * cols);
    let xb = upload(&dev, &x);
    let yb = zeros(&dev, rows * cols);
    yb.copy_from_device(&xb).unwrap();
    dev.rope_f32(&yb, rows, n_heads, head_dim, 2, 10000.0)
        .unwrap();
    let mut want_y = x.clone();
    for r in 0..rows {
        zero_cpu::rope(
            &mut want_y[r * cols..(r + 1) * cols],
            n_heads,
            head_dim,
            2 + r,
            10000.0,
        );
    }
    assert_close(&download(&yb, rows * cols), &want_y, "rope fwd", 1e-4);

    let dyb = upload(&dev, &dy);
    let dxb = zeros(&dev, rows * cols);
    dev.rope_bwd_f32(&dyb, &dxb, rows, n_heads, head_dim, 2, 10000.0)
        .unwrap();
    let mut want_dx = vec![0.0f32; rows * cols];
    let half = head_dim / 2;
    for r in 0..rows {
        let pos = (2 + r) as f32;
        for h in 0..n_heads {
            for i in 0..half {
                let freq = 1.0 / 10000f32.powf((2 * i) as f32 / head_dim as f32);
                let (s, c) = (pos * freq).sin_cos();
                let base = r * cols + h * head_dim;
                let g0 = dy[base + i];
                let g1 = dy[base + half + i];
                want_dx[base + i] = g0 * c + g1 * s;
                want_dx[base + half + i] = -g0 * s + g1 * c;
            }
        }
    }
    assert_close(&download(&dxb, rows * cols), &want_dx, "rope bwd", 1e-4);
}

#[test]
fn kernels_attention_fwd_bwd() {
    let Some(dev) = open_or_skip() else { return };
    let (t, n_q, n_kv, head_dim) = (7usize, 4usize, 2usize, 16usize);
    let q_dim = n_q * head_dim;
    let kv_dim = n_kv * head_dim;
    let q = rand_vec(31, t * q_dim);
    let k = rand_vec(32, t * kv_dim);
    let v = rand_vec(33, t * kv_dim);
    let dout = rand_vec(34, t * q_dim);
    let (qb, kb, vb) = (upload(&dev, &q), upload(&dev, &k), upload(&dev, &v));
    let outb = zeros(&dev, t * q_dim);
    dev.attention_fwd_f32(&qb, &kb, &vb, &outb, t, n_q, n_kv, head_dim)
        .unwrap();

    // Host reference.
    let group = n_q / n_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; t * q_dim];
    let mut probs_all = vec![vec![0.0f32; t]; t * n_q];
    for row in 0..t {
        for h in 0..n_q {
            let kv_h = h / group;
            let qo = row * q_dim + h * head_dim;
            let mut scores = vec![0.0f32; row + 1];
            for (s, score) in scores.iter_mut().enumerate() {
                let ko = s * kv_dim + kv_h * head_dim;
                let mut d = 0.0f32;
                for i in 0..head_dim {
                    d += q[qo + i] * k[ko + i];
                }
                *score = d * scale;
            }
            let p = softmax_host(&scores);
            for s in 0..=row {
                probs_all[row * n_q + h][s] = p[s];
                let ko = s * kv_dim + kv_h * head_dim;
                for i in 0..head_dim {
                    out[qo + i] += p[s] * v[ko + i];
                }
            }
        }
    }
    assert_close(&download(&outb, t * q_dim), &out, "attention fwd", 1e-4);

    let doutb = upload(&dev, &dout);
    let dqb = zeros(&dev, t * q_dim);
    let dkb = zeros(&dev, t * kv_dim);
    let dvb = zeros(&dev, t * kv_dim);
    dev.attention_bwd_f32(
        &qb, &kb, &vb, &outb, &doutb, &dqb, &dkb, &dvb, t, n_q, n_kv, head_dim,
    )
    .unwrap();

    let mut dq = vec![0.0f32; t * q_dim];
    let mut dk = vec![0.0f32; t * kv_dim];
    let mut dv = vec![0.0f32; t * kv_dim];
    for row in 0..t {
        for h in 0..n_q {
            let kv_h = h / group;
            let qo = row * q_dim + h * head_dim;
            let dout_h = &dout[qo..qo + head_dim];
            let p_row = &probs_all[row * n_q + h];
            let mut dp = vec![0.0f32; row + 1];
            let mut sum_p_dp = 0.0f32;
            for s in 0..=row {
                let vo = s * kv_dim + kv_h * head_dim;
                dp[s] = zero_cpu::dot(dout_h, &v[vo..vo + head_dim]);
                sum_p_dp += p_row[s] * dp[s];
            }
            for s in 0..=row {
                let ds = p_row[s] * (dp[s] - sum_p_dp);
                let ko = s * kv_dim + kv_h * head_dim;
                for i in 0..head_dim {
                    dq[qo + i] += ds * scale * k[ko + i];
                    dk[ko + i] += ds * scale * q[qo + i];
                    dv[ko + i] += p_row[s] * dout_h[i];
                }
            }
        }
    }
    assert_close(&download(&dqb, t * q_dim), &dq, "attention bwd dq", 1e-3);
    assert_close(&download(&dkb, t * kv_dim), &dk, "attention bwd dk", 1e-3);
    assert_close(&download(&dvb, t * kv_dim), &dv, "attention bwd dv", 1e-3);
}

#[test]
fn kernels_row_ops_and_cross_entropy() {
    let Some(dev) = open_or_skip() else { return };

    // gather_rows / scatter_add_rows / scatter_add_weighted_rows / scale_rows.
    let (table_rows, cols) = (8usize, 5usize);
    let table = rand_vec(41, table_rows * cols);
    let ids_u = [3u32, 1, 3, 0, 7];
    let rows = ids_u.len();
    let ids: Vec<i32> = ids_u.iter().map(|&v| v as i32).collect();
    let idsb = dev.alloc_i32(&ids).unwrap();
    let tb = upload(&dev, &table);
    let outb = zeros(&dev, rows * cols);
    dev.gather_rows_f32(&tb, &idsb, &outb, rows, cols).unwrap();
    let mut want = vec![0.0f32; rows * cols];
    for (r, &id) in ids_u.iter().enumerate() {
        want[r * cols..(r + 1) * cols]
            .copy_from_slice(&table[id as usize * cols..(id as usize + 1) * cols]);
    }
    assert_close(&download(&outb, rows * cols), &want, "gather_rows", 1e-6);

    let src = rand_vec(42, rows * cols);
    let srcb = upload(&dev, &src);
    let dstb = zeros(&dev, table_rows * cols);
    dev.scatter_add_rows_f32(&dstb, &idsb, &srcb, rows, cols)
        .unwrap();
    let mut want_dst = vec![0.0f32; table_rows * cols];
    for (r, &id) in ids_u.iter().enumerate() {
        for j in 0..cols {
            want_dst[id as usize * cols + j] += src[r * cols + j];
        }
    }
    assert_close(
        &download(&dstb, table_rows * cols),
        &want_dst,
        "scatter_add_rows",
        1e-5,
    );

    let weights = rand_vec(43, rows);
    let wb = upload(&dev, &weights);
    let dst2 = zeros(&dev, table_rows * cols);
    dev.scatter_add_weighted_rows_f32(&dst2, &idsb, &wb, &srcb, rows, cols)
        .unwrap();
    let mut want_dst2 = vec![0.0f32; table_rows * cols];
    for (r, &id) in ids_u.iter().enumerate() {
        for j in 0..cols {
            want_dst2[id as usize * cols + j] += weights[r] * src[r * cols + j];
        }
    }
    assert_close(
        &download(&dst2, table_rows * cols),
        &want_dst2,
        "scatter_add_weighted_rows",
        1e-5,
    );

    let srows = rand_vec(44, rows * cols);
    let srowsb = upload(&dev, &srows);
    dev.scale_rows_f32(&srowsb, &wb, rows, cols).unwrap();
    let want_scaled: Vec<f32> = (0..rows * cols)
        .map(|i| srows[i] * weights[i / cols])
        .collect();
    assert_close(
        &download(&srowsb, rows * cols),
        &want_scaled,
        "scale_rows",
        1e-6,
    );

    // row_dot
    let a = rand_vec(45, rows * cols);
    let b = rand_vec(46, rows * cols);
    let (ab, bb) = (upload(&dev, &a), upload(&dev, &b));
    let dotsb = zeros(&dev, rows);
    dev.row_dot_f32(&ab, &bb, &dotsb, rows, cols).unwrap();
    let want_dots: Vec<f32> = (0..rows)
        .map(|r| zero_cpu::dot(&a[r * cols..(r + 1) * cols], &b[r * cols..(r + 1) * cols]))
        .collect();
    assert_close(&download(&dotsb, rows), &want_dots, "row_dot", 1e-4);

    // row_broadcast_add / row_sum_add on a [3, cols] table
    let table3 = rand_vec(47, 3 * cols);
    let table3b = upload(&dev, &table3);
    let xb = upload(&dev, &rand_vec(48, rows * cols));
    let x = download(&xb, rows * cols);
    let outb = zeros(&dev, rows * cols);
    dev.row_broadcast_add_f32(&xb, &table3b, &outb, 2, rows, cols)
        .unwrap();
    let want_bc: Vec<f32> = (0..rows * cols)
        .map(|i| x[i] + table3[2 * cols + (i % cols)])
        .collect();
    assert_close(
        &download(&outb, rows * cols),
        &want_bc,
        "row_broadcast_add",
        1e-6,
    );

    let dy = rand_vec(49, rows * cols);
    let dyb = upload(&dev, &dy);
    let dwb = upload(&dev, &vec![1.0f32; 3 * cols]);
    dev.row_sum_add_f32(&dyb, &dwb, 1, rows, cols).unwrap();
    let mut want_rsum = vec![1.0f32; 3 * cols];
    for r in 0..rows {
        for j in 0..cols {
            want_rsum[cols + j] += dy[r * cols + j];
        }
    }
    assert_close(&download(&dwb, 3 * cols), &want_rsum, "row_sum_add", 1e-5);

    // cross entropy fwd/bwd
    let (t, v) = (6usize, 37usize);
    let logits = rand_vec(50, t * v);
    let targets_u: Vec<u32> = (0..t).map(|i| ((i * 11 + 3) % v) as u32).collect();
    let targets: Vec<i32> = targets_u.iter().map(|&x| x as i32).collect();
    let lb = upload(&dev, &logits);
    let tb = dev.alloc_i32(&targets).unwrap();
    let losses = zeros(&dev, t);
    dev.cross_entropy_fwd_f32(&lb, &tb, &losses, t, v).unwrap();
    let loss_host = download(&losses, t);
    for r in 0..t {
        let row = &logits[r * v..(r + 1) * v];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
        let stable = lse - row[targets_u[r] as usize];
        assert!(
            (loss_host[r] - stable).abs() < 1e-4,
            "ce row {r}: {} vs {stable}",
            loss_host[r]
        );
    }

    let gs = 0.7f32;
    let dlogitsb = zeros(&dev, t * v);
    dev.cross_entropy_bwd_f32(&lb, &tb, &dlogitsb, t, v, gs)
        .unwrap();
    let got_dl = download(&dlogitsb, t * v);
    let mut want_dl = vec![0.0f32; t * v];
    for r in 0..t {
        let p = softmax_host(&logits[r * v..(r + 1) * v]);
        for j in 0..v {
            let mut d = p[j];
            if j == targets_u[r] as usize {
                d -= 1.0;
            }
            want_dl[r * v + j] = gs * d / t as f32;
        }
    }
    assert_close(&got_dl, &want_dl, "cross_entropy_bwd", 1e-4);
}
