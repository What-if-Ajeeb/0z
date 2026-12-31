use super::*;
use zero_core::Rng;

fn rand_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())),
            "{what}[{i}]: got {x}, want {y}"
        );
    }
}

#[test]
fn gemm_all_transpose_combinations() {
    let be = CpuBackend;
    let (m, k, n) = (3usize, 4usize, 5usize);
    let a = rand_vec(1, m * k);
    let b = rand_vec(2, k * n);
    for &ta in &[false, true] {
        for &tb in &[false, true] {
            // Build stored forms that represent logical A [m,k], B [k,n].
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
            let mut out = be.alloc_zeros(m * n).unwrap();
            be.gemm(
                &be.upload(&stored_a).unwrap(),
                &be.upload(&stored_b).unwrap(),
                &mut out,
                m,
                k,
                n,
                ta,
                tb,
                false,
            )
            .unwrap();
            let mut expected = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    for p in 0..k {
                        expected[i * n + j] += a[i * k + p] * b[p * n + j];
                    }
                }
            }
            close(&out.data, &expected, 1e-5, "gemm");
        }
    }
}

#[test]
fn rmsnorm_backward_matches_finite_difference() {
    let be = CpuBackend;
    let (rows, cols) = (3usize, 8usize);
    let x = rand_vec(3, rows * cols);
    let w = rand_vec(4, cols);
    let dy = rand_vec(5, rows * cols);
    let xb = be.upload(&x).unwrap();
    let wb = be.upload(&w).unwrap();
    let dyb = be.upload(&dy).unwrap();
    let mut dx = be.alloc_zeros(rows * cols).unwrap();
    let mut dw = be.alloc_zeros(cols).unwrap();
    be.rmsnorm_bwd(&xb, &wb, &dyb, &mut dx, &mut dw, rows, cols, 1e-5)
        .unwrap();

    let eps = 1e-3f32;
    for which_w in [false, true] {
        let base: &[f32] = if which_w { &w } else { &x };
        let grad: &[f32] = if which_w { &dw.data } else { &dx.data };
        for idx in 0..base.len() {
            let mut plus = base.to_vec();
            plus[idx] += eps;
            let mut minus = base.to_vec();
            minus[idx] -= eps;
            let loss = |xv: &[f32], wv: &[f32]| -> f32 {
                let mut y = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let xr = &xv[r * cols..(r + 1) * cols];
                    let ms: f32 = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                    let inv = 1.0 / (ms + 1e-5).sqrt();
                    for j in 0..cols {
                        y[r * cols + j] = xr[j] * inv * wv[j];
                    }
                }
                y.iter().zip(&dy).map(|(a, b)| a * b).sum()
            };
            let (lp, lm) = if which_w {
                (loss(&x, &plus), loss(&x, &minus))
            } else {
                (loss(&plus, &w), loss(&minus, &w))
            };
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - grad[idx]).abs() <= 1e-3 * (1.0 + num.abs()),
                "which_w={which_w} idx={idx}: numeric {num}, analytic {}",
                grad[idx]
            );
        }
    }
}

#[test]
fn swiglu_rope_and_attention_backward_finite_difference() {
    let be = CpuBackend;
    let n = 12usize;
    let gate = rand_vec(6, n);
    let up = rand_vec(7, n);
    let dout = rand_vec(8, n);
    let (gb, ub, db) = (
        be.upload(&gate).unwrap(),
        be.upload(&up).unwrap(),
        be.upload(&dout).unwrap(),
    );
    let mut dgate = be.alloc_zeros(n).unwrap();
    let mut dup = be.alloc_zeros(n).unwrap();
    be.swiglu_bwd(&gb, &ub, &db, &mut dgate, &mut dup, n)
        .unwrap();
    let eps = 1e-3f32;
    for i in 0..n {
        let mut plus = gate.clone();
        let mut minus = gate.clone();
        plus[i] += eps;
        minus[i] -= eps;
        let f = |gv: &[f32]| -> f32 {
            let mut s = 0.0f32;
            for j in 0..n {
                let x = gv[j];
                let y = x / (1.0 + (-x).exp()) * up[j];
                s += y * dout[j];
            }
            s
        };
        let num = (f(&plus) - f(&minus)) / (2.0 * eps);
        assert!(
            (num - dgate.data[i]).abs() < 2e-3,
            "swiglu dgate[{i}]: num {num}, ana {}",
            dgate.data[i]
        );
    }

    // RoPE forward/backward adjoint test: <dy, rope(x)> == <rope_bwd(dy), x>.
    let heads = 2usize;
    let hd = 4usize;
    let rows = 3usize;
    let x = rand_vec(9, rows * heads * hd);
    let dy = rand_vec(10, rows * heads * hd);
    let xb = be.upload(&x).unwrap();
    let mut y = be.alloc_zeros(x.len()).unwrap();
    be.rope_fwd(&xb, &mut y, rows, heads, hd, 0, 10000.0)
        .unwrap();
    let mut dx = be.alloc_zeros(x.len()).unwrap();
    be.rope_bwd(
        &be.upload(&dy).unwrap(),
        &mut dx,
        rows,
        heads,
        hd,
        0,
        10000.0,
    )
    .unwrap();
    let lhs: f32 = dy.iter().zip(&y.data).map(|(a, b)| a * b).sum();
    let rhs: f32 = dx.data.iter().zip(&x).map(|(a, b)| a * b).sum();
    assert!((lhs - rhs).abs() < 1e-4, "rope adjoint: {lhs} vs {rhs}");

    // Attention: adjoint test for q, k, v.
    let t = 4usize;
    let nq = 4usize;
    let nkv = 2usize;
    let hd = 4usize;
    let q = rand_vec(11, t * nq * hd);
    let k = rand_vec(12, t * nkv * hd);
    let v = rand_vec(13, t * nkv * hd);
    let dout = rand_vec(14, t * nq * hd);
    let (qb, kb, vb, db) = (
        be.upload(&q).unwrap(),
        be.upload(&k).unwrap(),
        be.upload(&v).unwrap(),
        be.upload(&dout).unwrap(),
    );
    let mut out = be.alloc_zeros(t * nq * hd).unwrap();
    be.attention_fwd(&qb, &kb, &vb, &mut out, t, nq, nkv, hd)
        .unwrap();
    let mut dq = be.alloc_zeros(t * nq * hd).unwrap();
    let mut dk = be.alloc_zeros(t * nkv * hd).unwrap();
    let mut dv = be.alloc_zeros(t * nkv * hd).unwrap();
    be.attention_bwd(
        &qb, &kb, &vb, &out, &db, &mut dq, &mut dk, &mut dv, t, nq, nkv, hd,
    )
    .unwrap();
    // Directional finite difference (attention is not linear in q/k, so
    // the plain <dout, out> == <dx, x> identity does not apply).
    let dot_f = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let dir_q = rand_vec(15, q.len());
    let dir_k = rand_vec(16, k.len());
    let dir_v = rand_vec(17, v.len());
    let analytic = dot_f(&dq.data, &dir_q) + dot_f(&dk.data, &dir_k) + dot_f(&dv.data, &dir_v);
    let eps = 1e-3f32;
    let loss_at = |sgn: f32| -> f32 {
        let qv: Vec<f32> = q
            .iter()
            .zip(&dir_q)
            .map(|(x, d)| x + sgn * eps * d)
            .collect();
        let kv: Vec<f32> = k
            .iter()
            .zip(&dir_k)
            .map(|(x, d)| x + sgn * eps * d)
            .collect();
        let vv: Vec<f32> = v
            .iter()
            .zip(&dir_v)
            .map(|(x, d)| x + sgn * eps * d)
            .collect();
        let mut o = be.alloc_zeros(t * nq * hd).unwrap();
        be.attention_fwd(
            &be.upload(&qv).unwrap(),
            &be.upload(&kv).unwrap(),
            &be.upload(&vv).unwrap(),
            &mut o,
            t,
            nq,
            nkv,
            hd,
        )
        .unwrap();
        dot_f(&dout, &o.data)
    };
    let numeric = (loss_at(1.0) - loss_at(-1.0)) / (2.0 * eps);
    assert!(
        (analytic - numeric).abs() < 2e-3,
        "attention directional derivative: analytic {analytic}, numeric {numeric}"
    );
}
