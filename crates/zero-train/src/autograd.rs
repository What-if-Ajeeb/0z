//! Tape-based reverse-mode autograd for the 0z training graph (fp32 CPU).
//!
//! Every tensor is a row-major 2D matrix `[rows, cols]` (vectors are `[1, n]`).
//! Nodes are appended in topological order, so backward is a reverse scan.

use zero_cpu::{dot, matmul as matmul_vec, softmax, swiglu};

pub type Id = usize;

#[derive(Debug, Clone)]
pub struct MoeCache {
    pub x: Id,
    pub router_w: Id,
    pub shared: Vec<(Id, Id, Id)>,
    pub routed: Vec<(Id, Id, Id)>,
    pub r: usize,
    pub d: usize,
    pub ff: usize,
    pub top_k: usize,
    /// per token: (expert index, routing weight)
    pub selected: Vec<Vec<(usize, f32)>>,
    /// per token: routed expert outputs (same order as `selected`)
    pub outs: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone)]
pub struct RouterLossCache {
    pub x: Id,
    pub w: Id,
    pub r: usize,
    pub e: usize,
    pub probs: Vec<f32>,
    pub counts: Vec<f32>,
    pub lse: Vec<f32>,
    pub top_k_sum: f32,
    pub alpha_lb: f32,
    pub alpha_z: f32,
}

#[derive(Debug, Clone)]
pub enum Op {
    Leaf,
    Add(Id, Id),
    /// `A [R, C] + table[row]` broadcast over rows.
    RowBroadcastAdd {
        a: Id,
        table: Id,
        row: usize,
    },
    Scale(Id, f32),
    /// `A [R, K] @ B [K, N]`
    MatMul(Id, Id),
    /// `A [R, K] @ W^T` where `W [N, K]` -> `[R, N]`
    MatMulT(Id, Id),
    RmsNorm {
        x: Id,
        w: Id,
        eps: f32,
    },
    Rope {
        x: Id,
        pos: Vec<usize>,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
    },
    SwiGLU(Id, Id),
    Attention {
        q: Id,
        k: Id,
        v: Id,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    },
    Embedding {
        w: Id,
        ids: Vec<u32>,
    },
    Moe(MoeCache),
    RouterLoss(RouterLossCache),
    CrossEntropy {
        logits: Id,
        targets: Vec<u32>,
        mask: Vec<f32>,
    },
}

#[derive(Clone)]
pub struct Node {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
    pub op: Op,
}

pub struct Tape {
    pub nodes: Vec<Node>,
}

fn matmul_2d(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    for r in 0..m {
        matmul_vec(
            &a[r * k..(r + 1) * k],
            b,
            k,
            n,
            &mut out[r * n..(r + 1) * n],
        );
    }
}

/// `dA = dY @ B^T` (dY [R,N], B [K,N] -> dA [R,K]), accumulate into `da`.
fn matmul_bwd_a(dy: &[f32], b: &[f32], m: usize, k: usize, n: usize, da: &mut [f32]) {
    for r in 0..m {
        let dy_row = &dy[r * n..(r + 1) * n];
        for p in 0..k {
            da[r * k + p] += dot(dy_row, &b[p * n..(p + 1) * n]);
        }
    }
}

/// `dB += A^T @ dY` (A [R,K], dY [R,N] -> dB [K,N]).
fn matmul_bwd_b(a: &[f32], dy: &[f32], m: usize, k: usize, n: usize, db: &mut [f32]) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let dy_row = &dy[r * n..(r + 1) * n];
        for p in 0..k {
            let ap = a_row[p];
            if ap == 0.0 {
                continue;
            }
            for j in 0..n {
                db[p * n + j] += ap * dy_row[j];
            }
        }
    }
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(k.min(logits.len()));
    idx
}

/// Forward of one SwiGLU expert.
pub fn expert_out(x: &[f32], d: usize, ff: usize, g: &[f32], u: &[f32], dn: &[f32]) -> Vec<f32> {
    let mut gate = vec![0.0f32; ff];
    let mut up = vec![0.0f32; ff];
    let mut h = vec![0.0f32; ff];
    matmul_vec(x, g, d, ff, &mut gate);
    matmul_vec(x, u, d, ff, &mut up);
    swiglu(&gate, &up, &mut h);
    let mut out = vec![0.0f32; d];
    matmul_vec(&h, dn, ff, d, &mut out);
    out
}

/// Backward of one SwiGLU expert; accumulates into `dx`, `dg`, `du`, `ddn`.
#[allow(clippy::too_many_arguments)]
pub fn expert_backward(
    x: &[f32],
    dy: &[f32],
    d: usize,
    ff: usize,
    g: &[f32],
    u: &[f32],
    dn: &[f32],
    dx: &mut [f32],
    dg: &mut [f32],
    du: &mut [f32],
    ddn: &mut [f32],
) {
    let mut gate = vec![0.0f32; ff];
    let mut up = vec![0.0f32; ff];
    let mut h = vec![0.0f32; ff];
    matmul_vec(x, g, d, ff, &mut gate);
    matmul_vec(x, u, d, ff, &mut up);
    swiglu(&gate, &up, &mut h);

    // ddn += h^T @ dy
    for i in 0..ff {
        let hi = h[i];
        for j in 0..d {
            ddn[i * d + j] += hi * dy[j];
        }
    }
    // dh = dy @ dn^T
    let mut dh = vec![0.0f32; ff];
    for i in 0..ff {
        dh[i] = dot(&dn[i * d..(i + 1) * d], dy);
    }
    let mut dgate = vec![0.0f32; ff];
    let mut dup = vec![0.0f32; ff];
    for i in 0..ff {
        let sig = 1.0 / (1.0 + (-gate[i]).exp());
        let silu_g = gate[i] * sig;
        let dsilu = sig * (1.0 + gate[i] * (1.0 - sig));
        dgate[i] = dh[i] * up[i] * dsilu;
        dup[i] = dh[i] * silu_g;
    }
    for i in 0..d {
        for j in 0..ff {
            dg[i * ff + j] += x[i] * dgate[j];
            du[i * ff + j] += x[i] * dup[j];
        }
    }
    for j in 0..ff {
        let dgj = dgate[j];
        let duj = dup[j];
        for i in 0..d {
            dx[i] += dgj * g[i * ff + j] + duj * u[i * ff + j];
        }
    }
}

impl Tape {
    pub fn new() -> Self {
        Tape { nodes: Vec::new() }
    }

    pub fn data(&self, id: Id) -> &[f32] {
        &self.nodes[id].data
    }

    pub fn grad(&self, id: Id) -> &[f32] {
        &self.nodes[id].grad
    }

    fn push(
        &mut self,
        rows: usize,
        cols: usize,
        data: Vec<f32>,
        op: Op,
        requires_grad: bool,
    ) -> Id {
        debug_assert_eq!(rows * cols, data.len());
        let grad = if requires_grad {
            vec![0.0; data.len()]
        } else {
            Vec::new()
        };
        self.nodes.push(Node {
            rows,
            cols,
            data,
            grad,
            op,
        });
        self.nodes.len() - 1
    }

    pub fn leaf(&mut self, rows: usize, cols: usize, data: Vec<f32>) -> Id {
        self.push(rows, cols, data, Op::Leaf, true)
    }

    fn add_grad(&mut self, id: Id, g: &[f32]) {
        let node = &mut self.nodes[id];
        if node.op_is_leaf_or_requires_grad() {
            debug_assert_eq!(node.grad.len(), g.len());
            for (dst, src) in node.grad.iter_mut().zip(g.iter()) {
                *dst += *src;
            }
        }
    }

    pub fn add(&mut self, a: Id, b: Id) -> Id {
        let (na, nb) = (&self.nodes[a], &self.nodes[b]);
        assert_eq!(na.data.len(), nb.data.len());
        let data: Vec<f32> = na.data.iter().zip(&nb.data).map(|(x, y)| x + y).collect();
        self.push(na.rows, na.cols, data, Op::Add(a, b), true)
    }

    pub fn scale(&mut self, a: Id, s: f32) -> Id {
        let na = &self.nodes[a];
        let data: Vec<f32> = na.data.iter().map(|v| v * s).collect();
        self.push(na.rows, na.cols, data, Op::Scale(a, s), true)
    }

    pub fn row_broadcast_add(&mut self, a: Id, table: Id, row: usize) -> Id {
        let (na, nt) = (&self.nodes[a], &self.nodes[table]);
        let (r, c) = (na.rows, na.cols);
        assert_eq!(nt.cols, c);
        assert!(row < nt.rows);
        let tr = &nt.data[row * c..(row + 1) * c];
        let mut data = Vec::with_capacity(r * c);
        for i in 0..r {
            for j in 0..c {
                data.push(na.data[i * c + j] + tr[j]);
            }
        }
        self.push(r, c, data, Op::RowBroadcastAdd { a, table, row }, true)
    }

    pub fn matmul(&mut self, a: Id, b: Id) -> Id {
        let (na, nb) = (&self.nodes[a], &self.nodes[b]);
        assert_eq!(na.cols, nb.rows);
        let (m, k, n) = (na.rows, na.cols, nb.cols);
        let mut data = vec![0.0f32; m * n];
        matmul_2d(&na.data, &nb.data, m, k, n, &mut data);
        self.push(m, n, data, Op::MatMul(a, b), true)
    }

    pub fn matmul_t(&mut self, a: Id, w: Id) -> Id {
        let (na, nw) = (&self.nodes[a], &self.nodes[w]);
        assert_eq!(na.cols, nw.cols);
        let (m, k, n) = (na.rows, na.cols, nw.rows);
        // out[r, j] = dot(a[r], w[j])
        let mut data = vec![0.0f32; m * n];
        for r in 0..m {
            let ar = &na.data[r * k..(r + 1) * k];
            for j in 0..n {
                data[r * n + j] = dot(ar, &nw.data[j * k..(j + 1) * k]);
            }
        }
        self.push(m, n, data, Op::MatMulT(a, w), true)
    }

    pub fn rmsnorm(&mut self, x: Id, w: Id, eps: f32) -> Id {
        let (nx, nw) = (&self.nodes[x], &self.nodes[w]);
        let (r, c) = (nx.rows, nx.cols);
        assert_eq!(nw.data.len(), c);
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            zero_cpu::rmsnorm(
                &nx.data[i * c..(i + 1) * c],
                &nw.data,
                eps,
                &mut out[i * c..(i + 1) * c],
            );
        }
        self.push(r, c, out, Op::RmsNorm { x, w, eps }, true)
    }

    pub fn rope(
        &mut self,
        x: Id,
        pos: Vec<usize>,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Id {
        let nx = &self.nodes[x];
        let (r, c) = (nx.rows, nx.cols);
        assert_eq!(c, n_heads * head_dim);
        assert_eq!(pos.len(), r);
        let mut out = nx.data.clone();
        for i in 0..r {
            zero_cpu::rope(
                &mut out[i * c..(i + 1) * c],
                n_heads,
                head_dim,
                pos[i],
                theta,
            );
        }
        self.push(
            r,
            c,
            out,
            Op::Rope {
                x,
                pos,
                n_heads,
                head_dim,
                theta,
            },
            true,
        )
    }

    pub fn swiglu(&mut self, g: Id, u: Id) -> Id {
        let (ng, nu) = (&self.nodes[g], &self.nodes[u]);
        assert_eq!(ng.data.len(), nu.data.len());
        let mut out = vec![0.0f32; ng.data.len()];
        swiglu(&ng.data, &nu.data, &mut out);
        self.push(ng.rows, ng.cols, out, Op::SwiGLU(g, u), true)
    }

    pub fn attention(
        &mut self,
        q: Id,
        k: Id,
        v: Id,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Id {
        let (nq, nk, nv) = (&self.nodes[q], &self.nodes[k], &self.nodes[v]);
        let t = nq.rows;
        assert_eq!(nk.rows, t);
        assert_eq!(nv.rows, t);
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        assert_eq!(nq.cols, q_dim);
        assert_eq!(nk.cols, kv_dim);
        assert_eq!(nv.cols, kv_dim);
        let group = n_q / n_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; t * q_dim];
        for row in 0..t {
            for h in 0..n_q {
                let kv_h = h / group;
                let qh = &nq.data[row * q_dim + h * head_dim..row * q_dim + (h + 1) * head_dim];
                let mut scores = vec![0.0f32; row + 1];
                for s in 0..=row {
                    let kh =
                        &nk.data[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    scores[s] = dot(qh, kh) * scale;
                }
                softmax(&mut scores);
                let oh = &mut out[row * q_dim + h * head_dim..row * q_dim + (h + 1) * head_dim];
                for s in 0..=row {
                    let vh =
                        &nv.data[s * kv_dim + kv_h * head_dim..s * kv_dim + (kv_h + 1) * head_dim];
                    let p = scores[s];
                    for dd in 0..head_dim {
                        oh[dd] += p * vh[dd];
                    }
                }
            }
        }
        self.push(
            t,
            q_dim,
            out,
            Op::Attention {
                q,
                k,
                v,
                n_q,
                n_kv,
                head_dim,
            },
            true,
        )
    }

    pub fn embedding(&mut self, w: Id, ids: &[u32]) -> Id {
        let nw = &self.nodes[w];
        let d = nw.cols;
        let mut data = Vec::with_capacity(ids.len() * d);
        for &t in ids {
            let t = t as usize;
            data.extend_from_slice(&nw.data[t * d..(t + 1) * d]);
        }
        self.push(
            ids.len(),
            d,
            data,
            Op::Embedding {
                w,
                ids: ids.to_vec(),
            },
            true,
        )
    }

    pub fn cross_entropy(&mut self, logits: Id, targets: &[u32]) -> Id {
        self.cross_entropy_masked(logits, targets, None)
    }

    /// Cross-entropy with optional per-position weights. Positions with weight
    /// 0 (e.g. prompt tokens in instruction tuning) contribute neither loss nor
    /// gradient; the loss is normalized by the sum of weights.
    pub fn cross_entropy_masked(
        &mut self,
        logits: Id,
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> Id {
        let nl = &self.nodes[logits];
        let (t, v) = (nl.rows, nl.cols);
        assert_eq!(targets.len(), t);
        let weights: Vec<f32> = match mask {
            Some(m) => {
                assert_eq!(m.len(), t, "cross_entropy_masked: mask length mismatch");
                m.to_vec()
            }
            None => vec![1.0; t],
        };
        let denom: f32 = weights.iter().sum();
        let denom = if denom > 0.0 { denom } else { 1.0 };
        let mut loss = 0.0f32;
        for i in 0..t {
            if weights[i] == 0.0 {
                continue;
            }
            let row = &nl.data[i * v..(i + 1) * v];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
            let logp = (row[targets[i] as usize] - max) - sum.ln();
            loss -= weights[i] * logp / denom;
        }
        self.push(
            1,
            1,
            vec![loss],
            Op::CrossEntropy {
                logits,
                targets: targets.to_vec(),
                mask: weights,
            },
            true,
        )
    }

    /// MoE FFN block. Returns `(moe_output, router_loss)`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(
        &mut self,
        x: Id,
        router_w: Id,
        shared: Vec<(Id, Id, Id)>,
        routed: Vec<(Id, Id, Id)>,
        top_k: usize,
        alpha_lb: f32,
        alpha_z: f32,
    ) -> (Id, Id) {
        let nx = self.nodes[x].clone();
        let rw = self.nodes[router_w].clone();
        let (r, d) = (nx.rows, nx.cols);
        let n_exp = rw.cols;
        let ff = self.nodes[shared[0].0].cols;
        assert_eq!(rw.rows, d);

        // Router logits + softmax (all experts) for RouterLoss.
        let mut logits = vec![0.0f32; r * n_exp];
        for t in 0..r {
            matmul_vec(
                &nx.data[t * d..(t + 1) * d],
                &rw.data,
                d,
                n_exp,
                &mut logits[t * n_exp..(t + 1) * n_exp],
            );
        }
        let mut probs = logits.clone();
        for t in 0..r {
            softmax(&mut probs[t * n_exp..(t + 1) * n_exp]);
        }
        let mut counts = vec![0.0f32; n_exp];
        let mut selected: Vec<Vec<(usize, f32)>> = Vec::with_capacity(r);
        let mut lse = vec![0.0f32; r];
        for t in 0..r {
            let row = &logits[t * n_exp..(t + 1) * n_exp];
            // z-loss uses the log-sum-exp over ALL experts (standard router z-loss).
            let max_all = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum_all: f32 = row.iter().map(|x| (x - max_all).exp()).sum();
            lse[t] = max_all + sum_all.ln();
            let sel = top_k_indices(row, top_k);
            let mut sel_logits: Vec<f32> = sel.iter().map(|&e| row[e]).collect();
            softmax(&mut sel_logits);
            let mut list = Vec::with_capacity(sel.len());
            for (j, &e) in sel.iter().enumerate() {
                counts[e] += 1.0;
                list.push((e, sel_logits[j]));
            }
            selected.push(list);
        }

        // Router auxiliary loss: load-balance + z-loss.
        let t_f = r as f32;
        let denom = t_f * top_k as f32;
        let mut lb = 0.0f32;
        for e in 0..n_exp {
            let f_e = counts[e] / denom;
            let p_e: f32 = (0..r).map(|t| probs[t * n_exp + e]).sum::<f32>() / t_f;
            lb += f_e * p_e;
        }
        lb *= n_exp as f32;
        let z: f32 = lse.iter().map(|v| v * v).sum::<f32>() / t_f;
        let router_loss = alpha_lb * lb + alpha_z * z;

        // Expert computation.
        let mut out = vec![0.0f32; r * d];
        let mut outs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(r);
        for t in 0..r {
            let xrow = &nx.data[t * d..(t + 1) * d];
            let mut y = vec![0.0f32; d];
            for (g, u, dn) in &shared {
                let eo = expert_out(
                    xrow,
                    d,
                    ff,
                    &self.nodes[*g].data,
                    &self.nodes[*u].data,
                    &self.nodes[*dn].data,
                );
                for i in 0..d {
                    y[i] += eo[i];
                }
            }
            let mut tok_outs = Vec::with_capacity(selected[t].len());
            for &(e, w) in &selected[t] {
                let (g, u, dn) = routed[e];
                let eo = expert_out(
                    xrow,
                    d,
                    ff,
                    &self.nodes[g].data,
                    &self.nodes[u].data,
                    &self.nodes[dn].data,
                );
                for i in 0..d {
                    y[i] += w * eo[i];
                }
                tok_outs.push(eo);
            }
            out[t * d..(t + 1) * d].copy_from_slice(&y);
            outs.push(tok_outs);
        }

        let cache = MoeCache {
            x,
            router_w,
            shared,
            routed,
            r,
            d,
            ff,
            top_k,
            selected,
            outs,
        };
        let out_id = self.push(r, d, out, Op::Moe(cache), true);
        let rcache = RouterLossCache {
            x,
            w: router_w,
            r,
            e: n_exp,
            probs,
            counts,
            lse,
            top_k_sum: denom,
            alpha_lb,
            alpha_z,
        };
        let loss_id = self.push(1, 1, vec![router_loss], Op::RouterLoss(rcache), true);
        (out_id, loss_id)
    }

    /// Reverse-mode backward from `root` (root gradient seeded with 1.0).
    pub fn backward(&mut self, root: Id) {
        self.nodes[root].grad.fill(1.0);
        for id in (0..self.nodes.len()).rev() {
            let grad = std::mem::take(&mut self.nodes[id].grad);
            if grad.is_empty() {
                continue;
            }
            if grad.iter().all(|&g| g == 0.0) {
                self.nodes[id].grad = grad;
                continue;
            }
            self.backward_node(id, &grad);
            // Restore grad so callers can read leaf gradients afterwards.
            self.nodes[id].grad = grad;
        }
    }

    fn backward_node(&mut self, id: Id, g: &[f32]) {
        let op = self.nodes[id].op.clone();
        match op {
            Op::Leaf => {}
            Op::Add(a, b) => {
                self.add_grad(a, g);
                self.add_grad(b, g);
            }
            Op::RowBroadcastAdd { a, table, row } => {
                let (r, c) = (self.nodes[id].rows, self.nodes[id].cols);
                self.add_grad(a, g);
                let mut gt = vec![0.0f32; c];
                for i in 0..r {
                    for j in 0..c {
                        gt[j] += g[i * c + j];
                    }
                }
                let table_node = &mut self.nodes[table];
                let start = row * c;
                for j in 0..c {
                    table_node.grad[start + j] += gt[j];
                }
            }
            Op::Scale(a, s) => {
                let ga: Vec<f32> = g.iter().map(|v| v * s).collect();
                self.add_grad(a, &ga);
            }
            Op::MatMul(a, b) => {
                let (na, nb) = (self.nodes[a].clone(), self.nodes[b].clone());
                let (m, k, n) = (na.rows, na.cols, nb.cols);
                let mut da = vec![0.0f32; m * k];
                matmul_bwd_a(g, &nb.data, m, k, n, &mut da);
                let mut db = vec![0.0f32; k * n];
                matmul_bwd_b(&na.data, g, m, k, n, &mut db);
                self.add_grad(a, &da);
                self.add_grad(b, &db);
            }
            Op::MatMulT(a, w) => {
                // out [M,N] = A [M,K] @ W^T, W [N,K]
                let (na, nw) = (self.nodes[a].clone(), self.nodes[w].clone());
                let (m, k, n) = (na.rows, na.cols, nw.rows);
                let mut da = vec![0.0f32; m * k];
                // dA = dY @ W
                matmul_2d(g, &nw.data, m, n, k, &mut da);
                let mut dw = vec![0.0f32; n * k];
                // dW = dY^T @ A
                for r in 0..m {
                    let dy = &g[r * n..(r + 1) * n];
                    let ar = &na.data[r * k..(r + 1) * k];
                    for j in 0..n {
                        let dyj = dy[j];
                        if dyj == 0.0 {
                            continue;
                        }
                        for p in 0..k {
                            dw[j * k + p] += dyj * ar[p];
                        }
                    }
                }
                self.add_grad(a, &da);
                self.add_grad(w, &dw);
            }
            Op::RmsNorm { x, w, eps } => {
                let (nx, nw) = (self.nodes[x].clone(), self.nodes[w].clone());
                let (r, c) = (nx.rows, nx.cols);
                let mut dx = vec![0.0f32; r * c];
                let mut dw = vec![0.0f32; c];
                for i in 0..r {
                    let xr = &nx.data[i * c..(i + 1) * c];
                    let gr = &g[i * c..(i + 1) * c];
                    let mean_sq: f32 = xr.iter().map(|v| v * v).sum::<f32>() / c as f32;
                    let inv = 1.0 / (mean_sq + eps).sqrt();
                    // y = x * inv * w; compute dx and dw.
                    let mut dot_g_y = 0.0f32;
                    for j in 0..c {
                        let y = xr[j] * inv * nw.data[j];
                        dot_g_y += gr[j] * y;
                        dw[j] += gr[j] * xr[j] * inv;
                    }
                    let coeff = dot_g_y / (c as f32 * (mean_sq + eps));
                    for j in 0..c {
                        let ghat = gr[j] * nw.data[j];
                        dx[i * c + j] = ghat * inv - xr[j] * coeff;
                    }
                }
                self.add_grad(x, &dx);
                self.add_grad(w, &dw);
            }
            Op::Rope {
                x,
                pos,
                n_heads,
                head_dim,
                theta,
            } => {
                let nx = self.nodes[x].clone();
                let c = n_heads * head_dim;
                let half = head_dim / 2;
                let mut dx = vec![0.0f32; nx.rows * c];
                for (row, &p) in pos.iter().take(nx.rows).enumerate() {
                    for h in 0..n_heads {
                        let base = row * c + h * head_dim;
                        for i in 0..half {
                            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                            let (sin, cos) = (p as f32 * freq).sin_cos();
                            let g0 = g[base + i];
                            let g1 = g[base + half + i];
                            dx[base + i] = g0 * cos + g1 * sin;
                            dx[base + half + i] = -g0 * sin + g1 * cos;
                        }
                    }
                }
                self.add_grad(x, &dx);
            }
            Op::SwiGLU(gate, up) => {
                let (ng, nu) = (self.nodes[gate].clone(), self.nodes[up].clone());
                let mut dg = vec![0.0f32; ng.data.len()];
                let mut du = vec![0.0f32; nu.data.len()];
                for i in 0..ng.data.len() {
                    let x = ng.data[i];
                    let sig = 1.0 / (1.0 + (-x).exp());
                    let silu_x = x * sig;
                    let dsilu = sig * (1.0 + x * (1.0 - sig));
                    dg[i] = g[i] * nu.data[i] * dsilu;
                    du[i] = g[i] * silu_x;
                }
                self.add_grad(gate, &dg);
                self.add_grad(up, &du);
            }
            Op::Attention {
                q,
                k,
                v,
                n_q,
                n_kv,
                head_dim,
            } => {
                let (nq, nk, nv) = (
                    self.nodes[q].clone(),
                    self.nodes[k].clone(),
                    self.nodes[v].clone(),
                );
                let t = nq.rows;
                let q_dim = n_q * head_dim;
                let kv_dim = n_kv * head_dim;
                let group = n_q / n_kv;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let mut dq = vec![0.0f32; t * q_dim];
                let mut dk = vec![0.0f32; t * kv_dim];
                let mut dv = vec![0.0f32; t * kv_dim];
                for row in 0..t {
                    for h in 0..n_q {
                        let kv_h = h / group;
                        let qo = row * q_dim + h * head_dim;
                        let qh = &nq.data[qo..qo + head_dim];
                        let mut scores = vec![0.0f32; row + 1];
                        for (s, score) in scores.iter_mut().enumerate() {
                            let ko = s * kv_dim + kv_h * head_dim;
                            *score = dot(qh, &nk.data[ko..ko + head_dim]) * scale;
                        }
                        softmax(&mut scores);
                        let dout = &g[qo..qo + head_dim];
                        // dP_s = dot(dout, v_s); dscores = p * (dP - sum p*dP)
                        let mut dp = vec![0.0f32; row + 1];
                        let mut sum_p_dp = 0.0f32;
                        for s in 0..=row {
                            let vo = s * kv_dim + kv_h * head_dim;
                            dp[s] = dot(dout, &nv.data[vo..vo + head_dim]);
                            sum_p_dp += scores[s] * dp[s];
                        }
                        for s in 0..=row {
                            let p = scores[s];
                            let ds = p * (dp[s] - sum_p_dp);
                            let ko = s * kv_dim + kv_h * head_dim;
                            // dq += ds * k_s * scale
                            for dd in 0..head_dim {
                                dq[qo + dd] += ds * scale * nk.data[ko + dd];
                                dk[ko + dd] += ds * scale * qh[dd];
                                dv[ko + dd] += p * dout[dd];
                            }
                        }
                    }
                }
                self.add_grad(q, &dq);
                self.add_grad(k, &dk);
                self.add_grad(v, &dv);
            }
            Op::Embedding { w, ids } => {
                let d = self.nodes[w].cols;
                let mut dw = vec![0.0f32; self.nodes[w].data.len()];
                for (i, &t) in ids.iter().enumerate() {
                    let t = t as usize;
                    for j in 0..d {
                        dw[t * d + j] += g[i * d + j];
                    }
                }
                self.add_grad(w, &dw);
            }
            Op::CrossEntropy {
                logits,
                targets,
                mask,
            } => {
                let nl = self.nodes[logits].clone();
                let (t, v) = (nl.rows, nl.cols);
                let gs = g[0];
                let mut dlogits = vec![0.0f32; t * v];
                let denom: f32 = mask.iter().sum();
                let denom = if denom > 0.0 { denom } else { 1.0 };
                for i in 0..t {
                    if mask[i] == 0.0 {
                        continue;
                    }
                    let row = &nl.data[i * v..(i + 1) * v];
                    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for j in 0..v {
                        let p = exps[j] / sum;
                        let mut d = p;
                        if j == targets[i] as usize {
                            d -= 1.0;
                        }
                        dlogits[i * v + j] = gs * mask[i] * d / denom;
                    }
                }
                self.add_grad(logits, &dlogits);
            }
            Op::Moe(cache) => self.backward_moe(&cache, g),
            Op::RouterLoss(cache) => self.backward_router_loss(&cache, g[0]),
        }
    }

    fn backward_moe(&mut self, c: &MoeCache, g: &[f32]) {
        let (r, d, ff) = (c.r, c.d, c.ff);
        let n_shared = c.shared.len();
        let n_routed = c.routed.len();
        let n_exp = self.nodes[c.router_w].cols;

        let mut dx = vec![0.0f32; r * d];
        let mut drouter = vec![0.0f32; d * n_exp];
        let mut d_shared: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_shared)
            .map(|_| (vec![0.0; d * ff], vec![0.0; d * ff], vec![0.0; ff * d]))
            .collect();
        let mut d_routed: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_routed)
            .map(|_| (vec![0.0; d * ff], vec![0.0; d * ff], vec![0.0; ff * d]))
            .collect();

        for t in 0..r {
            let xrow = self.nodes[c.x].data[t * d..(t + 1) * d].to_vec();
            let dy = &g[t * d..(t + 1) * d];
            let sel = &c.selected[t];
            // Shared experts.
            for (s, (gid, uid, dnid)) in c.shared.iter().enumerate() {
                let (dg, du, ddn) = &mut d_shared[s];
                expert_backward(
                    &xrow,
                    dy,
                    d,
                    ff,
                    &self.nodes[*gid].data,
                    &self.nodes[*uid].data,
                    &self.nodes[*dnid].data,
                    &mut dx[t * d..(t + 1) * d],
                    dg,
                    du,
                    ddn,
                );
            }
            // Routed experts: d(weight) and expert grads.
            let mut dw = vec![0.0f32; sel.len()];
            for (j, &(e, w)) in sel.iter().enumerate() {
                dw[j] = dot(dy, &c.outs[t][j]);
                let wy: Vec<f32> = dy.iter().map(|v| v * w).collect();
                let (gid, uid, dnid) = c.routed[e];
                let (dg, du, ddn) = &mut d_routed[e];
                expert_backward(
                    &xrow,
                    &wy,
                    d,
                    ff,
                    &self.nodes[gid].data,
                    &self.nodes[uid].data,
                    &self.nodes[dnid].data,
                    &mut dx[t * d..(t + 1) * d],
                    dg,
                    du,
                    ddn,
                );
            }
            // Softmax backward over selected routing weights -> logits.
            let sum_w_dw: f32 = sel.iter().enumerate().map(|(j, &(_, w))| w * dw[j]).sum();
            for (j, &(e, w)) in sel.iter().enumerate() {
                let dlogit = w * (dw[j] - sum_w_dw);
                // dW_router += x^T dlogit; dx += dlogit * W_router[., e]
                for i in 0..d {
                    drouter[i * n_exp + e] += xrow[i] * dlogit;
                    dx[t * d + i] += dlogit * self.nodes[c.router_w].data[i * n_exp + e];
                }
            }
        }

        self.add_grad(c.x, &dx);
        self.add_grad(c.router_w, &drouter);
        for (s, &(gid, uid, dnid)) in c.shared.iter().enumerate() {
            let (dg, du, ddn) = &d_shared[s];
            self.add_grad(gid, dg);
            self.add_grad(uid, du);
            self.add_grad(dnid, ddn);
        }
        for (e, &(gid, uid, dnid)) in c.routed.iter().enumerate() {
            let (dg, du, ddn) = &d_routed[e];
            self.add_grad(gid, dg);
            self.add_grad(uid, du);
            self.add_grad(dnid, ddn);
        }
    }

    fn backward_router_loss(&mut self, c: &RouterLossCache, gs: f32) {
        let (r, e) = (c.r, c.e);
        let rw = self.nodes[c.w].clone();
        let xnode = self.nodes[c.x].clone();
        let mut dlogits = vec![0.0f32; r * e];
        for t in 0..r {
            // aux: dP[t,e] = alpha_lb * E * f_e / R
            let mut dp = vec![0.0f32; e];
            for j in 0..e {
                let f_j = c.counts[j] / c.top_k_sum;
                dp[j] = c.alpha_lb * e as f32 * f_j / r as f32;
            }
            let p_row = &c.probs[t * e..(t + 1) * e];
            let sum_p_dp: f32 = (0..e).map(|j| p_row[j] * dp[j]).sum();
            for j in 0..e {
                let mut dl = p_row[j] * (dp[j] - sum_p_dp);
                // z: alpha_z * (2/R) * lse_t * P[t,j]
                dl += c.alpha_z * (2.0 / r as f32) * c.lse[t] * p_row[j];
                dlogits[t * e + j] = gs * dl;
            }
        }
        // dW += x^T dlogits; dx += dlogits @ W^T
        let mut dw = vec![0.0f32; rw.data.len()];
        let mut dx = vec![0.0f32; r * xnode.cols];
        for t in 0..r {
            let dl = &dlogits[t * e..(t + 1) * e];
            let xrow = &xnode.data[t * xnode.cols..(t + 1) * xnode.cols];
            for i in 0..xnode.cols {
                for j in 0..e {
                    dw[i * e + j] += xrow[i] * dl[j];
                    dx[t * xnode.cols + i] += dl[j] * rw.data[i * e + j];
                }
            }
        }
        self.add_grad(c.x, &dx);
        self.add_grad(c.w, &dw);
    }
}

impl Node {
    fn op_is_leaf_or_requires_grad(&self) -> bool {
        self.grad.len() == self.data.len()
    }
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}
