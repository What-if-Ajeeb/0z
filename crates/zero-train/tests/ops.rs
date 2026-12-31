use zero_train::autograd::Tape;

fn finite_diff<F>(name: &str, dims: &[(usize, usize)], leaf_init: &[Vec<f32>], mut f: F)
where
    F: FnMut(&mut Tape, &[usize]) -> (Vec<usize>, usize),
{
    let mut tape = Tape::new();
    let mut ids = Vec::new();
    for (i, &(r, c)) in dims.iter().enumerate() {
        ids.push(tape.leaf(r, c, leaf_init[i].clone()));
    }
    let (out_ids, n_out) = f(&mut tape, &ids);
    let mut root = out_ids[0];
    for &o in &out_ids[1..] {
        root = tape.add(root, o);
    }
    let _ = n_out;
    tape.backward(root);
    let analytic: Vec<Vec<f32>> = ids.iter().map(|&id| tape.grad(id).to_vec()).collect();

    let eps = 1e-3f32;
    let mut worst = 0.0f32;
    let mut checked = 0usize;
    for li in 0..dims.len() {
        for j in 0..leaf_init[li].len() {
            let mut eval = |delta: f32| -> f32 {
                let mut tape = Tape::new();
                let mut ids = Vec::new();
                for (i, &(r, c)) in dims.iter().enumerate() {
                    let mut d = leaf_init[i].clone();
                    if i == li {
                        d[j] += delta;
                    }
                    ids.push(tape.leaf(r, c, d));
                }
                let (out_ids, _) = f(&mut tape, &ids);
                let mut s = 0.0f32;
                for o in out_ids {
                    s += tape.data(o).iter().sum::<f32>();
                }
                s
            };
            let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
            let got = analytic[li][j];
            let diff = (num - got).abs();
            let scale = 1.0f32.max(num.abs()).max(got.abs());
            if diff / scale > worst {
                worst = diff / scale;
            }
            assert!(
                diff <= 2e-2 * scale,
                "{name}: leaf {li}[{j}] numeric={num:.6} analytic={got:.6}"
            );
            checked += 1;
        }
    }
    eprintln!("{name}: {checked} ok worst={worst:.3e}");
}

fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = zero_core::Rng::new(seed);
    (0..n)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

#[test]
fn gradcheck_expert() {
    let (d, ff) = (4usize, 2usize);
    let x = rand_vec(d, 21, 0.5);
    let g = rand_vec(d * ff, 22, 0.5);
    let u = rand_vec(d * ff, 23, 0.5);
    let dn = rand_vec(ff * d, 24, 0.5);
    let dy = rand_vec(d, 25, 1.0);
    let mut dx = vec![0.0; d];
    let mut dg = vec![0.0; d * ff];
    let mut du = vec![0.0; d * ff];
    let mut ddn = vec![0.0; ff * d];
    zero_train::autograd::expert_backward(
        &x, &dy, d, ff, &g, &u, &dn, &mut dx, &mut dg, &mut du, &mut ddn,
    );
    let eps = 1e-3f32;
    let check = |name: &str, base: &[f32], grad: &[f32], which: usize| {
        for j in 0..base.len() {
            let eval = |delta: f32| {
                let mut x = x.clone();
                let mut g = g.clone();
                let mut u = u.clone();
                let mut dn = dn.clone();
                match which {
                    0 => x[j] += delta,
                    1 => g[j] += delta,
                    2 => u[j] += delta,
                    _ => dn[j] += delta,
                }
                let out = zero_train::autograd::expert_out(&x, d, ff, &g, &u, &dn);
                out.iter().zip(&dy).map(|(a, b)| a * b).sum::<f32>()
            };
            let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
            let got = grad[j];
            assert!(
                (num - got).abs() <= 2e-2 * 1.0f32.max(num.abs()).max(got.abs()),
                "{name}[{j}] num={num:.6} got={got:.6}"
            );
        }
    };
    check("dx", &x, &dx, 0);
    check("dg", &g, &dg, 1);
    check("du", &u, &du, 2);
    check("ddn", &dn, &ddn, 3);
}

#[test]
fn gradcheck_ops() {
    // add + scale
    finite_diff(
        "add_scale",
        &[(3, 4), (3, 4)],
        &[rand_vec(12, 1, 1.0), rand_vec(12, 2, 1.0)],
        |t, ids| {
            let a = t.add(ids[0], ids[1]);
            let b = t.scale(a, 0.7);
            (vec![b], 0)
        },
    );
    finite_diff(
        "row_broadcast_add",
        &[(3, 4), (2, 4)],
        &[rand_vec(12, 1, 1.0), rand_vec(8, 2, 1.0)],
        |t, ids| {
            let a = t.row_broadcast_add(ids[0], ids[1], 1);
            (vec![a], 0)
        },
    );
    finite_diff(
        "matmul",
        &[(3, 4), (4, 2)],
        &[rand_vec(12, 1, 1.0), rand_vec(8, 2, 1.0)],
        |t, ids| (vec![t.matmul(ids[0], ids[1])], 0),
    );
    finite_diff(
        "matmul_t",
        &[(3, 4), (2, 4)],
        &[rand_vec(12, 1, 1.0), rand_vec(8, 2, 1.0)],
        |t, ids| (vec![t.matmul_t(ids[0], ids[1])], 0),
    );
    finite_diff(
        "rmsnorm",
        &[(3, 4), (1, 4)],
        &[rand_vec(12, 1, 1.0), rand_vec(4, 2, 1.0)],
        |t, ids| (vec![t.rmsnorm(ids[0], ids[1], 1e-5)], 0),
    );
    finite_diff("rope", &[(3, 8)], &[rand_vec(24, 1, 1.0)], |t, ids| {
        (vec![t.rope(ids[0], vec![0, 1, 2], 2, 4, 10000.0)], 0)
    });
    finite_diff(
        "swiglu",
        &[(3, 4), (3, 4)],
        &[rand_vec(12, 1, 1.0), rand_vec(12, 2, 1.0)],
        |t, ids| (vec![t.swiglu(ids[0], ids[1])], 0),
    );
    // attention: q [3, 8], k [3, 4], v [3, 4], 2 q heads, 1 kv head, dim 4
    finite_diff(
        "attention",
        &[(3, 8), (3, 4), (3, 4)],
        &[
            rand_vec(24, 1, 1.0),
            rand_vec(12, 2, 1.0),
            rand_vec(12, 3, 1.0),
        ],
        |t, ids| (vec![t.attention(ids[0], ids[1], ids[2], 2, 1, 4)], 0),
    );
    finite_diff("embedding", &[(5, 4)], &[rand_vec(20, 1, 1.0)], |t, ids| {
        (vec![t.embedding(ids[0], &[1, 3, 1])], 0)
    });
    finite_diff(
        "cross_entropy",
        &[(3, 5)],
        &[rand_vec(15, 1, 1.0)],
        |t, ids| (vec![t.cross_entropy(ids[0], &[1, 4, 0])], 0),
    );
    finite_diff(
        "cross_entropy_masked",
        &[(3, 5)],
        &[rand_vec(15, 1, 1.0)],
        |t, ids| {
            (
                vec![t.cross_entropy_masked(ids[0], &[1, 4, 0], Some(&[0.0, 1.0, 0.5]))],
                0,
            )
        },
    );
    // MoE: x [3, 4], router [4, 3], shared 1 expert, routed 3 experts, ff=2, top_k=2
    let d = 4;
    let ff = 2;
    let ex = |n: usize| d * ff * 2 + ff * d + n;
    let mut dims = vec![(3, d), (d, 3)];
    for _ in 0..4 {
        dims.push((d, ff));
        dims.push((d, ff));
        dims.push((ff, d));
    }
    let mut init = vec![rand_vec(3 * d, 1, 0.5), rand_vec(d * 3, 7, 5.0)];
    for e in 0..4 {
        init.push(rand_vec(d * ff, 10 + e as u64 * 3, 0.5));
        init.push(rand_vec(d * ff, 11 + e as u64 * 3, 0.5));
        init.push(rand_vec(ff * d, 12 + e as u64 * 3, 0.5));
    }
    let _ = ex;
    for t in 0..3 {
        let mut lg = [0.0f32; 3];
        for e in 0..3 {
            for i in 0..d {
                lg[e] += init[0][t * d + i] * init[1][i * 3 + e];
            }
        }
        eprintln!("token {t} router logits {lg:?}");
    }
    finite_diff("moe", &dims, &init, |t, ids| {
        let shared = vec![(ids[2], ids[3], ids[4])];
        let routed = vec![
            (ids[5], ids[6], ids[7]),
            (ids[8], ids[9], ids[10]),
            (ids[11], ids[12], ids[13]),
        ];
        let (out, _rloss) = t.moe(ids[0], ids[1], shared, routed, 2, 0.01, 0.001);
        (vec![out], 0)
    });
    finite_diff("router_loss", &dims, &init, |t, ids| {
        let shared = vec![(ids[2], ids[3], ids[4])];
        let routed = vec![
            (ids[5], ids[6], ids[7]),
            (ids[8], ids[9], ids[10]),
            (ids[11], ids[12], ids[13]),
        ];
        let (_out, rloss) = t.moe(ids[0], ids[1], shared, routed, 2, 0.01, 0.001);
        (vec![rloss], 0)
    });
}
