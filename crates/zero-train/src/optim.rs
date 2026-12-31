//! AdamW optimizer (decoupled weight decay) for flattened parameters.

const OPT_STATE_MAGIC: [u8; 8] = *b"0ZOPT\0\0\0";
const OPT_STATE_VERSION: u32 = 1;

/// Serialize optimizer moments + step counter into the `.opt` sidecar format.
/// Shared by the CPU `AdamW` and the GPU `DeviceTrainer`.
pub fn encode_optimizer_state(step_count: u64, m: &[Vec<f32>], v: &[Vec<f32>]) -> Vec<u8> {
    assert_eq!(m.len(), v.len(), "optimizer state m/v length mismatch");
    let mut out = Vec::new();
    out.extend_from_slice(&OPT_STATE_MAGIC);
    out.extend_from_slice(&OPT_STATE_VERSION.to_le_bytes());
    out.extend_from_slice(&step_count.to_le_bytes());
    out.extend_from_slice(&(m.len() as u32).to_le_bytes());
    for (mi, vi) in m.iter().zip(v.iter()) {
        assert_eq!(mi.len(), vi.len());
        out.extend_from_slice(&(mi.len() as u32).to_le_bytes());
        for &x in mi {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for &x in vi {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub type DecodedOptimizerState = (u64, Vec<Vec<f32>>, Vec<Vec<f32>>);

/// Decode a `.opt` sidecar, validating tensor sizes against `expected_lens`.
pub fn decode_optimizer_state(
    bytes: &[u8],
    expected_lens: &[usize],
) -> Result<DecodedOptimizerState, String> {
    let mut off = 0usize;
    let take = |off: &mut usize, n: usize| -> Result<&[u8], String> {
        if *off + n > bytes.len() {
            return Err("optimizer state truncated".into());
        }
        let s = &bytes[*off..*off + n];
        *off += n;
        Ok(s)
    };
    let read_u32 = |off: &mut usize| -> Result<u32, String> {
        Ok(u32::from_le_bytes(take(off, 4)?.try_into().unwrap()))
    };
    let read_u64 = |off: &mut usize| -> Result<u64, String> {
        Ok(u64::from_le_bytes(take(off, 8)?.try_into().unwrap()))
    };
    if take(&mut off, 8)? != OPT_STATE_MAGIC {
        return Err("bad optimizer state magic".into());
    }
    let version = read_u32(&mut off)?;
    if version != OPT_STATE_VERSION {
        return Err(format!("unsupported optimizer state version {version}"));
    }
    let step_count = read_u64(&mut off)?;
    let n = read_u32(&mut off)? as usize;
    if n != expected_lens.len() {
        return Err(format!(
            "optimizer state has {n} tensors, model has {}",
            expected_lens.len()
        ));
    }
    let mut m = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for (i, &len) in expected_lens.iter().enumerate() {
        let got = read_u32(&mut off)? as usize;
        if got != len {
            return Err(format!(
                "optimizer state tensor {i} has {got} params, model has {len}"
            ));
        }
        let mut mi = Vec::with_capacity(len);
        for _ in 0..len {
            mi.push(f32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()));
        }
        let mut vi = Vec::with_capacity(len);
        for _ in 0..len {
            vi.push(f32::from_le_bytes(take(&mut off, 4)?.try_into().unwrap()));
        }
        m.push(mi);
        v.push(vi);
    }
    if off != bytes.len() {
        return Err("trailing bytes in optimizer state".into());
    }
    Ok((step_count, m, v))
}

#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        AdamWConfig {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            grad_clip: 1.0,
        }
    }
}

#[derive(Debug)]
pub struct AdamW {
    pub cfg: AdamWConfig,
    pub step_count: u64,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(cfg: AdamWConfig) -> Self {
        AdamW {
            cfg,
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// Global L2 norm of all gradients.
    pub fn global_grad_norm(grads: &[Vec<f32>]) -> f32 {
        let sum_sq: f64 = grads
            .iter()
            .flat_map(|g| g.iter())
            .map(|&x| (x as f64) * (x as f64))
            .sum();
        sum_sq.sqrt() as f32
    }

    /// Serialize AdamW moments and step counter into a self-contained byte
    /// stream for checkpoint resume (stored as a `.opt` sidecar next to `.0z`).
    pub fn state_bytes(&self) -> Vec<u8> {
        encode_optimizer_state(self.step_count, &self.m, &self.v)
    }

    /// Restore moments and step counter from [`state_bytes`]. The tensor sizes
    /// must match `expected_lens` (from the model weights being resumed).
    pub fn load_state_bytes(
        &mut self,
        bytes: &[u8],
        expected_lens: &[usize],
    ) -> Result<(), String> {
        let (step_count, m, v) = decode_optimizer_state(bytes, expected_lens)?;
        self.m = m;
        self.v = v;
        self.step_count = step_count;
        Ok(())
    }

    /// One optimizer step. Returns the global grad norm before clipping.
    pub fn step(&mut self, params: &mut [Vec<f32>], grads: &[Vec<f32>]) -> f32 {
        assert_eq!(params.len(), grads.len());
        let grad_norm = Self::global_grad_norm(grads);
        let clip = self.cfg.grad_clip;
        let scale = if clip > 0.0 && grad_norm > clip {
            clip / (grad_norm + 1e-12)
        } else {
            1.0
        };

        if self.m.is_empty() {
            self.m = params.iter().map(|p| vec![0.0f32; p.len()]).collect();
            self.v = params.iter().map(|p| vec![0.0f32; p.len()]).collect();
        }
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - self.cfg.beta1.powi(t);
        let bc2 = 1.0 - self.cfg.beta2.powi(t);
        let lr = self.cfg.lr;

        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            assert_eq!(p.len(), g.len());
            let m = &mut self.m[i];
            let v = &mut self.v[i];
            for j in 0..p.len() {
                let gj = g[j] * scale;
                m[j] = self.cfg.beta1 * m[j] + (1.0 - self.cfg.beta1) * gj;
                v[j] = self.cfg.beta2 * v[j] + (1.0 - self.cfg.beta2) * gj * gj;
                let mhat = m[j] / bc1;
                let vhat = v[j] / bc2;
                p[j] -= lr * (mhat / (vhat.sqrt() + self.cfg.eps) + self.cfg.weight_decay * p[j]);
            }
        }
        grad_norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizer_state_roundtrip_restores_moments_and_step() {
        let cfg = AdamWConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(cfg.clone());
        let mut p1 = vec![vec![1.0, 2.0], vec![0.5]];
        let g1 = vec![vec![0.1, -0.2], vec![0.3]];
        opt.step(&mut p1, &g1);
        assert_eq!(opt.step_count, 1);

        let bytes = opt.state_bytes();
        let mut restored = AdamW::new(cfg);
        restored.load_state_bytes(&bytes, &[2, 1]).unwrap();
        assert_eq!(restored.step_count, 1);

        let mut p2 = p1.clone();
        let g2 = vec![vec![-0.05, 0.15], vec![0.2]];
        opt.step(&mut p1, &g2);
        restored.step(&mut p2, &g2);
        assert_eq!(opt.step_count, 2);
        assert_eq!(restored.step_count, 2);
        for (v1, v2) in p1.iter().zip(p2.iter()) {
            for (a, b) in v1.iter().zip(v2.iter()) {
                assert!((a - b).abs() < 1e-7);
            }
        }
        assert!(restored.load_state_bytes(&bytes, &[2, 2]).is_err());
    }
}
