//! AdamW optimizer (decoupled weight decay) for flattened parameters.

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
        AdamWConfig { lr: 3e-4, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, grad_clip: 1.0 }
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
        AdamW { cfg, step_count: 0, m: Vec::new(), v: Vec::new() }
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

    /// One optimizer step. Returns the global grad norm before clipping.
    pub fn step(&mut self, params: &mut [Vec<f32>], grads: &[Vec<f32>]) -> f32 {
        assert_eq!(params.len(), grads.len());
        let grad_norm = Self::global_grad_norm(grads);
        let clip = self.cfg.grad_clip;
        let scale = if clip > 0.0 && grad_norm > clip { clip / (grad_norm + 1e-12) } else { 1.0 };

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
