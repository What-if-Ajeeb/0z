use zero_core::Rng;
use zero_cpu::softmax;

/// Sampling parameters. Defaults: greedy-ish chat sampling (temperature 0.8, top-k 40, top-p 0.9).
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    /// 0 disables top-k filtering.
    pub top_k: usize,
    /// 1.0 disables nucleus filtering.
    pub top_p: f32,
    /// 1.0 disables repetition penalty.
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig { temperature: 0.8, top_k: 40, top_p: 0.9, repetition_penalty: 1.0, seed: 42 }
    }
}

/// Sample one token id from `logits`.
///
/// `recent` contains recently seen token ids (prompt + generated) for the
/// repetition penalty.
pub fn sample(logits: &[f32], recent: &[u32], cfg: &SamplerConfig, rng: &mut Rng) -> u32 {
    assert!(!logits.is_empty());
    let mut scores = logits.to_vec();

    // Repetition penalty (Keskar et al.): divide positive logits, multiply negative ones.
    if cfg.repetition_penalty != 1.0 {
        for &t in recent {
            if let Some(v) = scores.get_mut(t as usize) {
                if *v > 0.0 {
                    *v /= cfg.repetition_penalty;
                } else {
                    *v *= cfg.repetition_penalty;
                }
            }
        }
    }

    // Greedy when temperature <= 0.
    if cfg.temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..scores.len() {
            if scores[i] > scores[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    for v in scores.iter_mut() {
        *v *= inv_t;
    }
    softmax(&mut scores);

    // Top-k: keep k largest probabilities.
    if cfg.top_k > 0 && cfg.top_k < scores.len() {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut keep = vec![false; scores.len()];
        for &i in idx.iter().take(cfg.top_k) {
            keep[i] = true;
        }
        for (i, v) in scores.iter_mut().enumerate() {
            if !keep[i] {
                *v = 0.0;
            }
        }
    }

    // Top-p (nucleus): smallest set with cumulative probability >= top_p.
    if cfg.top_p < 1.0 {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut cum = 0.0f32;
        let mut keep = vec![false; scores.len()];
        for &i in &idx {
            keep[i] = true;
            cum += scores[i];
            if cum >= cfg.top_p {
                break;
            }
        }
        for (i, v) in scores.iter_mut().enumerate() {
            if !keep[i] {
                *v = 0.0;
            }
        }
    }

    // Renormalize and draw.
    let sum: f32 = scores.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        // Fallback: uniform over argmax-ish valid range.
        return rng.gen_range(scores.len()) as u32;
    }
    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    for (i, &p) in scores.iter().enumerate() {
        acc += p;
        if r <= acc && p > 0.0 {
            return i as u32;
        }
    }
    // Numerical edge: return last non-zero.
    scores
        .iter()
        .rposition(|&p| p > 0.0)
        .unwrap_or(0) as u32
}
