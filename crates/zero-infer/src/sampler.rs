use zero_core::Rng;
use zero_cpu::softmax;

/// Sampling parameters. Defaults: greedy-ish chat sampling (temperature 0.8, top-k 40, top-p 0.9).
#[derive(Debug, Clone, PartialEq)]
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
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    /// Validate sampling parameters. Returns a human-readable error message.
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("`temperature` must be a finite number >= 0".into());
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("`top_p` must be a finite number in (0, 1]".into());
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err("`repetition_penalty` must be a finite number > 0".into());
        }
        Ok(())
    }
}

/// Per-request sampling overrides. Missing fields inherit the worker/server
/// base sampler; this is what the HTTP API forwards to local/remote workers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplerOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
}

impl SamplerOverrides {
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.repetition_penalty.is_none()
            && self.seed.is_none()
    }

    pub fn apply(&self, base: &SamplerConfig) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature.unwrap_or(base.temperature),
            top_k: self.top_k.unwrap_or(base.top_k),
            top_p: self.top_p.unwrap_or(base.top_p),
            repetition_penalty: self.repetition_penalty.unwrap_or(base.repetition_penalty),
            seed: self.seed.unwrap_or(base.seed),
        }
    }
}

/// Reusable allocation-free scratch for [`sample_with_scratch`].
#[derive(Debug, Clone)]
pub struct SampleScratch {
    scores: Vec<f32>,
    idx: Vec<usize>,
    keep: Vec<bool>,
    seen: Vec<u32>,
    stamp: u32,
}

impl SampleScratch {
    pub fn new(vocab: usize) -> Self {
        SampleScratch {
            scores: Vec::with_capacity(vocab),
            idx: Vec::with_capacity(vocab),
            keep: Vec::with_capacity(vocab),
            seen: vec![0; vocab],
            stamp: 0,
        }
    }

    fn prepare(&mut self, len: usize) {
        self.scores.clear();
        if self.scores.capacity() < len {
            self.scores.reserve(len - self.scores.capacity());
        }
        self.idx.clear();
        if self.idx.capacity() < len {
            self.idx.reserve(len - self.idx.capacity());
        }
        if self.keep.len() < len {
            self.keep.resize(len, false);
        }
        if self.seen.len() < len {
            self.seen.resize(len, 0);
        }
    }
}

/// Sample one token id from `logits` using reusable `scratch`.
///
/// Semantics are identical to [`sample`], including RNG consumption and
/// tie-breaking, but steady-state calls allocate no memory.
pub fn sample_with_scratch(
    logits: &[f32],
    recent: &[u32],
    cfg: &SamplerConfig,
    rng: &mut Rng,
    scratch: &mut SampleScratch,
) -> u32 {
    assert!(!logits.is_empty());

    // Fast greedy path: no temperature scaling, no penalties, no copy.
    if cfg.temperature <= 0.0 && cfg.repetition_penalty == 1.0 {
        let mut best = 0usize;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let len = logits.len();
    scratch.prepare(len);
    scratch.scores.extend_from_slice(logits);

    // Repetition penalty (Keskar et al.): divide positive logits, multiply negative ones.
    if cfg.repetition_penalty != 1.0 {
        scratch.stamp = scratch.stamp.wrapping_add(1);
        if scratch.stamp == 0 {
            scratch.seen.fill(0);
            scratch.stamp = 1;
        }
        let stamp = scratch.stamp;
        for &t in recent {
            let ti = t as usize;
            if ti >= len || scratch.seen[ti] == stamp {
                continue;
            }
            scratch.seen[ti] = stamp;
            let v = &mut scratch.scores[ti];
            if *v > 0.0 {
                *v /= cfg.repetition_penalty;
            } else {
                *v *= cfg.repetition_penalty;
            }
        }
    }

    // Greedy when temperature <= 0.
    if cfg.temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..scratch.scores.len() {
            if scratch.scores[i] > scratch.scores[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    for v in scratch.scores.iter_mut() {
        *v *= inv_t;
    }
    softmax(&mut scratch.scores);

    let mut sorted = false;
    // Top-k: keep k largest probabilities.
    if cfg.top_k > 0 && cfg.top_k < len {
        scratch.idx.extend(0..len);
        scratch.idx.sort_by(|&a, &b| {
            scratch.scores[b]
                .partial_cmp(&scratch.scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        sorted = true;
        scratch.keep[..len].fill(false);
        for &i in scratch.idx.iter().take(cfg.top_k) {
            scratch.keep[i] = true;
        }
        for (i, v) in scratch.scores.iter_mut().enumerate() {
            if !scratch.keep[i] {
                *v = 0.0;
            }
        }
    }

    // Top-p (nucleus): smallest set with cumulative probability >= top_p.
    // Compare against the mass remaining after top-k filtering so top-k and
    // top-p compose as expected.
    if cfg.top_p < 1.0 {
        let remaining: f32 = scratch.scores.iter().sum();
        let threshold = if remaining > 0.0 {
            cfg.top_p * remaining
        } else {
            cfg.top_p
        };
        if !sorted {
            scratch.idx.extend(0..len);
            scratch.idx.sort_by(|&a, &b| {
                scratch.scores[b]
                    .partial_cmp(&scratch.scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
        }
        scratch.keep[..len].fill(false);
        let mut cum = 0.0f32;
        for &i in &scratch.idx {
            if scratch.scores[i] <= 0.0 {
                continue;
            }
            scratch.keep[i] = true;
            cum += scratch.scores[i];
            if cum >= threshold {
                break;
            }
        }
        for (i, v) in scratch.scores.iter_mut().enumerate() {
            if !scratch.keep[i] {
                *v = 0.0;
            }
        }
    }

    // Renormalize and draw.
    let sum: f32 = scratch.scores.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        // Fallback: uniform over argmax-ish valid range.
        return rng.gen_range(len) as u32;
    }
    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    for (i, &p) in scratch.scores.iter().enumerate() {
        acc += p;
        if r <= acc && p > 0.0 {
            return i as u32;
        }
    }
    // Numerical edge: return last non-zero.
    scratch.scores.iter().rposition(|&p| p > 0.0).unwrap_or(0) as u32
}

/// Sample one token id from `logits`.
///
/// `recent` contains recently seen token ids (prompt + generated) for the
/// repetition penalty. Each unique token id is penalized once per call even if
/// it appears multiple times in `recent`.
pub fn sample(logits: &[f32], recent: &[u32], cfg: &SamplerConfig, rng: &mut Rng) -> u32 {
    let mut scratch = SampleScratch::new(logits.len());
    sample_with_scratch(logits, recent, cfg, rng, &mut scratch)
}
