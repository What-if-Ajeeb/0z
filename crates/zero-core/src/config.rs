//! Model config, parsed from the `[model]` section of `configs/model/*.toml`
//! with a tiny std-only TOML-subset parser.

use std::collections::HashMap;
use std::fmt;

use crate::rng::Rng;

#[derive(Debug)]
pub enum ConfigError {
    MissingField(&'static str),
    Parse { key: String, value: String },
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::MissingField(k) => write!(f, "missing config field '{k}'"),
            ConfigError::Parse { key, value } => write!(f, "cannot parse '{key}' = '{value}'"),
            ConfigError::Invalid(m) => write!(f, "invalid config: {m}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Full 0z-v0 model configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: u32,
    pub d_model: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub unique_blocks: usize,
    pub loops: usize,
    pub expert_dim: usize,
    pub shared_experts: usize,
    pub routed_experts: usize,
    pub top_k: usize,
    pub context_len: usize,
    pub tie_embeddings: bool,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    // training-side
    pub aux_load_balance: f32,
    pub router_z_loss: f32,
    pub deep_supervision: bool,
    pub residual_scale: f32,
    pub init_std: f32,
}

/// Parameter accounting for a config.
///
/// All stored model tensors are trainable parameters; the model has no
/// persistent non-trainable buffers. `total` includes embedding, attention,
/// experts, router, normalization weights, loop embeddings, and an untied LM
/// head when `tie_embeddings = false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamCount {
    /// Input embedding table (counted once even when tied to the LM head).
    pub embedding: u64,
    pub attention: u64,
    pub experts: u64,
    pub router: u64,
    /// RMSNorm weights: attention + FFN norm per unique block, plus final norm.
    pub norms: u64,
    /// Per-loop index embeddings (`loop_embed.weight`).
    pub loop_embedding: u64,
    /// Separate LM-head matrix when embeddings are untied; 0 when tied.
    pub head: u64,
    /// Total stored trainable parameters.
    pub total: u64,
    /// Params touched per token per loop pass (embedding counted once).
    pub active_per_pass: u64,
}

impl ModelConfig {
    /// Parse from a TOML-subset string (sections + `key = value`).
    pub fn from_toml_str(src: &str) -> Result<Self, ConfigError> {
        let mut section = String::new();
        let mut model: HashMap<String, String> = HashMap::new();
        let mut training: HashMap<String, String> = HashMap::new();

        for raw in src.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            // Strip trailing comment (no '#' inside values in our configs).
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(ConfigError::Invalid(format!("bad line: {raw}")));
            };
            let k = k.trim().to_string();
            let v = v.trim().to_string();
            match section.as_str() {
                "model" => {
                    model.insert(k, v);
                }
                "training" => {
                    training.insert(k, v);
                }
                _ => {} // ignore other sections (e.g. [parallel])
            }
        }

        let get = |m: &HashMap<String, String>, k: &str| -> Result<String, ConfigError> {
            m.get(k).cloned().ok_or(ConfigError::MissingField(leak(k)))
        };
        let u = |m: &HashMap<String, String>, k: &str| -> Result<u64, ConfigError> {
            let v = get(m, k)?;
            v.parse::<u64>().map_err(|_| ConfigError::Parse {
                key: k.into(),
                value: v,
            })
        };
        let usize_field = |m: &HashMap<String, String>, k: &str| -> Result<usize, ConfigError> {
            let v = u(m, k)?;
            usize::try_from(v)
                .map_err(|_| ConfigError::Invalid(format!("{k} out of platform range")))
        };
        let f = |m: &HashMap<String, String>,
                 k: &str,
                 default: Option<f64>|
         -> Result<f64, ConfigError> {
            match m.get(k) {
                Some(v) => v.parse::<f64>().map_err(|_| ConfigError::Parse {
                    key: k.into(),
                    value: v.clone(),
                }),
                None => default.ok_or(ConfigError::MissingField(leak(k))),
            }
        };
        let b = |m: &HashMap<String, String>,
                 k: &str,
                 default: Option<bool>|
         -> Result<bool, ConfigError> {
            match m.get(k) {
                Some(v) => match v.as_str() {
                    "true" => Ok(true),
                    "false" => Ok(false),
                    _ => Err(ConfigError::Parse {
                        key: k.into(),
                        value: v.clone(),
                    }),
                },
                None => default.ok_or(ConfigError::MissingField(leak(k))),
            }
        };

        let cfg = ModelConfig {
            vocab_size: u32::try_from(u(&model, "vocab_size")?)
                .map_err(|_| ConfigError::Invalid("vocab_size exceeds u32".into()))?,
            d_model: usize_field(&model, "d_model")?,
            n_q_heads: usize_field(&model, "n_q_heads")?,
            n_kv_heads: usize_field(&model, "n_kv_heads")?,
            head_dim: usize_field(&model, "head_dim")?,
            unique_blocks: usize_field(&model, "unique_blocks")?,
            loops: usize_field(&model, "loops")?,
            expert_dim: usize_field(&model, "expert_dim")?,
            shared_experts: usize_field(&model, "shared_experts")?,
            routed_experts: usize_field(&model, "routed_experts")?,
            top_k: usize_field(&model, "top_k")?,
            context_len: usize_field(&model, "context_len")?,
            tie_embeddings: b(&model, "tie_embeddings", None)?,
            rms_norm_eps: f(&model, "rms_norm_eps", Some(1e-5))?,
            rope_theta: f(&model, "rope_theta", Some(10000.0))? as f32,
            aux_load_balance: f(&training, "aux_load_balance", Some(0.01))? as f32,
            router_z_loss: f(&training, "router_z_loss", Some(0.001))? as f32,
            deep_supervision: b(&training, "deep_supervision", Some(true))?,
            residual_scale: f(
                &training,
                "residual_scale",
                Some(std::f64::consts::FRAC_1_SQRT_2),
            )? as f32,
            init_std: f(&training, "init_std", Some(0.02))? as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, value) in [
            ("vocab_size", self.vocab_size as usize),
            ("d_model", self.d_model),
            ("n_q_heads", self.n_q_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("unique_blocks", self.unique_blocks),
            ("loops", self.loops),
            ("expert_dim", self.expert_dim),
            ("shared_experts", self.shared_experts),
            ("routed_experts", self.routed_experts),
            ("top_k", self.top_k),
            ("context_len", self.context_len),
        ] {
            if value == 0 {
                return Err(ConfigError::Invalid(format!("{name} must be > 0")));
            }
        }
        if self.n_kv_heads == 0 || !self.n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ConfigError::Invalid(
                "n_kv_heads must be > 0 and divide n_q_heads".into(),
            ));
        }
        let q_dim = self
            .n_q_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| ConfigError::Invalid("n_q_heads * head_dim overflow".into()))?;
        if self.d_model != q_dim {
            return Err(ConfigError::Invalid(format!(
                "d_model ({}) != n_q_heads * head_dim ({} * {})",
                self.d_model, self.n_q_heads, self.head_dim
            )));
        }
        if self.unique_blocks.checked_mul(self.loops).is_none() {
            return Err(ConfigError::Invalid(
                "unique_blocks * loops overflows".into(),
            ));
        }
        if self.top_k > self.routed_experts {
            return Err(ConfigError::Invalid(
                "top_k must be in 1..=routed_experts".into(),
            ));
        }
        if self.param_count_checked().is_none() {
            return Err(ConfigError::Invalid("parameter count overflow".into()));
        }
        for (name, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("rope_theta", self.rope_theta as f64),
            ("aux_load_balance", self.aux_load_balance as f64),
            ("router_z_loss", self.router_z_loss as f64),
            ("residual_scale", self.residual_scale as f64),
            ("init_std", self.init_std as f64),
        ] {
            if !value.is_finite() {
                return Err(ConfigError::Invalid(format!("{name} must be finite")));
            }
        }
        if self.rms_norm_eps <= 0.0 || self.rope_theta <= 0.0 || self.init_std < 0.0 {
            return Err(ConfigError::Invalid(
                "rms_norm_eps/rope_theta must be > 0 and init_std >= 0".into(),
            ));
        }
        if self.aux_load_balance < 0.0 || self.router_z_loss < 0.0 || self.residual_scale <= 0.0 {
            return Err(ConfigError::Invalid(
                "aux_load_balance/router_z_loss must be >= 0 and residual_scale > 0".into(),
            ));
        }
        Ok(())
    }

    fn param_count_checked(&self) -> Option<ParamCount> {
        let d = self.d_model as u64;
        let ff = self.expert_dim as u64;
        let vocab = self.vocab_size as u64;
        let blocks = self.unique_blocks as u64;
        let loops = self.loops as u64;
        let kv = (self.n_kv_heads as u64).checked_mul(self.head_dim as u64)?;
        let q = (self.n_q_heads as u64).checked_mul(self.head_dim as u64)?;
        let embedding = vocab.checked_mul(d)?;
        let attn_per_block = d
            .checked_mul(q)?
            .checked_add(d.checked_mul(kv)?)?
            .checked_add(d.checked_mul(kv)?)?
            .checked_add(q.checked_mul(d)?)?;
        let attention = attn_per_block.checked_mul(blocks)?;
        let expert_params = 3u64.checked_mul(d)?.checked_mul(ff)?;
        let n_experts = (self.shared_experts as u64).checked_add(self.routed_experts as u64)?;
        let experts = expert_params.checked_mul(n_experts)?.checked_mul(blocks)?;
        let router = d
            .checked_mul(self.routed_experts as u64)?
            .checked_mul(blocks)?;
        // Per unique block: attn_norm + ffn_norm (2*d), plus final_norm (d).
        let norm_per_block = d.checked_mul(2)?;
        let norms = norm_per_block.checked_mul(blocks)?.checked_add(d)?;
        let loop_embedding = d.checked_mul(loops)?;
        let head = if self.tie_embeddings {
            0
        } else {
            d.checked_mul(vocab)?
        };
        let total = embedding
            .checked_add(attention)?
            .checked_add(experts)?
            .checked_add(router)?
            .checked_add(norms)?
            .checked_add(loop_embedding)?
            .checked_add(head)?;
        let active_experts = (self.shared_experts as u64).checked_add(self.top_k as u64)?;
        let active = embedding
            .checked_add(attention)?
            .checked_add(
                expert_params
                    .checked_mul(active_experts)?
                    .checked_mul(blocks)?,
            )?
            .checked_add(router)?
            .checked_add(norms)?
            .checked_add(loop_embedding)?
            .checked_add(head)?;
        Some(ParamCount {
            embedding,
            attention,
            experts,
            router,
            norms,
            loop_embedding,
            head,
            total,
            active_per_pass: active,
        })
    }

    pub fn effective_depth(&self) -> usize {
        self.unique_blocks * self.loops
    }

    /// Exact parameter accounting from the dimension formulas.
    ///
    /// Includes every stored tensor: embedding, attention projections, expert
    /// projections, router, normalization weights, loop embeddings, and the
    /// optional untied LM head. The model has no persistent non-trainable
    /// buffers.
    pub fn param_count(&self) -> ParamCount {
        let d = self.d_model as u64;
        let ff = self.expert_dim as u64;
        let vocab = u64::from(self.vocab_size);
        let blocks = self.unique_blocks as u64;
        let loops = self.loops as u64;
        let kv = (self.n_kv_heads * self.head_dim) as u64;
        let q = (self.n_q_heads * self.head_dim) as u64;

        let embedding = vocab * d;
        // Per unique block: Q + K + V + O projections.
        let attn_per_block = d * q + d * kv + d * kv + q * d;
        let attention = attn_per_block * blocks;
        // Each expert: gate, up, down.
        let expert_params = 3 * d * ff;
        let n_experts = (self.shared_experts + self.routed_experts) as u64;
        let experts = expert_params * n_experts * blocks;
        let router = d * self.routed_experts as u64 * blocks;
        // Per unique block: attn_norm + ffn_norm (2*d), plus final_norm (d).
        let norms = (2 * d) * blocks + d;
        let loop_embedding = d * loops;
        let head = if self.tie_embeddings { 0 } else { d * vocab };

        let total = embedding + attention + experts + router + norms + loop_embedding + head;
        let active = embedding
            + attn_per_block * blocks
            + expert_params * (self.shared_experts + self.top_k) as u64 * blocks
            + router
            + norms
            + loop_embedding
            + head;
        ParamCount {
            embedding,
            attention,
            experts,
            router,
            norms,
            loop_embedding,
            head,
            total,
            active_per_pass: active,
        }
    }

    /// Serialize back into the TOML config layout (round-trips with `from_toml_str`).
    pub fn to_toml(&self) -> String {
        format!(
            "[model]\n\
vocab_size = {}\n\
d_model = {}\n\
n_q_heads = {}\n\
n_kv_heads = {}\n\
head_dim = {}\n\
unique_blocks = {}\n\
loops = {}\n\
expert_dim = {}\n\
shared_experts = {}\n\
routed_experts = {}\n\
top_k = {}\n\
context_len = {}\n\
tie_embeddings = {}\n\
rms_norm_eps = {:e}\n\
rope_theta = {}\n\
\n\
[training]\n\
aux_load_balance = {:e}\n\
router_z_loss = {:e}\n\
deep_supervision = {}\n\
residual_scale = {}\n\
init_std = {}\n",
            self.vocab_size,
            self.d_model,
            self.n_q_heads,
            self.n_kv_heads,
            self.head_dim,
            self.unique_blocks,
            self.loops,
            self.expert_dim,
            self.shared_experts,
            self.routed_experts,
            self.top_k,
            self.context_len,
            self.tie_embeddings,
            self.rms_norm_eps,
            self.rope_theta,
            self.aux_load_balance,
            self.router_z_loss,
            self.deep_supervision,
            self.residual_scale,
            self.init_std,
        )
    }

    /// Initialize all weights with small Gaussian noise (for tests / P1 forward).
    pub fn init_weights(&self, rng: &mut Rng, name: &str, numel: usize) -> Vec<f32> {
        let std = if name.ends_with("embed") || name.ends_with("head") {
            self.init_std
        } else {
            self.init_std / (self.effective_depth() as f32).sqrt()
        };
        (0..numel)
            .map(|_| (rng.next_gaussian() as f32) * std)
            .collect()
    }
}

/// Leak a static key name (config keys are a fixed small set).
fn leak(k: &str) -> &'static str {
    match k {
        "vocab_size" => "vocab_size",
        "d_model" => "d_model",
        "n_q_heads" => "n_q_heads",
        "n_kv_heads" => "n_kv_heads",
        "head_dim" => "head_dim",
        "unique_blocks" => "unique_blocks",
        "loops" => "loops",
        "expert_dim" => "expert_dim",
        "shared_experts" => "shared_experts",
        "routed_experts" => "routed_experts",
        "top_k" => "top_k",
        "context_len" => "context_len",
        "tie_embeddings" => "tie_embeddings",
        "rms_norm_eps" => "rms_norm_eps",
        "rope_theta" => "rope_theta",
        "aux_load_balance" => "aux_load_balance",
        "router_z_loss" => "router_z_loss",
        "deep_supervision" => "deep_supervision",
        "residual_scale" => "residual_scale",
        "init_std" => "init_std",
        _ => "unknown",
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
