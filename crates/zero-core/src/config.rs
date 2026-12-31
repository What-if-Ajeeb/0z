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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamCount {
    pub embedding: u64,
    pub attention: u64,
    pub experts: u64,
    pub router: u64,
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
            vocab_size: u(&model, "vocab_size")? as u32,
            d_model: u(&model, "d_model")? as usize,
            n_q_heads: u(&model, "n_q_heads")? as usize,
            n_kv_heads: u(&model, "n_kv_heads")? as usize,
            head_dim: u(&model, "head_dim")? as usize,
            unique_blocks: u(&model, "unique_blocks")? as usize,
            loops: u(&model, "loops")? as usize,
            expert_dim: u(&model, "expert_dim")? as usize,
            shared_experts: u(&model, "shared_experts")? as usize,
            routed_experts: u(&model, "routed_experts")? as usize,
            top_k: u(&model, "top_k")? as usize,
            context_len: u(&model, "context_len")? as usize,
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
        if self.d_model != self.n_q_heads * self.head_dim {
            return Err(ConfigError::Invalid(format!(
                "d_model ({}) != n_q_heads * head_dim ({} * {})",
                self.d_model, self.n_q_heads, self.head_dim
            )));
        }
        if !self.n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ConfigError::Invalid(
                "n_kv_heads must divide n_q_heads".into(),
            ));
        }
        if self.top_k == 0 || self.top_k > self.routed_experts {
            return Err(ConfigError::Invalid(
                "top_k must be in 1..=routed_experts".into(),
            ));
        }
        if self.unique_blocks == 0 || self.loops == 0 {
            return Err(ConfigError::Invalid(
                "unique_blocks and loops must be > 0".into(),
            ));
        }
        if self.shared_experts == 0 {
            return Err(ConfigError::Invalid("shared_experts must be > 0".into()));
        }
        Ok(())
    }

    pub fn effective_depth(&self) -> usize {
        self.unique_blocks * self.loops
    }

    /// Exact parameter accounting from the dimension formulas.
    pub fn param_count(&self) -> ParamCount {
        let d = self.d_model as u64;
        let ff = self.expert_dim as u64;
        let kv = (self.n_kv_heads * self.head_dim) as u64;

        let embedding = self.vocab_size as u64 * d;
        // Per unique block: Q + K + V + O projections.
        let attn_per_block = d * d + d * kv + d * kv + d * d;
        let attention = attn_per_block * self.unique_blocks as u64;
        // Each expert: gate, up, down.
        let expert_params = 3 * d * ff;
        let n_experts = (self.shared_experts + self.routed_experts) as u64;
        let experts = expert_params * n_experts * self.unique_blocks as u64;
        let router = d * self.routed_experts as u64 * self.unique_blocks as u64;

        let total = embedding + attention + experts + router;
        let active = embedding
            + attn_per_block * self.unique_blocks as u64
            + expert_params * (self.shared_experts + self.top_k) as u64 * self.unique_blocks as u64
            + router;
        ParamCount {
            embedding,
            attention,
            experts,
            router,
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
