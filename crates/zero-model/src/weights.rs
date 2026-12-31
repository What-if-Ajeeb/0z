//! Weight storage, random init and `.0z` <-> weights conversion.

use zero_core::{ModelConfig, Rng};
use zero_format::{Dtype, ModelFile, ModelWriter};

use crate::ModelError;

#[derive(Debug, Clone)]
pub struct ExpertWeights {
    /// `[d_model, expert_dim]`
    pub gate: Vec<f32>,
    /// `[d_model, expert_dim]`
    pub up: Vec<f32>,
    /// `[expert_dim, d_model]`
    pub down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub attn_norm: Vec<f32>,
    /// `[d_model, q_dim]`
    pub wq: Vec<f32>,
    /// `[d_model, kv_dim]`
    pub wk: Vec<f32>,
    /// `[d_model, kv_dim]`
    pub wv: Vec<f32>,
    /// `[d_model, d_model]`
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// `[d_model, routed_experts]`
    pub router: Vec<f32>,
    pub shared: Vec<ExpertWeights>,
    pub routed: Vec<ExpertWeights>,
}

#[derive(Debug, Clone)]
pub struct Weights {
    /// `[vocab_size, d_model]`
    pub embed: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    /// `[loops, d_model]`
    pub loop_embed: Vec<f32>,
    pub final_norm: Vec<f32>,
    /// `[d_model, vocab_size]`; None when embeddings are tied.
    pub head: Option<Vec<f32>>,
}

fn gauss(rng: &mut Rng, n: usize, std: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_gaussian() as f32 * std).collect()
}

fn expert_weights(cfg: &ModelConfig, rng: &mut Rng, std: f32) -> ExpertWeights {
    let d = cfg.d_model;
    let ff = cfg.expert_dim;
    // Down projections are scaled by 1/sqrt(2L) for stable residual init.
    let down_std = std / ((2 * cfg.effective_depth()) as f32).sqrt();
    ExpertWeights {
        gate: gauss(rng, d * ff, std),
        up: gauss(rng, d * ff, std),
        down: gauss(rng, ff * d, down_std),
    }
}

impl Weights {
    /// Random initialization using config dimensions (for smoke tests / P1).
    pub fn random(cfg: &ModelConfig, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let std = cfg.init_std;
        let res_std = std / ((2 * cfg.effective_depth()) as f32).sqrt();

        let embed = gauss(rng, cfg.vocab_size as usize * d, std);
        let loop_embed = vec![0.0; cfg.loops * d];

        let mut blocks = Vec::with_capacity(cfg.unique_blocks);
        for _ in 0..cfg.unique_blocks {
            let shared = (0..cfg.shared_experts)
                .map(|_| expert_weights(cfg, rng, std))
                .collect();
            let routed = (0..cfg.routed_experts)
                .map(|_| expert_weights(cfg, rng, std))
                .collect();
            blocks.push(BlockWeights {
                attn_norm: vec![1.0; d],
                wq: gauss(rng, d * q_dim, std),
                wk: gauss(rng, d * kv_dim, std),
                wv: gauss(rng, d * kv_dim, std),
                wo: gauss(rng, q_dim * d, res_std),
                ffn_norm: vec![1.0; d],
                router: gauss(rng, d * cfg.routed_experts, std),
                shared,
                routed,
            });
        }

        let head = if cfg.tie_embeddings {
            None
        } else {
            Some(gauss(rng, d * cfg.vocab_size as usize, res_std))
        };

        Weights {
            embed,
            blocks,
            loop_embed,
            final_norm: vec![1.0; d],
            head,
        }
    }

    /// Total number of stored floats.
    pub fn numel(&self) -> usize {
        let mut n = self.embed.len() + self.loop_embed.len() + self.final_norm.len();
        if let Some(h) = &self.head {
            n += h.len();
        }
        for b in &self.blocks {
            n += b.attn_norm.len() + b.wq.len() + b.wk.len() + b.wv.len() + b.wo.len();
            n += b.ffn_norm.len() + b.router.len();
            for e in b.shared.iter().chain(b.routed.iter()) {
                n += e.gate.len() + e.up.len() + e.down.len();
            }
        }
        n
    }

    /// Load weights from a parsed `.0z` file, validating every shape.
    pub fn from_model_file(file: &ModelFile) -> Result<Self, ModelError> {
        let cfg = ModelConfig::from_toml_str(&file.config)?;
        Self::from_model_file_with_config(file, &cfg)
    }

    pub fn from_model_file_with_config(
        file: &ModelFile,
        cfg: &ModelConfig,
    ) -> Result<Self, ModelError> {
        let d = cfg.d_model;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ff = cfg.expert_dim;

        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>, ModelError> {
            let bytes = file
                .tensor_bytes(name)
                .map_err(|_| ModelError::MissingTensor(name.to_string()))?;
            let desc = file.tensor_desc(name)?;
            let got: Vec<usize> = desc.shape.iter().map(|&x| x as usize).collect();
            if got != shape {
                return Err(ModelError::ShapeMismatch {
                    name: name.to_string(),
                    expected: shape.to_vec(),
                    got,
                });
            }
            if desc.dtype != Dtype::F32 {
                return Err(ModelError::ShapeMismatch {
                    name: format!("{name} (dtype {})", desc.dtype.name()),
                    expected: shape.to_vec(),
                    got,
                });
            }
            let numel: usize = shape.iter().product();
            if bytes.len() != numel * 4 {
                return Err(ModelError::ShapeMismatch {
                    name: name.to_string(),
                    expected: shape.to_vec(),
                    got,
                });
            }
            let mut v = Vec::with_capacity(numel);
            v.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c)),
            );
            Ok(v)
        };

        let embed = get("embed.weight", &[cfg.vocab_size as usize, d])?;
        let loop_embed = get("loop_embed.weight", &[cfg.loops, d])?;
        let final_norm = get("final_norm.weight", &[d])?;
        let head = if cfg.tie_embeddings {
            None
        } else {
            Some(get("head.weight", &[d, cfg.vocab_size as usize])?)
        };

        let mut blocks = Vec::with_capacity(cfg.unique_blocks);
        for u in 0..cfg.unique_blocks {
            let p = format!("blocks.{u}");
            let mut shared = Vec::with_capacity(cfg.shared_experts);
            for s in 0..cfg.shared_experts {
                shared.push(load_expert(&get, &format!("{p}.shared.{s}"), d, ff)?);
            }
            let mut routed = Vec::with_capacity(cfg.routed_experts);
            for e in 0..cfg.routed_experts {
                routed.push(load_expert(&get, &format!("{p}.experts.{e}"), d, ff)?);
            }
            blocks.push(BlockWeights {
                attn_norm: get(&format!("{p}.attn_norm.weight"), &[d])?,
                wq: get(&format!("{p}.wq.weight"), &[d, q_dim])?,
                wk: get(&format!("{p}.wk.weight"), &[d, kv_dim])?,
                wv: get(&format!("{p}.wv.weight"), &[d, kv_dim])?,
                wo: get(&format!("{p}.wo.weight"), &[q_dim, d])?,
                ffn_norm: get(&format!("{p}.ffn_norm.weight"), &[d])?,
                router: get(&format!("{p}.router.weight"), &[d, cfg.routed_experts])?,
                shared,
                routed,
            });
        }

        Ok(Weights {
            embed,
            blocks,
            loop_embed,
            final_norm,
            head,
        })
    }

    /// Convert to a `.0z` model file writer. `config_toml` is stored verbatim.
    ///
    /// Panics if the weights are inconsistent with `cfg` (e.g. an untied config
    /// without `head`). Use [`Weights::try_to_model_writer`] to handle that as
    /// an error instead.
    pub fn to_model_writer(&self, cfg: &ModelConfig, config_toml: &str) -> ModelWriter {
        self.try_to_model_writer(cfg, config_toml)
            .unwrap_or_else(|e| panic!("cannot serialize weights: {e}"))
    }

    /// Fallible version of [`Weights::to_model_writer`].
    pub fn try_to_model_writer(
        &self,
        cfg: &ModelConfig,
        config_toml: &str,
    ) -> Result<ModelWriter, ModelError> {
        let d = cfg.d_model;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ff = cfg.expert_dim;
        let vocab = cfg.vocab_size as usize;

        let mut w = ModelWriter::new(config_toml);
        let mut put = |name: String, shape: &[u32], data: &[f32]| {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            w.add_tensor(name, Dtype::F32, shape, 0, bytes);
        };

        put(
            "embed.weight".into(),
            &[vocab as u32, d as u32],
            &self.embed,
        );
        put(
            "loop_embed.weight".into(),
            &[cfg.loops as u32, d as u32],
            &self.loop_embed,
        );
        put("final_norm.weight".into(), &[d as u32], &self.final_norm);
        if !cfg.tie_embeddings {
            let head = self
                .head
                .as_ref()
                .ok_or_else(|| ModelError::MissingTensor("head.weight".into()))?;
            let expected = d.saturating_mul(vocab);
            if head.len() != expected {
                return Err(ModelError::ShapeMismatch {
                    name: "head.weight".into(),
                    expected: vec![d, vocab],
                    got: vec![head.len()],
                });
            }
            put("head.weight".into(), &[d as u32, vocab as u32], head);
        }
        for (u, b) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{u}");
            put(format!("{p}.attn_norm.weight"), &[d as u32], &b.attn_norm);
            put(format!("{p}.wq.weight"), &[d as u32, q_dim as u32], &b.wq);
            put(format!("{p}.wk.weight"), &[d as u32, kv_dim as u32], &b.wk);
            put(format!("{p}.wv.weight"), &[d as u32, kv_dim as u32], &b.wv);
            put(format!("{p}.wo.weight"), &[q_dim as u32, d as u32], &b.wo);
            put(format!("{p}.ffn_norm.weight"), &[d as u32], &b.ffn_norm);
            put(
                format!("{p}.router.weight"),
                &[d as u32, cfg.routed_experts as u32],
                &b.router,
            );
            for (s, e) in b.shared.iter().enumerate() {
                put_expert(&mut put, &format!("{p}.shared.{s}"), d, ff, e);
            }
            for (i, e) in b.routed.iter().enumerate() {
                put_expert(&mut put, &format!("{p}.experts.{i}"), d, ff, e);
            }
        }
        Ok(w)
    }
}

fn load_expert(
    get: &impl Fn(&str, &[usize]) -> Result<Vec<f32>, ModelError>,
    prefix: &str,
    d: usize,
    ff: usize,
) -> Result<ExpertWeights, ModelError> {
    Ok(ExpertWeights {
        gate: get(&format!("{prefix}.gate.weight"), &[d, ff])?,
        up: get(&format!("{prefix}.up.weight"), &[d, ff])?,
        down: get(&format!("{prefix}.down.weight"), &[ff, d])?,
    })
}

fn put_expert(
    put: &mut impl FnMut(String, &[u32], &[f32]),
    prefix: &str,
    d: usize,
    ff: usize,
    e: &ExpertWeights,
) {
    put(
        format!("{prefix}.gate.weight"),
        &[d as u32, ff as u32],
        &e.gate,
    );
    put(format!("{prefix}.up.weight"), &[d as u32, ff as u32], &e.up);
    put(
        format!("{prefix}.down.weight"),
        &[ff as u32, d as u32],
        &e.down,
    );
}
