//! Shared flag parsing + engine loading for model-backed CLI commands.

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_tokenizer::BpeVocab;

pub const DEFAULT_CONFIG: &str = "configs/model/0z-tiny.toml";

#[derive(Debug, Clone)]
pub struct ModelArgs {
    pub model: Option<String>,
    pub vocab: Option<String>,
    pub random: bool,
    pub config: String,
    pub seed: u64,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_new: usize,
    pub prompt: Option<String>,
    pub thinking: bool,
}

impl Default for ModelArgs {
    fn default() -> Self {
        let s = SamplerConfig::default();
        ModelArgs {
            model: None,
            vocab: None,
            random: false,
            config: DEFAULT_CONFIG.to_string(),
            seed: s.seed,
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            repetition_penalty: s.repetition_penalty,
            max_new: 64,
            prompt: None,
            thinking: false,
        }
    }
}

fn parse_val<T: std::str::FromStr>(flag: &str, v: Option<&String>) -> Result<T, String> {
    let v = v.ok_or_else(|| format!("missing value for {flag}"))?;
    v.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

/// Parse model/sampler flags; returns remaining positional args.
pub fn parse_model_args(args: &[String]) -> Result<(ModelArgs, Vec<String>), String> {
    let mut a = ModelArgs::default();
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                a.model = Some(parse_val("--model", args.get(i + 1))?);
                i += 2;
            }
            "--vocab" => {
                a.vocab = Some(parse_val("--vocab", args.get(i + 1))?);
                i += 2;
            }
            "--random" => {
                a.random = true;
                i += 1;
            }
            "--config" => {
                a.config = parse_val("--config", args.get(i + 1))?;
                i += 2;
            }
            "--seed" => {
                a.seed = parse_val("--seed", args.get(i + 1))?;
                i += 2;
            }
            "--temperature" => {
                a.temperature = parse_val("--temperature", args.get(i + 1))?;
                i += 2;
            }
            "--top-k" => {
                a.top_k = parse_val("--top-k", args.get(i + 1))?;
                i += 2;
            }
            "--top-p" => {
                a.top_p = parse_val("--top-p", args.get(i + 1))?;
                i += 2;
            }
            "--repetition-penalty" => {
                a.repetition_penalty = parse_val("--repetition-penalty", args.get(i + 1))?;
                i += 2;
            }
            "--max-new" => {
                a.max_new = parse_val("--max-new", args.get(i + 1))?;
                i += 2;
            }
            "--prompt" => {
                a.prompt = Some(parse_val("--prompt", args.get(i + 1))?);
                i += 2;
            }
            "--thinking" => {
                a.thinking = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown flag: {other}"));
            }
            other => {
                pos.push(other.to_string());
                i += 1;
            }
        }
    }
    Ok((a, pos))
}

/// Load a tokenizer: from `--vocab` file, else the byte-level base vocab.
pub fn load_vocab(a: &ModelArgs) -> Result<BpeVocab, String> {
    match &a.vocab {
        Some(path) => BpeVocab::load(path).map_err(|e| format!("vocab load failed: {e}")),
        None => Ok(BpeVocab::base()),
    }
}

/// Build the inference engine (random tiny weights or a real `.0z` model).
pub fn load_engine(a: &ModelArgs) -> Result<(Engine, BpeVocab), String> {
    let sampler = SamplerConfig {
        temperature: a.temperature,
        top_k: a.top_k,
        top_p: a.top_p,
        repetition_penalty: a.repetition_penalty,
        seed: a.seed,
    };

    let model = if let Some(path) = &a.model {
        let file = ModelFile::open(path).map_err(|e| format!("model load failed: {e}"))?;
        let cfg = ModelConfig::from_toml_str(&file.config).map_err(|e| e.to_string())?;
        let weights = Weights::from_model_file_with_config(&file, &cfg)
            .map_err(|e| format!("weight load failed: {e}"))?;
        Model::new(cfg, weights)
    } else if a.random {
        let src = std::fs::read_to_string(&a.config)
            .map_err(|e| format!("cannot read config {}: {e}", a.config))?;
        let cfg = ModelConfig::from_toml_str(&src).map_err(|e| e.to_string())?;
        let mut rng = Rng::new(a.seed);
        let weights = Weights::random(&cfg, &mut rng);
        Model::new(cfg, weights)
    } else {
        return Err("specify --random (tiny test model) or --model <file.0z>".to_string());
    };

    let vocab = load_vocab(a)?;
    if vocab.len() > model.cfg.vocab_size {
        return Err(format!(
            "tokenizer vocab ({}) is larger than model vocab_size ({})",
            vocab.len(),
            model.cfg.vocab_size
        ));
    }
    Ok((Engine::new(model, sampler), vocab))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_model_args_accepts_thinking_flag() {
        let args: Vec<String> = ["--thinking", "--seed", "7", "pos"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (a, pos) = parse_model_args(&args).unwrap();
        assert!(a.thinking);
        assert_eq!(a.seed, 7);
        assert_eq!(pos, vec!["pos"]);
        assert!(!parse_model_args(&[]).unwrap().0.thinking);
    }
}
