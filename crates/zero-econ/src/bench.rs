//! Single-stream inference benchmark harness for 0z.
//!
//! Measures prefill (prompt ingestion, tokens/s) and decode (autoregressive
//! continuation, tokens/s) on a real `Engine`. Numbers are reported as a JSON
//! `BenchReport` that the economics calculator consumes.

use std::fmt;
use std::time::Instant;

use zero_infer::Engine;
use zero_model::ModelError;

use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens_per_sec: f64,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub unique_blocks: usize,
    pub loops: usize,
    pub d_model: usize,
    pub vocab_size: u32,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// KV bytes per cached token for all unique blocks at f32.
    pub kv_bytes_per_token: f64,
}

#[derive(Debug)]
pub enum BenchError {
    Model(ModelError),
    Invalid(String),
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BenchError::Model(e) => write!(f, "model error: {e}"),
            BenchError::Invalid(m) => write!(f, "invalid benchmark: {m}"),
        }
    }
}

impl std::error::Error for BenchError {}

impl From<ModelError> for BenchError {
    fn from(e: ModelError) -> Self {
        BenchError::Model(e)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

impl BenchReport {
    /// Run prefill for `prompt_tokens` tokens and decode for `decode_tokens`
    /// tokens on `engine`, measuring wall-clock time with `Instant`.
    pub fn run(
        engine: &mut Engine,
        prompt_tokens: usize,
        decode_tokens: usize,
    ) -> Result<Self, BenchError> {
        if prompt_tokens == 0 {
            return Err(BenchError::Invalid("prompt_tokens must be > 0".into()));
        }
        if decode_tokens == 0 {
            return Err(BenchError::Invalid("decode_tokens must be > 0".into()));
        }
        let cfg = engine.model.cfg.clone();
        if prompt_tokens + decode_tokens > cfg.context_len {
            return Err(BenchError::Invalid(format!(
                "prompt_tokens + decode_tokens ({} + {}) exceeds context_len {}",
                prompt_tokens, decode_tokens, cfg.context_len
            )));
        }
        let vocab = cfg.vocab_size as usize;
        let prompt: Vec<u32> = (0..prompt_tokens).map(|i| (i % vocab) as u32).collect();

        engine.reset();
        let mut logits = vec![0.0f32; vocab];
        let t0 = Instant::now();
        engine.prefill_into(&prompt, &mut logits)?;
        let prefill_elapsed = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..decode_tokens {
            let tok = argmax(&logits);
            engine.step_into(tok, &mut logits)?;
        }
        let decode_elapsed = t1.elapsed();

        let prefill_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        let decode_ms = decode_elapsed.as_secs_f64() * 1000.0;
        let prefill_tps = prompt_tokens as f64 / prefill_elapsed.as_secs_f64();
        let decode_tps = decode_tokens as f64 / decode_elapsed.as_secs_f64();
        let kv_bytes_per_token =
            2.0 * cfg.effective_depth() as f64 * cfg.n_kv_heads as f64 * cfg.head_dim as f64 * 4.0;

        Ok(BenchReport {
            prompt_tokens,
            decode_tokens,
            prefill_ms,
            decode_ms,
            prefill_tokens_per_sec: prefill_tps,
            decode_tokens_per_sec: decode_tps,
            ttft_ms: prefill_ms,
            tpot_ms: decode_ms / decode_tokens as f64,
            unique_blocks: cfg.unique_blocks,
            loops: cfg.loops,
            d_model: cfg.d_model,
            vocab_size: cfg.vocab_size,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            kv_bytes_per_token,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        let num = |v: f64| JsonValue::Number(v);
        JsonValue::Object(vec![
            ("kind".into(), JsonValue::String("0z.bench.v1".into())),
            (
                "prompt_tokens".into(),
                JsonValue::Number(self.prompt_tokens as f64),
            ),
            (
                "decode_tokens".into(),
                JsonValue::Number(self.decode_tokens as f64),
            ),
            ("prefill_ms".into(), num(self.prefill_ms)),
            ("decode_ms".into(), num(self.decode_ms)),
            (
                "prefill_tokens_per_sec".into(),
                num(self.prefill_tokens_per_sec),
            ),
            (
                "decode_tokens_per_sec".into(),
                num(self.decode_tokens_per_sec),
            ),
            ("ttft_ms".into(), num(self.ttft_ms)),
            ("tpot_ms".into(), num(self.tpot_ms)),
            (
                "unique_blocks".into(),
                JsonValue::Number(self.unique_blocks as f64),
            ),
            ("loops".into(), JsonValue::Number(self.loops as f64)),
            ("d_model".into(), JsonValue::Number(self.d_model as f64)),
            (
                "vocab_size".into(),
                JsonValue::Number(self.vocab_size as f64),
            ),
            (
                "n_kv_heads".into(),
                JsonValue::Number(self.n_kv_heads as f64),
            ),
            ("head_dim".into(), JsonValue::Number(self.head_dim as f64)),
            ("kv_bytes_per_token".into(), num(self.kv_bytes_per_token)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let get_num = |k: &str| -> Result<f64, String> {
            v.get(k)
                .and_then(|x| x.as_f64())
                .ok_or_else(|| format!("missing numeric field '{k}'"))
        };
        let get_u = |k: &str| -> Result<usize, String> {
            let v = get_num(k)?;
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > usize::MAX as f64 {
                return Err(format!("field '{k}' is not a valid unsigned integer"));
            }
            Ok(v as usize)
        };
        let get_u32 = |k: &str| -> Result<u32, String> {
            let v = get_num(k)?;
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > u32::MAX as f64 {
                return Err(format!("field '{k}' is not a valid u32"));
            }
            Ok(v as u32)
        };
        let get_finite = |k: &str| -> Result<f64, String> {
            let v = get_num(k)?;
            if !v.is_finite() {
                return Err(format!("field '{k}' must be finite"));
            }
            Ok(v)
        };
        Ok(BenchReport {
            prompt_tokens: get_u("prompt_tokens")?,
            decode_tokens: get_u("decode_tokens")?,
            prefill_ms: get_finite("prefill_ms")?,
            decode_ms: get_finite("decode_ms")?,
            prefill_tokens_per_sec: get_finite("prefill_tokens_per_sec")?,
            decode_tokens_per_sec: get_finite("decode_tokens_per_sec")?,
            ttft_ms: get_finite("ttft_ms")?,
            tpot_ms: get_finite("tpot_ms")?,
            unique_blocks: get_u("unique_blocks")?,
            loops: get_u("loops")?,
            d_model: get_u("d_model")?,
            vocab_size: get_u32("vocab_size")?,
            n_kv_heads: get_u("n_kv_heads")?,
            head_dim: get_u("head_dim")?,
            kv_bytes_per_token: get_finite("kv_bytes_per_token")?,
        })
    }
}
