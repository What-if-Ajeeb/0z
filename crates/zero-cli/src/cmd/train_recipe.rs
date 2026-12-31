//! Training recipe configs (`configs/train/*.toml`) and pipeline stages.
//!
//! The parser intentionally accepts the small std-only TOML subset used by the
//! repo: `[section]` headers, `key = value`, strings/bools/ints/floats, and
//! one-line string arrays. Unknown keys/sections (e.g. `[parallel]`, `bf16`)
//! are ignored so future GPU-only fields do not break CPU recipe loading.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Pretrain,
    Midtrain,
    Posttrain,
    Finetune,
}

impl Stage {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pretrain" | "pre-train" | "pre" => Ok(Stage::Pretrain),
            "midtrain" | "mid-train" | "mid" | "continual" => Ok(Stage::Midtrain),
            "posttrain" | "post-train" | "post" | "sft" | "instruct" => Ok(Stage::Posttrain),
            "finetune" | "fine-tune" | "ft" | "fine" => Ok(Stage::Finetune),
            other => Err(format!(
                "unknown training stage `{other}` (expected pretrain|midtrain|posttrain|finetune)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Pretrain => "pretrain",
            Stage::Midtrain => "midtrain",
            Stage::Posttrain => "posttrain",
            Stage::Finetune => "finetune",
        }
    }

    /// SFT-style stages train only on assistant reply targets.
    pub fn is_supervised(self) -> bool {
        matches!(self, Stage::Posttrain | Stage::Finetune)
    }

    /// Stages that continue from an existing checkpoint.
    pub fn requires_checkpoint(self) -> bool {
        matches!(self, Stage::Midtrain | Stage::Posttrain | Stage::Finetune)
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default)]
pub struct TrainRecipe {
    pub model_config: Option<String>,
    pub name: Option<String>,
    pub stage: Option<Stage>,
    pub device: Option<String>,
    pub seed: Option<u64>,

    pub shards: Vec<String>,
    pub val_shards: Vec<String>,
    pub val_data: Option<String>,
    pub vocab: Option<String>,
    pub seq_len: Option<usize>,
    pub stride: Option<usize>,
    pub batch_size: Option<usize>,
    pub grad_accum: Option<usize>,
    pub by_doc: Option<bool>,
    pub shuffle: Option<bool>,
    pub mask_prompt: Option<bool>,

    pub lr: Option<f32>,
    pub min_lr: Option<f32>,
    pub warmup_steps: Option<u64>,
    pub max_steps: Option<u64>,
    pub total_steps: Option<u64>,
    pub weight_decay: Option<f32>,
    pub beta1: Option<f32>,
    pub beta2: Option<f32>,
    pub eps: Option<f32>,
    pub grad_clip: Option<f32>,

    pub log_every: Option<u64>,
    pub eval_every: Option<u64>,
    pub checkpoint_every: Option<u64>,
    pub checkpoint_dir: Option<String>,
    pub save: Option<String>,
    pub resume: Option<String>,
}

fn strip_comment(line: &str) -> &str {
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        if let Some(q) = in_str {
            if q == '"' {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_str = None;
                }
            } else if c == q {
                in_str = None;
            }
        } else if c == '"' || c == '\'' {
            in_str = Some(c);
        } else if c == '#' {
            return &line[..i];
        }
    }
    line
}

fn parse_string(v: &str, key: &str) -> Result<String, String> {
    let v = v.trim();
    if v.len() >= 2
        && ((v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\'')))
    {
        let inner = &v[1..v.len() - 1];
        if v.starts_with('"') {
            let mut out = String::new();
            let mut chars = inner.chars();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    match chars.next() {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('r') => out.push('\r'),
                        Some('"') => out.push('"'),
                        Some('\\') => out.push('\\'),
                        Some(other) => {
                            out.push('\\');
                            out.push(other);
                        }
                        None => return Err(format!("bad escape in `{key}`")),
                    }
                } else {
                    out.push(c);
                }
            }
            Ok(out)
        } else {
            Ok(inner.to_string())
        }
    } else {
        Err(format!("expected quoted string for `{key}`, got `{v}`"))
    }
}

fn parse_bool(v: &str, key: &str) -> Result<bool, String> {
    match v.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("expected true/false for `{key}`, got `{other}`")),
    }
}

fn parse_array(v: &str, key: &str) -> Result<Vec<String>, String> {
    let v = v.trim();
    let Some(inner) = v.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Err(format!("expected [..] array for `{key}`, got `{v}`"));
    };
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    let mut flush = |cur: &mut String| -> Result<(), String> {
        let t = cur.trim();
        if t.is_empty() {
            return Ok(());
        }
        out.push(parse_string(t, key)?);
        cur.clear();
        Ok(())
    };
    for c in inner.chars() {
        if let Some(q) = in_str {
            cur.push(c);
            if q == '"' {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_str = None;
                }
            } else if c == q {
                in_str = None;
            }
        } else if c == '"' || c == '\'' {
            in_str = Some(c);
            cur.push(c);
        } else if c == ',' {
            flush(&mut cur)?;
        } else {
            cur.push(c);
        }
    }
    flush(&mut cur)?;
    Ok(out)
}

fn parse_num<T: std::str::FromStr>(v: &str, key: &str) -> Result<T, String> {
    let t = v.trim().trim_matches('_').replace('_', "");
    t.parse::<T>()
        .map_err(|_| format!("invalid number for `{key}`: `{v}`"))
}

pub fn parse_recipe(src: &str) -> Result<TrainRecipe, String> {
    let mut r = TrainRecipe::default();
    let mut section = String::new();
    for (idx, raw) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("recipe line {lineno}: expected key = value"));
        };
        let key = k.trim();
        let val = v.trim();
        let err = |e: String| format!("recipe line {lineno}: {e}");
        match (section.as_str(), key) {
            ("", "model_config") => r.model_config = Some(parse_string(val, key).map_err(err)?),
            ("", "stage") => r.stage = Some(Stage::parse(&parse_string(val, key).map_err(err)?)?),
            ("run", "name") => r.name = Some(parse_string(val, key).map_err(err)?),
            ("run", "stage") => {
                r.stage = Some(Stage::parse(&parse_string(val, key).map_err(err)?)?)
            }
            ("run", "device") => r.device = Some(parse_string(val, key).map_err(err)?),
            ("run", "seed") => r.seed = Some(parse_num(val, key).map_err(err)?),
            ("run", "resume") => r.resume = Some(parse_string(val, key).map_err(err)?),
            ("run", "save") => r.save = Some(parse_string(val, key).map_err(err)?),

            ("data", "shards") | ("data", "data") => {
                r.shards = parse_array(val, key).map_err(err)?
            }
            ("data", "val_shards") => r.val_shards = parse_array(val, key).map_err(err)?,
            ("data", "val_data") => r.val_data = Some(parse_string(val, key).map_err(err)?),
            ("data", "vocab") => r.vocab = Some(parse_string(val, key).map_err(err)?),
            ("data", "seq_len") => r.seq_len = Some(parse_num(val, key).map_err(err)?),
            ("data", "stride") => r.stride = Some(parse_num(val, key).map_err(err)?),
            ("data", "batch_size") => r.batch_size = Some(parse_num(val, key).map_err(err)?),
            ("data", "grad_accum") => r.grad_accum = Some(parse_num(val, key).map_err(err)?),
            ("data", "by_doc") => r.by_doc = Some(parse_bool(val, key).map_err(err)?),
            ("data", "shuffle") => r.shuffle = Some(parse_bool(val, key).map_err(err)?),
            ("data", "mask_prompt") => r.mask_prompt = Some(parse_bool(val, key).map_err(err)?),

            ("optim", "lr") => r.lr = Some(parse_num(val, key).map_err(err)?),
            ("optim", "min_lr") => r.min_lr = Some(parse_num(val, key).map_err(err)?),
            ("optim", "warmup_steps") => r.warmup_steps = Some(parse_num(val, key).map_err(err)?),
            ("optim", "max_steps") => r.max_steps = Some(parse_num(val, key).map_err(err)?),
            ("optim", "total_steps") => r.total_steps = Some(parse_num(val, key).map_err(err)?),
            ("optim", "weight_decay") => r.weight_decay = Some(parse_num(val, key).map_err(err)?),
            ("optim", "beta1") => r.beta1 = Some(parse_num(val, key).map_err(err)?),
            ("optim", "beta2") => r.beta2 = Some(parse_num(val, key).map_err(err)?),
            ("optim", "eps") => r.eps = Some(parse_num(val, key).map_err(err)?),
            ("optim", "grad_clip") => r.grad_clip = Some(parse_num(val, key).map_err(err)?),

            ("log", "every") => r.log_every = Some(parse_num(val, key).map_err(err)?),
            ("log", "eval_every") => r.eval_every = Some(parse_num(val, key).map_err(err)?),
            ("log", "checkpoint_every") => {
                r.checkpoint_every = Some(parse_num(val, key).map_err(err)?)
            }
            ("log", "checkpoint_dir") => {
                r.checkpoint_dir = Some(parse_string(val, key).map_err(err)?)
            }
            ("log", "save") => r.save = Some(parse_string(val, key).map_err(err)?),
            ("log", "resume") => r.resume = Some(parse_string(val, key).map_err(err)?),
            // Unknown keys/sections are ignored (e.g. [parallel], bf16).
            _ => {}
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_repo_pretrain_recipe() {
        let src = include_str!("../../../../configs/train/pretrain-cpu-tiny.toml");
        let r = parse_recipe(src).expect("recipe parses");
        assert_eq!(
            r.model_config.as_deref(),
            Some("configs/model/0z-tiny.toml")
        );
        assert_eq!(r.shards, vec!["data/tokenized/v0-tiny".to_string()]);
        assert_eq!(r.seq_len, Some(128));
        assert_eq!(r.batch_size, Some(4));
        assert_eq!(r.grad_accum, Some(1));
        assert_eq!(r.lr, Some(3e-4));
        assert_eq!(r.min_lr, Some(3e-5));
        assert_eq!(r.warmup_steps, Some(100));
        assert_eq!(r.max_steps, Some(1000));
        assert_eq!(r.log_every, Some(10));
        assert_eq!(r.checkpoint_every, Some(200));
        assert_eq!(
            r.checkpoint_dir.as_deref(),
            Some("checkpoints/0z-tiny-debug")
        );
    }

    #[test]
    fn parses_stage_aliases_and_rejects_unknown() {
        assert_eq!(Stage::parse("pretrain").unwrap(), Stage::Pretrain);
        assert_eq!(Stage::parse("MID-TRAIN").unwrap(), Stage::Midtrain);
        assert_eq!(Stage::parse("sft").unwrap(), Stage::Posttrain);
        assert_eq!(Stage::parse("fine-tune").unwrap(), Stage::Finetune);
        assert!(Stage::parse("dpo").is_err());
    }

    #[test]
    fn parses_string_arrays_with_comments_and_empty_list() {
        let src = r#"
model_config = "m.toml"
[data]
shards = ["a.0zdata", "b.0zdata"] # trailing comment
val_shards = []
"#;
        let r = parse_recipe(src).unwrap();
        assert_eq!(r.shards, vec!["a.0zdata", "b.0zdata"]);
        assert!(r.val_shards.is_empty());
    }
}
