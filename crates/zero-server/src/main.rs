//! `0z-server` — pure-std HTTP server for the 0z inference engine.

use std::sync::Arc;

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_infer::SamplerConfig;
use zero_model::{Model, Weights};
use zero_server::http::ServerConfig;
use zero_server::scheduler::SchedulerConfig;
use zero_server::{DisaggRouter, Server};
use zero_tokenizer::BpeVocab;

const USAGE: &str = "\
usage: 0z-server (--random [--config FILE] | --model FILE.0z) [--vocab FILE]
                  [--addr HOST:PORT] [--seed N]
                  [--temperature F] [--top-k N] [--top-p F] [--repetition-penalty F]
                  [--prefill-addr HOST:PORT[,...] --decode-addr HOST:PORT[,...]]
                  [--block-size N] [--max-active N]
                  [--prefix-cache-entries N] [--prefix-cache-tokens N]
                  [--max-new-limit N] [--max-body-bytes N] [--max-header-bytes N]
                  [--max-connections N] [--max-error-drain N]
                  [--request-timeout-secs N] [--write-timeout-secs N]
                  [--model-id ID] [--default-max-tokens N]
                  [--api-key KEY | --api-key-env ENV]";

fn parse<T: std::str::FromStr>(flag: &str, args: &[String], i: &mut usize) -> Result<T, String> {
    let v = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *i += 2;
    v.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let s = SamplerConfig::default();
    let mut model_path: Option<String> = None;
    let mut vocab_path: Option<String> = None;
    let mut random = false;
    let mut config_path = "configs/model/0z-tiny.toml".to_string();
    let mut addr = "127.0.0.1:8080".to_string();
    let mut seed = s.seed;
    let mut temperature = s.temperature;
    let mut top_k = s.top_k;
    let mut top_p = s.top_p;
    let mut repetition_penalty = s.repetition_penalty;
    let mut sched = SchedulerConfig::default();
    let defaults = ServerConfig::default();
    let mut max_body_bytes = defaults.max_body_bytes;
    let mut max_header_bytes = defaults.max_header_bytes;
    let mut max_connections = defaults.max_concurrent_connections;
    let mut max_error_drain = defaults.max_error_drain;
    let mut request_timeout_secs = defaults.request_read_timeout.as_secs();
    let mut write_timeout_secs = defaults.write_timeout.as_secs();
    let mut model_id = defaults.model_id;
    let mut default_max_tokens = defaults.default_max_tokens;
    let mut api_key: Option<String> = None;
    let mut api_key_env: Option<String> = None;
    let mut prefill_addr: Option<String> = None;
    let mut decode_addr: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = Some(parse("--model", &args, &mut i)?);
            }
            "--vocab" => {
                vocab_path = Some(parse("--vocab", &args, &mut i)?);
            }
            "--random" => {
                random = true;
                i += 1;
            }
            "--config" => {
                config_path = parse("--config", &args, &mut i)?;
            }
            "--addr" => {
                addr = parse("--addr", &args, &mut i)?;
            }
            "--seed" => seed = parse("--seed", &args, &mut i)?,
            "--temperature" => temperature = parse("--temperature", &args, &mut i)?,
            "--top-k" => top_k = parse("--top-k", &args, &mut i)?,
            "--top-p" => top_p = parse("--top-p", &args, &mut i)?,
            "--repetition-penalty" => {
                repetition_penalty = parse("--repetition-penalty", &args, &mut i)?
            }
            "--block-size" => sched.block_size = parse("--block-size", &args, &mut i)?,
            "--max-active" => sched.max_active = parse("--max-active", &args, &mut i)?,
            "--prefix-cache-entries" => {
                sched.prefix_cache_entries = parse("--prefix-cache-entries", &args, &mut i)?
            }
            "--prefix-cache-tokens" => {
                sched.prefix_cache_max_tokens = parse("--prefix-cache-tokens", &args, &mut i)?
            }
            "--max-new-limit" => sched.max_new_limit = parse("--max-new-limit", &args, &mut i)?,
            "--max-body-bytes" => max_body_bytes = parse("--max-body-bytes", &args, &mut i)?,
            "--max-header-bytes" => max_header_bytes = parse("--max-header-bytes", &args, &mut i)?,
            "--max-connections" => max_connections = parse("--max-connections", &args, &mut i)?,
            "--max-error-drain" => max_error_drain = parse("--max-error-drain", &args, &mut i)?,
            "--request-timeout-secs" => {
                request_timeout_secs = parse("--request-timeout-secs", &args, &mut i)?
            }
            "--write-timeout-secs" => {
                write_timeout_secs = parse("--write-timeout-secs", &args, &mut i)?
            }
            "--model-id" => model_id = parse("--model-id", &args, &mut i)?,
            "--default-max-tokens" => {
                default_max_tokens = parse("--default-max-tokens", &args, &mut i)?
            }
            "--api-key" => api_key = Some(parse("--api-key", &args, &mut i)?),
            "--api-key-env" => api_key_env = Some(parse("--api-key-env", &args, &mut i)?),
            "--prefill-addr" => {
                prefill_addr = Some(parse("--prefill-addr", &args, &mut i)?);
            }
            "--decode-addr" => {
                decode_addr = Some(parse("--decode-addr", &args, &mut i)?);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if max_header_bytes == 0
        || max_connections == 0
        || request_timeout_secs == 0
        || write_timeout_secs == 0
    {
        return Err(
            "header/connection/timeout limits must be > 0 (use --max-body-bytes for body size)"
                .into(),
        );
    }
    if model_id.trim().is_empty() {
        return Err("--model-id must not be empty".into());
    }
    if api_key.is_some() && api_key_env.is_some() {
        return Err("use only one of --api-key or --api-key-env".into());
    }
    let resolved_api_key = match (api_key, api_key_env) {
        (Some(k), None) => {
            if k.is_empty() || k.chars().any(char::is_control) {
                return Err("--api-key must be non-empty without control characters".into());
            }
            Some(k)
        }
        (None, Some(var)) => {
            let var = var.trim();
            if var.is_empty() || var.contains(['=', '\0', '\r', '\n']) {
                return Err("--api-key-env must name a valid environment variable".into());
            }
            let value =
                std::env::var(var).map_err(|_| format!("environment variable {var} is not set"))?;
            if value.is_empty() || value.chars().any(char::is_control) {
                return Err(format!(
                    "environment variable {var} must be non-empty without control characters"
                ));
            }
            Some(value)
        }
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!(),
    };
    let server_cfg = || ServerConfig {
        max_body_bytes,
        max_header_bytes,
        max_concurrent_connections: max_connections,
        max_error_drain,
        request_read_timeout: std::time::Duration::from_secs(request_timeout_secs),
        write_timeout: std::time::Duration::from_secs(write_timeout_secs),
        model_id: model_id.clone(),
        default_max_tokens,
        api_key: resolved_api_key.clone(),
    };
    if prefill_addr.is_some() || decode_addr.is_some() {
        let (Some(prefill_addr), Some(decode_addr)) = (prefill_addr, decode_addr) else {
            return Err("--prefill-addr and --decode-addr must be given together".into());
        };
        let cfg = if let Some(path) = &model_path {
            let file = ModelFile::open(path).map_err(|e| format!("model load failed: {e}"))?;
            ModelConfig::from_toml_str(&file.config).map_err(|e| e.to_string())?
        } else {
            let src = std::fs::read_to_string(&config_path)
                .map_err(|e| format!("cannot read config {config_path}: {e}"))?;
            ModelConfig::from_toml_str(&src).map_err(|e| e.to_string())?
        };
        let vocab = match &vocab_path {
            Some(path) => BpeVocab::load(path).map_err(|e| format!("vocab load failed: {e}"))?,
            None => BpeVocab::base(),
        };
        fn parse_addrs(flag: &str, list: &str) -> Result<Vec<std::net::SocketAddr>, String> {
            let mut out = Vec::new();
            for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let addr: std::net::SocketAddr = part
                    .parse()
                    .map_err(|_| format!("invalid {flag}: {part}"))?;
                out.push(addr);
            }
            if out.is_empty() {
                return Err(format!("{flag} requires at least one HOST:PORT"));
            }
            Ok(out)
        }
        let prefill = parse_addrs("--prefill-addr", &prefill_addr)?;
        let decode = parse_addrs("--decode-addr", &decode_addr)?;
        let prefill_desc: Vec<String> = prefill.iter().map(|a| a.to_string()).collect();
        let decode_desc: Vec<String> = decode.iter().map(|a| a.to_string()).collect();
        let router = Arc::new(
            DisaggRouter::with_replicas(prefill, decode)
                .map_err(|e| format!("invalid worker addresses: {e}"))?
                .with_max_new_limit(sched.max_new_limit)
                .with_bos_id(if cfg.vocab_size > 256 { 256 } else { 0 }),
        );
        let block_size = sched.block_size;
        let handle = Server::start_remote(
            &addr,
            cfg,
            Arc::new(vocab),
            router,
            block_size,
            server_cfg(),
        )
        .map_err(|e| format!("failed to start server on {addr}: {e}"))?;
        println!(
            "0z-server (disagg router) listening on http://{} -> prefill [{}] decode [{}] (block_size={block_size})",
            handle.addr(),
            prefill_desc.join(", "),
            decode_desc.join(", ")
        );
        loop {
            std::thread::park();
        }
    }
    let model = if let Some(path) = &model_path {
        let file = ModelFile::open(path).map_err(|e| format!("model load failed: {e}"))?;
        let cfg = ModelConfig::from_toml_str(&file.config).map_err(|e| e.to_string())?;
        let weights = Weights::from_model_file_with_config(&file, &cfg)
            .map_err(|e| format!("weight load failed: {e}"))?;
        Model::new(cfg, weights)
    } else if random {
        let src = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("cannot read config {config_path}: {e}"))?;
        let cfg = ModelConfig::from_toml_str(&src).map_err(|e| e.to_string())?;
        let mut rng = Rng::new(seed);
        let weights = Weights::random(&cfg, &mut rng);
        Model::new(cfg, weights)
    } else {
        return Err("specify --random (tiny test model) or --model <file.0z>".to_string());
    };
    let vocab = match &vocab_path {
        Some(path) => BpeVocab::load(path).map_err(|e| format!("vocab load failed: {e}"))?,
        None => BpeVocab::base(),
    };
    let sampler = SamplerConfig {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        seed,
    };
    sampler.validate()?;
    let block_size = sched.block_size;
    let max_active = sched.max_active;
    let handle = Server::start(
        &addr,
        Arc::new(model),
        Arc::new(vocab),
        sampler,
        sched,
        server_cfg(),
    )
    .map_err(|e| format!("failed to start server on {addr}: {e}"))?;
    println!(
        "0z-server listening on http://{} (block_size={block_size}, max_active={max_active})",
        handle.addr()
    );
    loop {
        std::thread::park();
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}\n{USAGE}");
        std::process::exit(2);
    }
}
