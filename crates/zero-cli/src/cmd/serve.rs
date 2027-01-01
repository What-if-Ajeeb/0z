//! `0z serve` — expose the local model through the zero-server HTTP API.

use std::sync::Arc;
use std::time::Duration;

use zero_infer::SamplerConfig;
use zero_server::http::ServerConfig;
use zero_server::scheduler::SchedulerConfig;
use zero_server::Server;

use super::common::{load_model, ModelArgs};

const USAGE: &str = "\
usage: 0z serve (--random [--config FILE] | --model FILE.0z) [--vocab FILE]
                [--addr HOST:PORT] [--model-id ID]
                [--api-key KEY | --api-key-env ENV]
                [--seed N] [--temperature F] [--top-k N] [--top-p F]
                [--repetition-penalty F] [--block-size N] [--max-active N]
                [--prefix-cache-entries N] [--prefix-cache-tokens N]
                [--max-new-limit N] [--default-max-tokens N]
                [--max-body-bytes N] [--max-header-bytes N]
                [--max-connections N] [--max-error-drain N]
                [--request-timeout-secs N] [--write-timeout-secs N]

Endpoints (OpenAI-compatible):
  GET  /                      Web UI
  GET  /health, /stats, /v1/models
  POST /v1/chat/completions   messages + sampling, optional stream/thinking
  POST /v1/completions        prompt/prompt_ids + sampling, optional stream
  POST /v1/tokenize, /v1/detokenize
";

fn parse<T: std::str::FromStr>(flag: &str, args: &[String], i: &mut usize) -> Result<T, String> {
    let v = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *i += 2;
    v.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn validate_api_key(flag: &str, value: &str) -> Result<String, String> {
    if value.is_empty() || value.chars().any(|c| c.is_control()) {
        return Err(format!(
            "{flag} must be non-empty and must not contain control characters"
        ));
    }
    Ok(value.to_string())
}

fn is_loopback_bind(addr: &str) -> bool {
    let host = if let Some(rest) = addr.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr)
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn run_inner(args: &[String]) -> Result<(), (i32, String)> {
    let mut model_args = ModelArgs::default();
    let mut addr = "127.0.0.1:8080".to_string();
    let mut api_key: Option<String> = None;
    let mut api_key_env: Option<String> = None;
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

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_args.model = Some(parse("--model", args, &mut i).map_err(usage_err)?)
            }
            "--vocab" => {
                model_args.vocab = Some(parse("--vocab", args, &mut i).map_err(usage_err)?)
            }
            "--random" => {
                model_args.random = true;
                i += 1;
            }
            "--config" => model_args.config = parse("--config", args, &mut i).map_err(usage_err)?,
            "--seed" => model_args.seed = parse("--seed", args, &mut i).map_err(usage_err)?,
            "--temperature" => {
                model_args.temperature = parse("--temperature", args, &mut i).map_err(usage_err)?
            }
            "--top-k" => model_args.top_k = parse("--top-k", args, &mut i).map_err(usage_err)?,
            "--top-p" => model_args.top_p = parse("--top-p", args, &mut i).map_err(usage_err)?,
            "--repetition-penalty" => {
                model_args.repetition_penalty =
                    parse("--repetition-penalty", args, &mut i).map_err(usage_err)?
            }
            "--addr" => addr = parse("--addr", args, &mut i).map_err(usage_err)?,
            "--api-key" => api_key = Some(parse("--api-key", args, &mut i).map_err(usage_err)?),
            "--api-key-env" => {
                api_key_env = Some(parse("--api-key-env", args, &mut i).map_err(usage_err)?)
            }
            "--model-id" => model_id = parse("--model-id", args, &mut i).map_err(usage_err)?,
            "--block-size" => {
                sched.block_size = parse("--block-size", args, &mut i).map_err(usage_err)?
            }
            "--max-active" => {
                sched.max_active = parse("--max-active", args, &mut i).map_err(usage_err)?
            }
            "--prefix-cache-entries" => {
                sched.prefix_cache_entries =
                    parse("--prefix-cache-entries", args, &mut i).map_err(usage_err)?
            }
            "--prefix-cache-tokens" => {
                sched.prefix_cache_max_tokens =
                    parse("--prefix-cache-tokens", args, &mut i).map_err(usage_err)?
            }
            "--max-new-limit" => {
                sched.max_new_limit = parse("--max-new-limit", args, &mut i).map_err(usage_err)?
            }
            "--default-max-tokens" => {
                default_max_tokens =
                    parse("--default-max-tokens", args, &mut i).map_err(usage_err)?
            }
            "--max-body-bytes" => {
                max_body_bytes = parse("--max-body-bytes", args, &mut i).map_err(usage_err)?
            }
            "--max-header-bytes" => {
                max_header_bytes = parse("--max-header-bytes", args, &mut i).map_err(usage_err)?
            }
            "--max-connections" => {
                max_connections = parse("--max-connections", args, &mut i).map_err(usage_err)?
            }
            "--max-error-drain" => {
                max_error_drain = parse("--max-error-drain", args, &mut i).map_err(usage_err)?
            }
            "--request-timeout-secs" => {
                request_timeout_secs =
                    parse("--request-timeout-secs", args, &mut i).map_err(usage_err)?
            }
            "--write-timeout-secs" => {
                write_timeout_secs =
                    parse("--write-timeout-secs", args, &mut i).map_err(usage_err)?
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => {
                return Err((2, format!("unknown argument: {other}\n{USAGE}")));
            }
        }
    }

    if max_header_bytes == 0
        || max_connections == 0
        || request_timeout_secs == 0
        || write_timeout_secs == 0
        || default_max_tokens == 0
        || sched.max_new_limit == 0
    {
        return Err((
            2,
            format!(
                "limits must be > 0 (header/connection/timeout/default-max-tokens/max-new-limit)\n{USAGE}"
            ),
        ));
    }
    if model_id.trim().is_empty() {
        return Err((2, format!("--model-id must not be empty\n{USAGE}")));
    }
    if api_key.is_some() && api_key_env.is_some() {
        return Err((
            2,
            format!("use only one of --api-key or --api-key-env\n{USAGE}"),
        ));
    }
    let resolved_key = match (api_key, api_key_env) {
        (Some(key), None) => Some(validate_api_key("--api-key", &key).map_err(usage_err)?),
        (None, Some(var)) => {
            let var = var.trim();
            if var.is_empty() || var.contains(['=', '\0', '\r', '\n']) {
                return Err((
                    2,
                    format!("--api-key-env must name a valid environment variable\n{USAGE}"),
                ));
            }
            let value = std::env::var(var)
                .map_err(|_| (2, format!("environment variable {var} is not set\n{USAGE}")))?;
            Some(
                validate_api_key(&format!("environment variable {var}"), &value)
                    .map_err(|e| (2, format!("{e}\n{USAGE}")))?,
            )
        }
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!(),
    };

    let (model, vocab) = load_model(&model_args).map_err(usage_err)?;
    if !is_loopback_bind(&addr) && resolved_key.is_none() {
        eprintln!(
            "warning: binding {addr} is not loopback and no API key is set; use --api-key-env ENV to require authentication"
        );
    }
    let sampler = SamplerConfig {
        temperature: model_args.temperature,
        top_k: model_args.top_k,
        top_p: model_args.top_p,
        repetition_penalty: model_args.repetition_penalty,
        seed: model_args.seed,
    };
    if let Err(e) = sampler.validate() {
        return Err((2, format!("invalid sampler config: {e}\n{USAGE}")));
    }
    let server_cfg = ServerConfig {
        max_body_bytes,
        max_header_bytes,
        max_concurrent_connections: max_connections,
        max_error_drain,
        request_read_timeout: Duration::from_secs(request_timeout_secs),
        write_timeout: Duration::from_secs(write_timeout_secs),
        model_id,
        default_max_tokens,
        api_key: resolved_key,
    };
    let block_size = sched.block_size.max(1);
    let max_active = sched.max_active.max(1);
    let auth = if server_cfg.api_key.is_some() {
        "API key required"
    } else {
        "no API key"
    };
    let handle = Server::start(
        &addr,
        Arc::new(model),
        Arc::new(vocab),
        sampler,
        sched,
        server_cfg,
    )
    .map_err(|e| (1, format!("failed to start server on {addr}: {e}")))?;
    println!(
        "0z serve listening on http://{} (block_size={block_size}, max_active={max_active}, {auth})",
        handle.addr()
    );
    println!("Web UI: http://{}/", handle.addr());
    println!(
        "API:    http://{}/v1/chat/completions (OpenAI-compatible)",
        handle.addr()
    );
    // Keep the handle (and server thread) alive until interrupted.
    loop {
        std::thread::park();
    }
}

fn usage_err(e: String) -> (i32, String) {
    (2, format!("{e}\n{USAGE}"))
}

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err((code, msg)) => {
            eprintln!("{msg}");
            code
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_detection_matches_bind_hosts() {
        assert!(is_loopback_bind("127.0.0.1:8080"));
        assert!(is_loopback_bind("localhost:8080"));
        assert!(is_loopback_bind("[::1]:8080"));
        assert!(!is_loopback_bind("0.0.0.0:8080"));
        assert!(!is_loopback_bind("192.168.1.5:8080"));
    }

    #[test]
    fn api_key_validation_rejects_empty_and_control_chars() {
        assert!(validate_api_key("--api-key", "secret").is_ok());
        assert!(validate_api_key("--api-key", "").is_err());
        assert!(validate_api_key("--api-key", "bad\nkey").is_err());
    }
}
