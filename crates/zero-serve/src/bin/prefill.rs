//! `0z-prefill` — standalone TCP prefill worker (`0ZPREQ`/`0ZPRSP` RPC).

use std::sync::Arc;

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_infer::SamplerConfig;
use zero_model::{Model, Weights};
use zero_serve::{spawn_prefill_service_with_config, RpcConfig};

const USAGE: &str = "usage: 0z-prefill (--random [--config FILE] | --model FILE.0z)
                     [--addr HOST:PORT] [--block-size N] [--seed N]
                     [--temperature F] [--top-k N] [--top-p F] [--repetition-penalty F]
                     [--max-message-bytes N] [--max-connections N]
                     [--io-timeout-secs N] [--message-deadline-secs N]";

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}\n{USAGE}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let s = SamplerConfig::default();
    let mut model_path = None;
    let mut random = false;
    let mut config_path = "configs/model/0z-tiny.toml".to_string();
    let mut addr = "127.0.0.1:9101".to_string();
    let mut block_size = 16usize;
    let mut rpc = RpcConfig::default();
    let mut seed = s.seed;
    let mut temperature = s.temperature;
    let mut top_k = s.top_k;
    let mut top_p = s.top_p;
    let mut repetition_penalty = s.repetition_penalty;
    let mut i = 0;
    let val = |i: &mut usize, flag: &str| -> Result<String, String> {
        let v = args
            .get(*i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?
            .clone();
        *i += 2;
        Ok(v)
    };
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = Some(val(&mut i, "--model")?),
            "--random" => {
                random = true;
                i += 1;
            }
            "--config" => config_path = val(&mut i, "--config")?,
            "--addr" => addr = val(&mut i, "--addr")?,
            "--block-size" => {
                block_size = val(&mut i, "--block-size")?
                    .parse()
                    .map_err(|_| "bad block size")?
            }
            "--seed" => seed = val(&mut i, "--seed")?.parse().map_err(|_| "bad seed")?,
            "--temperature" => {
                temperature = val(&mut i, "--temperature")?
                    .parse()
                    .map_err(|_| "bad temperature")?
            }
            "--top-k" => top_k = val(&mut i, "--top-k")?.parse().map_err(|_| "bad top-k")?,
            "--top-p" => top_p = val(&mut i, "--top-p")?.parse().map_err(|_| "bad top-p")?,
            "--repetition-penalty" => {
                repetition_penalty = val(&mut i, "--repetition-penalty")?
                    .parse()
                    .map_err(|_| "bad repetition penalty")?
            }
            "--max-message-bytes" => {
                rpc.max_message_bytes = val(&mut i, "--max-message-bytes")?
                    .parse()
                    .map_err(|_| "bad max message bytes")?
            }
            "--max-connections" => {
                rpc.max_connections = val(&mut i, "--max-connections")?
                    .parse()
                    .map_err(|_| "bad max connections")?
            }
            "--io-timeout-secs" => {
                let secs: u64 = val(&mut i, "--io-timeout-secs")?
                    .parse()
                    .map_err(|_| "bad io timeout")?;
                if secs == 0 {
                    return Err("--io-timeout-secs must be > 0".into());
                }
                rpc.io_timeout = std::time::Duration::from_secs(secs);
            }
            "--message-deadline-secs" => {
                let secs: u64 = val(&mut i, "--message-deadline-secs")?
                    .parse()
                    .map_err(|_| "bad message deadline")?;
                if secs == 0 {
                    return Err("--message-deadline-secs must be > 0".into());
                }
                rpc.message_deadline = std::time::Duration::from_secs(secs);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}")),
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
        Model::new(cfg.clone(), Weights::random(&cfg, &mut rng))
    } else {
        return Err("specify --random or --model".into());
    };
    let sampler = SamplerConfig {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        seed,
    };
    sampler.validate()?;
    if rpc.max_connections == 0 || rpc.max_message_bytes == 0 {
        return Err("--max-connections and --max-message-bytes must be > 0".into());
    }
    let handle =
        spawn_prefill_service_with_config(&addr, Arc::new(model), sampler, block_size, rpc)
            .map_err(|e| format!("failed to bind {addr}: {e}"))?;
    println!(
        "0z-prefill listening on {} (block_size={block_size})",
        handle.addr()
    );
    loop {
        std::thread::park();
    }
}
