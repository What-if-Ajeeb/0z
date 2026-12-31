//! `0z econ` — cluster economics calculator from a benchmark report.

use zero_econ::{parse_json, BenchReport, Cluster, EconReport, Slo, Workload};

use super::train::atomic_write;

const USAGE: &str = "\
usage: 0z econ --report FILE.json [--prompt-tokens N] [--output-tokens N]
               [--ttft-ms F] [--tpot-ms F] [--gpu-usd-hour F] [--gpus N]
               [--kv-bandwidth-gbps F] [--kv-latency-ms F] [--out FILE.json]";

struct Args {
    report: Option<String>,
    workload: Workload,
    slo: Slo,
    cluster: Cluster,
    out: Option<String>,
}

fn parse(raw: &[String]) -> Result<Args, String> {
    let mut a = Args {
        report: None,
        workload: Workload::default(),
        slo: Slo::default(),
        cluster: Cluster::default(),
        out: None,
    };
    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let val = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            raw.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        let f = |s: String, name: &str| -> Result<f64, String> {
            s.parse::<f64>().map_err(|_| format!("invalid {name}: {s}"))
        };
        match flag {
            "--report" => a.report = Some(val(&mut i)?),
            "--prompt-tokens" => {
                a.workload.prompt_tokens = val(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --prompt-tokens".to_string())?;
            }
            "--output-tokens" => {
                a.workload.output_tokens = val(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --output-tokens".to_string())?;
            }
            "--ttft-ms" => a.slo.ttft_ms = f(val(&mut i)?, "--ttft-ms")?,
            "--tpot-ms" => a.slo.tpot_ms = f(val(&mut i)?, "--tpot-ms")?,
            "--gpu-usd-hour" => a.cluster.gpu_usd_per_hour = f(val(&mut i)?, "--gpu-usd-hour")?,
            "--gpus" => {
                a.cluster.gpus = val(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --gpus".to_string())?;
            }
            "--kv-bandwidth-gbps" => {
                a.cluster.kv_bandwidth_gbps = f(val(&mut i)?, "--kv-bandwidth-gbps")?
            }
            "--kv-latency-ms" => a.cluster.kv_latency_ms = f(val(&mut i)?, "--kv-latency-ms")?,
            "--out" => a.out = Some(val(&mut i)?),
            "-h" | "--help" => return Err("help".into()),
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(a)
}

pub fn run(args: &[String]) -> i32 {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            if e != "help" {
                eprintln!("{e}");
            }
            eprintln!("{USAGE}");
            return if e == "help" { 0 } else { 2 };
        }
    };
    let Some(path) = &a.report else {
        eprintln!("--report is required\n{USAGE}");
        return 2;
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            return 1;
        }
    };
    let value = match parse_json(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bad report JSON: {e}");
            return 1;
        }
    };
    let bench = match BenchReport::from_json(&value) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("bad benchmark report: {e}");
            return 1;
        }
    };
    let report = match EconReport::analyze(&bench, &a.workload, &a.slo, &a.cluster) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("economics failed: {e}");
            return 1;
        }
    };
    print!("{}", report.render_text());
    if let Some(out) = &a.out {
        let json = report.to_json().to_json_string();
        let contents = format!("{json}\n");
        if let Err(e) = atomic_write(out, contents.as_bytes()) {
            eprintln!("cannot write {out}: {e}");
            return 1;
        }
        println!("econ: wrote {out}");
    }
    0
}
