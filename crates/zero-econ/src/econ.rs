//! Cluster economics: from one measured prefill/decode stream derive per-token
//! cost, SLO attainment, bottleneck mix and the optimal prefill:decode GPU
//! split for a multi-GPU cluster.
//!
//! Model assumptions (explicit, so numbers are interpretable):
//! - Single-stream prefill and decode throughputs come from a `BenchReport`
//!   (measured on a CPU reference engine or a GPU run).
//! - In the steady state, prefill and decode work add linearly in GPU-seconds
//!   and both pools process one request stream at a time. Therefore a
//!   disaggregated split has the same raw GPU-seconds cost as a single pool;
//!   the benefit of disaggregation is independent scaling and SLO isolation,
//!   and its extra cost is KV transfer latency/bandwidth.
//! - KV transfer moves the prompt KV cache once from prefill to decode worker.

use crate::bench::BenchReport;
use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct Workload {
    pub prompt_tokens: usize,
    pub output_tokens: usize,
}

impl Default for Workload {
    fn default() -> Self {
        Workload {
            prompt_tokens: 512,
            output_tokens: 256,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Slo {
    pub ttft_ms: f64,
    pub tpot_ms: f64,
}

impl Default for Slo {
    fn default() -> Self {
        Slo {
            ttft_ms: 1000.0,
            tpot_ms: 50.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Cluster {
    pub gpu_usd_per_hour: f64,
    pub gpus: usize,
    /// Inter-node KV transfer bandwidth in GB/s (decimal, e.g. 25 = 200 Gbps).
    pub kv_bandwidth_gbps: f64,
    /// Fixed per-transfer latency in ms (connection/RDMA setup, hops).
    pub kv_latency_ms: f64,
}

impl Default for Cluster {
    fn default() -> Self {
        Cluster {
            gpu_usd_per_hour: 2.5,
            gpus: 1,
            kv_bandwidth_gbps: 25.0,
            kv_latency_ms: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EconReport {
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub prefill_tps_per_gpu: f64,
    pub decode_tps_per_gpu: f64,
    pub single_stream_ttft_ms: f64,
    pub single_stream_tpot_ms: f64,
    pub single_stream_request_ms: f64,
    pub prefill_gpu_sec_per_request: f64,
    pub decode_gpu_sec_per_request: f64,
    pub gpu_sec_per_request: f64,
    pub requests_per_hour_per_gpu: f64,
    pub cost_per_1m_input_tokens_usd: f64,
    pub cost_per_1m_output_tokens_usd: f64,
    pub cost_per_1m_requests_usd: f64,
    pub prefill_gpu_share: f64,
    pub decode_gpu_share: f64,
    pub cluster_prefill_gpus: f64,
    pub cluster_decode_gpus: f64,
    pub cluster_requests_per_hour: f64,
    pub kv_bytes_per_request: f64,
    pub kv_transfer_ms: f64,
    pub disagg_ttft_ms: f64,
    pub disagg_raw_cost_ratio: f64,
    pub ttft_meets_slo: bool,
    pub tpot_meets_slo: bool,
    pub disagg_ttft_meets_slo: bool,
    pub bottleneck: String,
    pub verdict: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EconError(pub String);

impl std::fmt::Display for EconError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for EconError {}

fn positive(name: &str, v: f64) -> Result<f64, EconError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(EconError(format!(
            "{name} must be a positive finite number, got {v}"
        )))
    }
}

impl EconReport {
    pub fn analyze(
        bench: &BenchReport,
        workload: &Workload,
        slo: &Slo,
        cluster: &Cluster,
    ) -> Result<Self, EconError> {
        if workload.prompt_tokens == 0 || workload.output_tokens == 0 {
            return Err(EconError(
                "prompt_tokens and output_tokens must be > 0".into(),
            ));
        }
        if cluster.gpus == 0 {
            return Err(EconError("gpus must be > 0".into()));
        }
        let prefill_tps = positive("prefill_tokens_per_sec", bench.prefill_tokens_per_sec)?;
        let decode_tps = positive("decode_tokens_per_sec", bench.decode_tokens_per_sec)?;
        let price = positive("gpu_usd_per_hour", cluster.gpu_usd_per_hour)?;
        let cost_per_gpu_sec = price / 3600.0;

        let p = workload.prompt_tokens as f64;
        let d = workload.output_tokens as f64;
        let prefill_sec = p / prefill_tps;
        let decode_sec = d / decode_tps;
        let prefill_gpu_sec = prefill_sec;
        let decode_gpu_sec = decode_sec;
        let gpu_sec = prefill_gpu_sec + decode_gpu_sec;

        let ttft_ms = prefill_sec * 1000.0;
        let tpot_ms = 1000.0 / decode_tps;
        let request_ms = gpu_sec * 1000.0;
        let requests_per_hour_per_gpu = 3600.0 / gpu_sec;
        let cost_per_1m_input = 1e6 * cost_per_gpu_sec / prefill_tps;
        let cost_per_1m_output = 1e6 * cost_per_gpu_sec / decode_tps;
        let cost_per_1m_requests = 1e6 * gpu_sec * cost_per_gpu_sec;

        let prefill_share = prefill_gpu_sec / gpu_sec;
        let decode_share = decode_gpu_sec / gpu_sec;
        let n = cluster.gpus as f64;
        let prefill_gpus = n * prefill_share;
        let decode_gpus = n * decode_share;
        let cluster_requests_per_hour = requests_per_hour_per_gpu * n;

        // KV cache bytes for the prompt (2 * K/V), transferred once.
        let kv_bytes = p * bench.kv_bytes_per_token;
        let bw = if cluster.kv_bandwidth_gbps > 0.0 && cluster.kv_bandwidth_gbps.is_finite() {
            cluster.kv_bandwidth_gbps
        } else {
            return Err(EconError("kv_bandwidth_gbps must be > 0".into()));
        };
        let kv_latency = if cluster.kv_latency_ms >= 0.0 && cluster.kv_latency_ms.is_finite() {
            cluster.kv_latency_ms
        } else {
            return Err(EconError("kv_latency_ms must be >= 0".into()));
        };
        let transfer_ms = kv_bytes / (bw * 1e9) * 1000.0;
        let kv_transfer_ms = transfer_ms + kv_latency;
        let disagg_ttft_ms = ttft_ms + kv_transfer_ms;

        let ttft_meets = ttft_ms <= slo.ttft_ms;
        let tpot_meets = tpot_ms <= slo.tpot_ms;
        let disagg_meets = disagg_ttft_ms <= slo.ttft_ms;

        let bottleneck = if (prefill_gpu_sec - decode_gpu_sec).abs() <= 0.05 * gpu_sec {
            "balanced"
        } else if prefill_gpu_sec > decode_gpu_sec {
            "prefill"
        } else {
            "decode"
        }
        .to_string();

        let verdict = if !ttft_meets && !tpot_meets {
            "both_slo_violated"
        } else if !ttft_meets {
            "prefill_slo_violated"
        } else if !tpot_meets {
            "decode_slo_violated"
        } else if !disagg_meets {
            "kv_transfer_breaks_ttft"
        } else {
            "single_pool_sufficient"
        }
        .to_string();

        let mut notes = vec![
            "raw GPU-seconds are split-invariant in this model; the same total GPU cost is paid whether pooled or disaggregated".to_string(),
            format!(
                "prefill:decode GPU split {:.3}:{:.3} ({} GPUs -> {:.2} prefill + {:.2} decode)",
                prefill_share,
                decode_share,
                cluster.gpus,
                prefill_gpus,
                decode_gpus
            ),
            format!(
                "KV transfer of {:.2} MB per request costs {:.3} ms at {:.1} GB/s + {:.3} ms latency",
                kv_bytes / 1e6,
                transfer_ms,
                bw,
                kv_latency
            ),
        ];
        if !disagg_meets && ttft_meets {
            notes.push(
                "KV transfer pushes disaggregated TTFT over SLO; keep prefill/decode co-located or use faster interconnect / KV quantization".into(),
            );
        }
        if !tpot_meets {
            notes.push(
                "single-stream decode TPOT exceeds SLO; disaggregation does not change per-token decode speed, need batching/optimized decode kernels".into(),
            );
        }

        Ok(EconReport {
            prompt_tokens: workload.prompt_tokens,
            output_tokens: workload.output_tokens,
            prefill_tps_per_gpu: prefill_tps,
            decode_tps_per_gpu: decode_tps,
            single_stream_ttft_ms: ttft_ms,
            single_stream_tpot_ms: tpot_ms,
            single_stream_request_ms: request_ms,
            prefill_gpu_sec_per_request: prefill_gpu_sec,
            decode_gpu_sec_per_request: decode_gpu_sec,
            gpu_sec_per_request: gpu_sec,
            requests_per_hour_per_gpu,
            cost_per_1m_input_tokens_usd: cost_per_1m_input,
            cost_per_1m_output_tokens_usd: cost_per_1m_output,
            cost_per_1m_requests_usd: cost_per_1m_requests,
            prefill_gpu_share: prefill_share,
            decode_gpu_share: decode_share,
            cluster_prefill_gpus: prefill_gpus,
            cluster_decode_gpus: decode_gpus,
            cluster_requests_per_hour,
            kv_bytes_per_request: kv_bytes,
            kv_transfer_ms,
            disagg_ttft_ms,
            disagg_raw_cost_ratio: 1.0,
            ttft_meets_slo: ttft_meets,
            tpot_meets_slo: tpot_meets,
            disagg_ttft_meets_slo: disagg_meets,
            bottleneck,
            verdict,
            notes,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        let num = |v: f64| JsonValue::Number(v);
        JsonValue::Object(vec![
            ("kind".into(), JsonValue::String("0z.econ.v1".into())),
            (
                "prompt_tokens".into(),
                JsonValue::Number(self.prompt_tokens as f64),
            ),
            (
                "output_tokens".into(),
                JsonValue::Number(self.output_tokens as f64),
            ),
            (
                "prefill_tokens_per_sec_per_gpu".into(),
                num(self.prefill_tps_per_gpu),
            ),
            (
                "decode_tokens_per_sec_per_gpu".into(),
                num(self.decode_tps_per_gpu),
            ),
            (
                "single_stream_ttft_ms".into(),
                num(self.single_stream_ttft_ms),
            ),
            (
                "single_stream_tpot_ms".into(),
                num(self.single_stream_tpot_ms),
            ),
            (
                "single_stream_request_ms".into(),
                num(self.single_stream_request_ms),
            ),
            (
                "prefill_gpu_sec_per_request".into(),
                num(self.prefill_gpu_sec_per_request),
            ),
            (
                "decode_gpu_sec_per_request".into(),
                num(self.decode_gpu_sec_per_request),
            ),
            ("gpu_sec_per_request".into(), num(self.gpu_sec_per_request)),
            (
                "requests_per_hour_per_gpu".into(),
                num(self.requests_per_hour_per_gpu),
            ),
            (
                "cost_per_1m_input_tokens_usd".into(),
                num(self.cost_per_1m_input_tokens_usd),
            ),
            (
                "cost_per_1m_output_tokens_usd".into(),
                num(self.cost_per_1m_output_tokens_usd),
            ),
            (
                "cost_per_1m_requests_usd".into(),
                num(self.cost_per_1m_requests_usd),
            ),
            ("prefill_gpu_share".into(), num(self.prefill_gpu_share)),
            ("decode_gpu_share".into(), num(self.decode_gpu_share)),
            (
                "cluster_prefill_gpus".into(),
                num(self.cluster_prefill_gpus),
            ),
            ("cluster_decode_gpus".into(), num(self.cluster_decode_gpus)),
            (
                "cluster_requests_per_hour".into(),
                num(self.cluster_requests_per_hour),
            ),
            (
                "kv_bytes_per_request".into(),
                num(self.kv_bytes_per_request),
            ),
            ("kv_transfer_ms".into(), num(self.kv_transfer_ms)),
            ("disagg_ttft_ms".into(), num(self.disagg_ttft_ms)),
            (
                "disagg_raw_cost_ratio".into(),
                num(self.disagg_raw_cost_ratio),
            ),
            (
                "ttft_meets_slo".into(),
                JsonValue::Bool(self.ttft_meets_slo),
            ),
            (
                "tpot_meets_slo".into(),
                JsonValue::Bool(self.tpot_meets_slo),
            ),
            (
                "disagg_ttft_meets_slo".into(),
                JsonValue::Bool(self.disagg_ttft_meets_slo),
            ),
            (
                "bottleneck".into(),
                JsonValue::String(self.bottleneck.clone()),
            ),
            ("verdict".into(), JsonValue::String(self.verdict.clone())),
            (
                "notes".into(),
                JsonValue::Array(self.notes.iter().cloned().map(JsonValue::String).collect()),
            ),
        ])
    }

    pub fn render_text(&self) -> String {
        let mut out = String::new();
        out.push_str("0z cluster economics (single-stream model)\n");
        out.push_str(&format!(
            "workload: prompt={} tok, output={} tok\n",
            self.prompt_tokens, self.output_tokens
        ));
        out.push_str(&format!(
            "measured/assumed per GPU: prefill {:.1} tok/s, decode {:.2} tok/s\n",
            self.prefill_tps_per_gpu, self.decode_tps_per_gpu
        ));
        out.push_str(&format!(
            "latency: TTFT {:.2} ms (SLO {}), TPOT {:.2} ms (SLO {})\n",
            self.single_stream_ttft_ms,
            if self.ttft_meets_slo {
                "ok"
            } else {
                "VIOLATED"
            },
            self.single_stream_tpot_ms,
            if self.tpot_meets_slo {
                "ok"
            } else {
                "VIOLATED"
            },
        ));
        out.push_str(&format!(
            "cost: ${:.3}/1M input tok, ${:.3}/1M output tok, ${:.2}/1M requests\n",
            self.cost_per_1m_input_tokens_usd,
            self.cost_per_1m_output_tokens_usd,
            self.cost_per_1m_requests_usd,
        ));
        out.push_str(&format!(
            "capacity: {:.1} req/h per GPU, bottleneck: {}\n",
            self.requests_per_hour_per_gpu, self.bottleneck
        ));
        out.push_str(&format!(
            "split: {:.3}:{:.3} (P:D) = {:.2} prefill + {:.2} decode GPUs; {:.1} req/h cluster\n",
            self.prefill_gpu_share,
            self.decode_gpu_share,
            self.cluster_prefill_gpus,
            self.cluster_decode_gpus,
            self.cluster_requests_per_hour,
        ));
        out.push_str(&format!(
            "KV handoff: {:.2} MB/request, {:.3} ms -> disagg TTFT {:.2} ms ({})\n",
            self.kv_bytes_per_request / 1e6,
            self.kv_transfer_ms,
            self.disagg_ttft_ms,
            if self.disagg_ttft_meets_slo {
                "ok"
            } else {
                "VIOLATED"
            },
        ));
        out.push_str(&format!("verdict: {}\n", self.verdict));
        for note in &self.notes {
            out.push_str(&format!("- {note}\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bench(p_tps: f64, d_tps: f64, kv_per_tok: f64) -> BenchReport {
        BenchReport {
            prompt_tokens: 100,
            decode_tokens: 50,
            prefill_ms: 100.0 / p_tps * 1000.0,
            decode_ms: 50.0 / d_tps * 1000.0,
            prefill_tokens_per_sec: p_tps,
            decode_tokens_per_sec: d_tps,
            ttft_ms: 100.0 / p_tps * 1000.0,
            tpot_ms: 1000.0 / d_tps,
            unique_blocks: 2,
            loops: 2,
            d_model: 64,
            vocab_size: 512,
            n_kv_heads: 2,
            head_dim: 16,
            kv_bytes_per_token: kv_per_tok,
        }
    }

    #[test]
    fn costs_and_split_math() {
        let b = bench(1000.0, 100.0, 256.0);
        let w = Workload {
            prompt_tokens: 500,
            output_tokens: 250,
        };
        let slo = Slo {
            ttft_ms: 1000.0,
            tpot_ms: 50.0,
        };
        let c = Cluster {
            gpu_usd_per_hour: 3.6,
            gpus: 8,
            kv_bandwidth_gbps: 25.0,
            kv_latency_ms: 0.0,
        };
        let r = EconReport::analyze(&b, &w, &slo, &c).unwrap();
        assert!((r.single_stream_ttft_ms - 500.0).abs() < 1e-9);
        assert!((r.single_stream_tpot_ms - 10.0).abs() < 1e-9);
        assert!((r.prefill_gpu_sec_per_request - 0.5).abs() < 1e-9);
        assert!((r.decode_gpu_sec_per_request - 2.5).abs() < 1e-9);
        assert!((r.gpu_sec_per_request - 3.0).abs() < 1e-9);
        assert!((r.requests_per_hour_per_gpu - 1200.0).abs() < 1e-9);
        // $0.001/GPU-sec; 250 output tokens at 100 tps = 2.5 sec -> $0.0025 per req
        // 1M requests = $2500
        assert!((r.cost_per_1m_requests_usd - 3.0 * 0.001 * 1e6).abs() < 1e-6);
        assert!((r.cost_per_1m_output_tokens_usd - 10.0).abs() < 1e-9);
        assert!((r.cost_per_1m_input_tokens_usd - 1.0).abs() < 1e-9);
        assert!((r.prefill_gpu_share - 1.0 / 6.0).abs() < 1e-9);
        assert!((r.decode_gpu_share - 5.0 / 6.0).abs() < 1e-9);
        assert!((r.cluster_prefill_gpus - 8.0 / 6.0).abs() < 1e-9);
        assert!((r.cluster_requests_per_hour - 9600.0).abs() < 1e-9);
        assert_eq!(r.bottleneck, "decode");
        assert_eq!(r.verdict, "single_pool_sufficient");
        assert_eq!(r.disagg_raw_cost_ratio, 1.0);
        // kv: 500 * 256 bytes = 128000 bytes; at 25e9 B/s -> 0.00512 ms
        assert!((r.kv_bytes_per_request - 128000.0).abs() < 1e-6);
        assert!((r.kv_transfer_ms - 0.00512).abs() < 1e-9);
        assert!(r.ttft_meets_slo && r.tpot_meets_slo && r.disagg_ttft_meets_slo);
    }

    #[test]
    fn kv_transfer_can_break_ttft_slo() {
        let b = bench(10000.0, 100.0, 1e6);
        let w = Workload {
            prompt_tokens: 1000,
            output_tokens: 100,
        };
        let slo = Slo {
            ttft_ms: 200.0,
            tpot_ms: 50.0,
        };
        let c = Cluster {
            gpu_usd_per_hour: 2.0,
            gpus: 1,
            kv_bandwidth_gbps: 1.0,
            kv_latency_ms: 50.0,
        };
        let r = EconReport::analyze(&b, &w, &slo, &c).unwrap();
        // prefill 100ms <= 200 SLO; kv 1e9 bytes / 1e9 B/s = 1000ms + 50ms
        assert!(r.ttft_meets_slo);
        assert!(!r.disagg_ttft_meets_slo);
        assert_eq!(r.verdict, "kv_transfer_breaks_ttft");
        assert!(r.kv_transfer_ms > 1000.0);
    }

    #[test]
    fn rejects_bad_inputs() {
        let b = bench(0.0, 100.0, 1.0);
        assert!(EconReport::analyze(
            &b,
            &Workload::default(),
            &Slo::default(),
            &Cluster::default()
        )
        .is_err());
        let b = bench(10.0, 10.0, 1.0);
        let c = Cluster {
            gpus: 0,
            ..Cluster::default()
        };
        assert!(EconReport::analyze(&b, &Workload::default(), &Slo::default(), &c).is_err());
        let c = Cluster {
            kv_bandwidth_gbps: 0.0,
            ..Cluster::default()
        };
        assert!(EconReport::analyze(&b, &Workload::default(), &Slo::default(), &c).is_err());
    }
}
