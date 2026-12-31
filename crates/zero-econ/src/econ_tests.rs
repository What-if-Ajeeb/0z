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
