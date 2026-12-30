use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use zero_core::{ModelConfig, Rng};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_serve::{
    spawn_decode_service, spawn_prefill_service, DecodeClient, DecodeRequest, PrefillClient,
    ServeError, TransportError,
};

fn tiny_model(seed: u64) -> Arc<Model> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Arc::new(Model::new(cfg, weights))
}

fn greedy(seed: u64) -> SamplerConfig {
    SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed }
}

fn run_remote(
    pre: &PrefillClient,
    dec: &DecodeClient,
    request_id: u64,
    prompt: &[u32],
    max_new: usize,
    eos: Option<u32>,
) -> Result<Vec<u32>, ServeError> {
    let (pr, blocks) = pre.prefill(request_id, prompt)?;
    let req = DecodeRequest {
        handle: pr.handle,
        first_token: pr.first_token,
        max_new,
        eos,
        context_tail: pr.context_tail,
    };
    Ok(dec.decode(&req, &blocks)?.tokens)
}

#[test]
fn remote_services_produce_same_tokens_as_single_engine() {
    for block_size in [1usize, 3, 4] {
        let pre_svc = spawn_prefill_service(
            "127.0.0.1:0",
            tiny_model(51),
            greedy(51),
            block_size,
        )
        .unwrap();
        let dec_svc = spawn_decode_service(
            "127.0.0.1:0",
            tiny_model(51),
            greedy(51),
            block_size,
        )
        .unwrap();
        let pre = PrefillClient::new(pre_svc.addr());
        let dec = DecodeClient::new(dec_svc.addr());

        for (i, (prompt, max_new)) in [
            (vec![1u32, 2, 3], 1usize),
            (vec![1, 2, 3], 9),
            (vec![5, 9, 11, 2, 7, 1, 4, 8, 3], 15),
            (vec![4u8 as u32; 6], 20),
        ]
        .into_iter()
        .enumerate()
        {
            let got = run_remote(&pre, &dec, 100 + i as u64, &prompt, max_new, None).unwrap();
            let mut engine = Engine::new((*tiny_model(51)).clone(), greedy(51));
            let expected = engine.generate(&prompt, max_new, None, |_| {}).unwrap();
            assert_eq!(got, expected, "block_size={block_size} prompt={prompt:?}");
        }

        // EOS stops at the same token.
        let prompt = [2u32, 4, 6, 8];
        let mut engine = Engine::new((*tiny_model(51)).clone(), greedy(51));
        let full = engine.generate(&prompt, 20, None, |_| {}).unwrap();
        let eos = full[2];
        let expected = engine.generate(&prompt, 20, Some(eos), |_| {}).unwrap();
        let got = run_remote(&pre, &dec, 900, &prompt, 20, Some(eos)).unwrap();
        assert_eq!(got, expected);
        assert_eq!(got.last().copied(), Some(eos));

        pre_svc.shutdown();
        dec_svc.shutdown();
    }
}

#[test]
fn remote_services_handle_concurrent_requests_and_context_limit() {
    let pre_svc = spawn_prefill_service("127.0.0.1:0", tiny_model(61), greedy(61), 4).unwrap();
    let dec_svc = spawn_decode_service("127.0.0.1:0", tiny_model(61), greedy(61), 4).unwrap();
    let pre = PrefillClient::new(pre_svc.addr());
    let dec = DecodeClient::new(dec_svc.addr());

    let mut threads = Vec::new();
    for req in 0..4u64 {
        let pre = pre.clone();
        let dec = dec.clone();
        threads.push(thread::spawn(move || {
            let prompt: Vec<u32> = (0..(4 + req as usize)).map(|i| (i * 3 + 1) as u32).collect();
            let tokens = run_remote(&pre, &dec, req, &prompt, 8, None).unwrap();
            (prompt, tokens)
        }));
    }
    for t in threads {
        let (prompt, tokens) = t.join().unwrap();
        let mut engine = Engine::new((*tiny_model(61)).clone(), greedy(61));
        let expected = engine.generate(&prompt, 8, None, |_| {}).unwrap();
        assert_eq!(tokens, expected);
    }

    // Context limit (tiny config: 128) matches single engine.
    let prompt: Vec<u32> = (0..124).map(|i| (i % 512) as u32).collect();
    let got = run_remote(&pre, &dec, 50, &prompt, 20, None).unwrap();
    let mut engine = Engine::new((*tiny_model(61)).clone(), greedy(61));
    let expected = engine.generate(&prompt, 20, None, |_| {}).unwrap();
    assert_eq!(got, expected);
    assert_eq!(got.len(), 4);
    pre_svc.shutdown();
    dec_svc.shutdown();
}

#[test]
fn remote_errors_are_propagated() {
    let pre_svc = spawn_prefill_service("127.0.0.1:0", tiny_model(71), greedy(71), 4).unwrap();
    let dec_svc = spawn_decode_service("127.0.0.1:0", tiny_model(71), greedy(71), 4).unwrap();
    let pre = PrefillClient::new(pre_svc.addr());
    let dec = DecodeClient::new(dec_svc.addr());

    // Empty prompt is rejected by the prefill worker and surfaces as Invalid.
    match pre.prefill(1, &[]) {
        Err(ServeError::Invalid(msg)) => assert!(msg.contains("non-empty")),
        other => panic!("expected Invalid, got {other:?}"),
    }

    // Token out of vocab range is rejected by the model on the prefill worker.
    match pre.prefill(2, &[512]) {
        Err(ServeError::Invalid(msg)) => assert!(msg.contains("token")),
        other => panic!("expected Invalid, got {other:?}"),
    }

    // Client-side validation rejects mismatched handle/blocks before sending.
    let (pr, blocks) = pre.prefill(3, &[1, 2, 3]).unwrap();
    let mut bad_handle = pr.handle.clone();
    bad_handle.token_count += 1;
    let req = DecodeRequest {
        handle: bad_handle,
        first_token: pr.first_token,
        max_new: 4,
        eos: None,
        context_tail: pr.context_tail,
    };
    match dec.decode(&req, &blocks) {
        Err(ServeError::Transport(TransportError::HandleMismatch(_))) => {}
        other => panic!("expected HandleMismatch, got {other:?}"),
    }

    // Wrong block size service: decode service configured with block_size 4
    // rejects blocks from a prefill service with block_size 8 via import shape
    // validation -> error response propagated as Invalid.
    let pre8_svc = spawn_prefill_service("127.0.0.1:0", tiny_model(72), greedy(72), 8).unwrap();
    let pre8 = PrefillClient::new(pre8_svc.addr());
    let (pr8, blocks8) = pre8.prefill(4, &[1, 2, 3, 4, 5]).unwrap();
    let req8 = DecodeRequest {
        handle: pr8.handle,
        first_token: pr8.first_token,
        max_new: 4,
        eos: None,
        context_tail: pr8.context_tail,
    };
    match dec.decode(&req8, &blocks8) {
        Err(ServeError::Invalid(_)) => {}
        other => panic!("expected Invalid from decode worker, got {other:?}"),
    }

    pre_svc.shutdown();
    dec_svc.shutdown();
    pre8_svc.shutdown();
}

#[test]
fn remote_decode_stream_matches_and_stops_early() {
    let pre_svc = spawn_prefill_service("127.0.0.1:0", tiny_model(73), greedy(73), 4).unwrap();
    let dec_svc = spawn_decode_service("127.0.0.1:0", tiny_model(73), greedy(73), 4).unwrap();
    let pre = PrefillClient::new(pre_svc.addr());
    let dec = DecodeClient::new(dec_svc.addr());
    let prompt = [5u32, 9, 11, 2, 7, 1, 4, 8, 3];

    let mut engine = Engine::new((*tiny_model(73)).clone(), greedy(73));
    let expected = engine.generate(&prompt, 15, None, |_| {}).unwrap();

    let (pr, blocks) = pre.prefill(1, &prompt).unwrap();
    let req = DecodeRequest {
        handle: pr.handle,
        first_token: pr.first_token,
        max_new: 15,
        eos: None,
        context_tail: pr.context_tail,
    };
    let mut streamed = Vec::new();
    let res = dec
        .decode_stream(&req, &blocks, |t| {
            streamed.push(t);
            true
        })
        .unwrap();
    assert_eq!(streamed, expected);
    assert_eq!(res.tokens, expected);

    // Early stop: callback returns false after 3 tokens -> worker stops and
    // the final reply contains only those tokens.
    let (pr, blocks) = pre.prefill(2, &prompt).unwrap();
    let req = DecodeRequest {
        handle: pr.handle,
        first_token: pr.first_token,
        max_new: 15,
        eos: None,
        context_tail: pr.context_tail,
    };
    let mut seen = Vec::new();
    let res = dec
        .decode_stream(&req, &blocks, |t| {
            seen.push(t);
            seen.len() < 3
        })
        .unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(res.tokens, seen);
    assert_eq!(res.tokens, expected[..3]);

    // Worker remains usable after early stop.
    let (pr, blocks) = pre.prefill(3, &prompt).unwrap();
    let req = DecodeRequest {
        handle: pr.handle,
        first_token: pr.first_token,
        max_new: 15,
        eos: None,
        context_tail: pr.context_tail,
    };
    let res = dec.decode(&req, &blocks).unwrap();
    assert_eq!(res.tokens, expected);
    assert_eq!(pre_svc.requests(), 3);
    assert_eq!(dec_svc.requests(), 3);
    pre_svc.shutdown();
    dec_svc.shutdown();
}
