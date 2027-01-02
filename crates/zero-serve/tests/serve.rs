use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{KvBlock, KvError, Model, Weights};
use zero_serve::{
    DecodeRequest, DecodeWorker, InProcessTransport, KvHandle, KvTransport, PrefillWorker,
    ServeError, TransportError,
};

fn tiny_model(seed: u64) -> Model {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Model::new(cfg, weights)
}

fn greedy(seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed,
    }
}

fn run_split(
    prompt: &[u32],
    max_new: usize,
    eos: Option<u32>,
    block_size: usize,
    seed: u64,
) -> (Vec<u32>, Vec<u32>) {
    let (pre_t, dec_t) = InProcessTransport::pair();
    let mut pre = PrefillWorker::new(tiny_model(seed), greedy(seed), block_size, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(seed), greedy(seed), block_size, dec_t);
    let pre_res = pre.prefill_and_handoff(42, prompt).unwrap();
    let mut streamed = Vec::new();
    let res = dec
        .decode(
            &DecodeRequest {
                handle: pre_res.handle,
                first_token: pre_res.first_token,
                max_new,
                eos,
                context_tail: pre_res.context_tail,
            },
            |t| streamed.push(t),
        )
        .unwrap();
    assert_eq!(streamed, res.tokens);
    if let Some(&first) = res.tokens.first() {
        assert_eq!(first, pre_res.first_token);
    }
    (streamed, res.tokens)
}

#[test]
fn disagg_greedy_matches_single_engine() {
    for block_size in [1usize, 2, 3, 4, 8, 16] {
        for (prompt, max_new) in [
            (vec![1u32, 2, 3], 1usize),
            (vec![1, 2, 3], 7),
            (vec![5, 9, 11, 2, 7, 1, 4, 8, 3], 12),
            (vec![4u8 as u32; 5], 20),
        ] {
            let mut engine = Engine::new(tiny_model(31), greedy(31));
            let single = engine.generate(&prompt, max_new, None, |_| {}).unwrap();
            let (_, split) = run_split(&prompt, max_new, None, block_size, 31);
            assert_eq!(
                split, single,
                "mismatch block_size={block_size} prompt={prompt:?} max_new={max_new}"
            );
        }
    }
}

#[test]
fn disagg_matches_eos_and_context_limit() {
    let prompt = [2u32, 4, 6, 8];
    let mut engine = Engine::new(tiny_model(5), greedy(5));
    let full = engine.generate(&prompt, 30, None, |_| {}).unwrap();
    let eos_tok = full[2];
    let single_eos = engine.generate(&prompt, 30, Some(eos_tok), |_| {}).unwrap();
    let (_, split_eos) = run_split(&prompt, 30, Some(eos_tok), 3, 5);
    assert_eq!(split_eos, single_eos);
    assert_eq!(split_eos.last().copied(), Some(eos_tok));

    // Context limit: demo config context_len = 256. Fill it and compare.
    let mut engine = Engine::new(tiny_model(7), greedy(7));
    let long_prompt: Vec<u32> = (0..252).map(|i| (i % 512) as u32).collect();
    let single = engine.generate(&long_prompt, 20, None, |_| {}).unwrap();
    let (_, split) = run_split(&long_prompt, 20, None, 7, 7);
    assert_eq!(split, single);
    assert_eq!(split.len(), 4); // 256 - 252

    // Exactly-full prompt yields zero tokens in both paths.
    let full_prompt: Vec<u32> = (0..256).map(|i| (i % 512) as u32).collect();
    let mut engine = Engine::new(tiny_model(7), greedy(7));
    let single = engine.generate(&full_prompt, 5, None, |_| {}).unwrap();
    let (_, split) = run_split(&full_prompt, 5, None, 7, 7);
    assert!(single.is_empty());
    assert!(split.is_empty());
}

#[test]
fn multiple_requests_reuse_workers_and_transport() {
    let (pre_t, dec_t) = InProcessTransport::pair();
    let mut pre = PrefillWorker::new(tiny_model(9), greedy(9), 4, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(9), greedy(9), 4, dec_t);
    for req in 0..3u64 {
        let prompt: Vec<u32> = (0..(3 + req as usize)).map(|i| i as u32).collect();
        let pr = pre.prefill_and_handoff(req, &prompt).unwrap();
        assert_eq!(pr.handle.request_id, req);
        let expected = Engine::new(tiny_model(9), greedy(9))
            .generate(&prompt, 6, None, |_| {})
            .unwrap();
        let res = dec
            .decode(
                &DecodeRequest {
                    handle: pr.handle,
                    first_token: pr.first_token,
                    max_new: 6,
                    eos: None,
                    context_tail: pr.context_tail,
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(res.tokens, expected);
    }
}

#[test]
fn disagg_stochastic_overrides_match_single_engine() {
    let prompt = [5u32, 9, 11, 2, 7, 1, 4, 8, 3, 6, 5, 4, 3];
    let (pre_t, dec_t) = InProcessTransport::pair();
    let mut pre = PrefillWorker::new(tiny_model(33), greedy(33), 4, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(33), greedy(33), 4, dec_t);
    for (i, (temp, seed)) in [(0.8f32, 77u64), (0.8, 78), (0.0, 77), (0.8, 77)]
        .into_iter()
        .enumerate()
    {
        let sampler = SamplerConfig {
            temperature: temp,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.3,
            seed,
        };
        let pr = pre
            .prefill_and_handoff_with_sampler(700 + i as u64, &prompt, &sampler)
            .unwrap();
        let res = dec
            .decode_with_sampler(
                &DecodeRequest {
                    handle: pr.handle,
                    first_token: pr.first_token,
                    max_new: 12,
                    eos: None,
                    context_tail: pr.context_tail,
                },
                &sampler,
                |_| {},
            )
            .unwrap();
        let mut engine = Engine::new(tiny_model(33), sampler);
        let expected = engine.generate(&prompt, 12, None, |_| {}).unwrap();
        assert_eq!(res.tokens, expected, "temp={temp} seed={seed}");
    }
}

#[test]
fn decode_worker_rejects_out_of_vocab_first_token_and_eos_without_consuming_kv() {
    let (pre_t, dec_t) = InProcessTransport::pair();
    let mut pre = PrefillWorker::new(tiny_model(35), greedy(35), 4, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(35), greedy(35), 4, dec_t);
    let prompt = [1u32, 2, 3, 4, 5];
    let pr = pre.prefill_and_handoff(801, &prompt).unwrap();
    let base_req = DecodeRequest {
        handle: pr.handle.clone(),
        first_token: pr.first_token,
        max_new: 4,
        eos: None,
        context_tail: pr.context_tail.clone(),
    };
    match dec.decode(
        &DecodeRequest {
            first_token: 512,
            ..base_req.clone()
        },
        |_| {},
    ) {
        Err(ServeError::Invalid(msg)) => assert!(msg.contains("first_token")),
        other => panic!("expected Invalid first_token, got {other:?}"),
    }
    match dec.decode(
        &DecodeRequest {
            eos: Some(512),
            ..base_req.clone()
        },
        |_| {},
    ) {
        Err(ServeError::Invalid(msg)) => assert!(msg.contains("eos")),
        other => panic!("expected Invalid eos, got {other:?}"),
    }
    // The KV transfer was not consumed by the rejected requests.
    let res = dec.decode(&base_req, |_| {}).unwrap();
    let expected = Engine::new(tiny_model(35), greedy(35))
        .generate(&prompt, 4, None, |_| {})
        .unwrap();
    assert_eq!(res.tokens, expected);
}

#[test]
fn decode_worker_propagates_import_kv_error_atomically() {
    let (pre_t, dec_t) = InProcessTransport::pair();
    // Prefill at block_size 8, decode with cache block_size 4. The transfer
    // handle and blocks are internally consistent (validate_transfer passes),
    // but import_blocks rejects the cache/block block_size mismatch.
    let mut pre8 = PrefillWorker::new(tiny_model(43), greedy(43), 8, pre_t.clone());
    let mut dec = DecodeWorker::new(tiny_model(43), greedy(43), 4, dec_t);
    let prompt = [1u32, 2, 3, 4, 5];
    let pr = pre8.prefill_and_handoff(901, &prompt).unwrap();
    let mut streamed = Vec::new();
    let err = dec
        .decode(
            &DecodeRequest {
                handle: pr.handle,
                first_token: pr.first_token,
                max_new: 4,
                eos: None,
                context_tail: pr.context_tail,
            },
            |tok| streamed.push(tok),
        )
        .unwrap_err();
    assert!(
        matches!(err, ServeError::Kv(KvError::ShapeMismatch(_))),
        "unexpected error: {err:?}"
    );
    assert!(
        streamed.is_empty(),
        "no token may be emitted after import error"
    );
    // Failed import leaves the cache empty (commit is atomic and no pages are
    // mapped or partially readable).
    assert_eq!(dec.engine.cache.cached_len(), 0);
    assert_eq!(dec.engine.cache.written_len(), 0);
    assert_eq!(dec.engine.cache.backing_pages(), 0);
    assert!(matches!(
        dec.engine.cache.try_key_at(0, 0),
        Err(KvError::Unwritten { layer: 0, pos: 0 })
    ));

    // The same decode worker remains usable for a correctly sized transfer.
    let mut pre4 = PrefillWorker::new(tiny_model(43), greedy(43), 4, pre_t);
    let pr = pre4.prefill_and_handoff(902, &prompt).unwrap();
    let res = dec
        .decode(
            &DecodeRequest {
                handle: pr.handle,
                first_token: pr.first_token,
                max_new: 4,
                eos: None,
                context_tail: pr.context_tail,
            },
            |_| {},
        )
        .unwrap();
    let expected = Engine::new(tiny_model(43), greedy(43))
        .generate(&prompt, 4, None, |_| {})
        .unwrap();
    assert_eq!(res.tokens, expected);
}

#[test]
fn transport_roundtrip_and_errors() {
    let cfg =
        ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-demo.toml")).unwrap();
    let (mut a, mut b) = InProcessTransport::pair();
    let blocks = vec![
        KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4),
        {
            let mut b = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
            b.filled = 2;
            b
        },
    ];
    let mut blocks = blocks;
    blocks[0].filled = 4;
    let handle = KvHandle::for_model(&cfg, 11, 6, 4);
    assert_eq!(handle.num_blocks, 2);
    assert_eq!(a.pending(), 0);
    a.send_blocks(&handle, blocks.clone()).unwrap();
    assert_eq!(a.pending(), 1);
    assert_eq!(b.peek_handle(11), Some(handle.clone()));
    // Duplicate id rejected.
    assert_eq!(
        a.send_blocks(&handle, blocks.clone()),
        Err(TransportError::DuplicateRequest(11))
    );
    // Wrong handle for recv.
    let wrong = KvHandle {
        token_count: 5,
        ..handle.clone()
    };
    assert!(matches!(
        b.recv_blocks(&wrong),
        Err(TransportError::HandleMismatch(_))
    ));
    // Correct recv succeeds and removes.
    let got = b.recv_blocks(&handle).unwrap();
    assert_eq!(got, blocks);
    assert_eq!(b.pending(), 0);
    assert_eq!(b.recv_blocks(&handle), Err(TransportError::NotFound(11)));

    // Validation errors on send.
    let bad_handle = KvHandle {
        token_count: 7,
        ..handle.clone()
    };
    assert!(matches!(
        a.send_blocks(&bad_handle, blocks.clone()),
        Err(TransportError::HandleMismatch(_))
    ));
    assert!(matches!(
        a.send_blocks(&handle, vec![blocks[0].clone()]),
        Err(TransportError::HandleMismatch(_))
    ));
}

#[test]
fn workers_report_invalid_requests_and_missing_kv() {
    let (pre_t, dec_t) = InProcessTransport::pair();
    let mut pre = PrefillWorker::new(tiny_model(1), greedy(1), 4, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(1), greedy(1), 4, dec_t);
    assert!(matches!(
        pre.prefill_and_handoff(1, &[]),
        Err(ServeError::Invalid(_))
    ));
    // Decode without a matching transfer -> transport NotFound.
    let handle = KvHandle::for_model(&pre.engine.model.cfg, 99, 3, 4);
    assert!(matches!(
        dec.decode(
            &DecodeRequest {
                handle,
                first_token: 0,
                max_new: 2,
                eos: None,
                context_tail: vec![],
            },
            |_| {},
        ),
        Err(ServeError::Transport(TransportError::NotFound(99)))
    ));
}

#[test]
fn tcp_transport_roundtrip_and_frame_validation() {
    use zero_serve::{decode_transfer_frame, encode_transfer_frame, TcpTransport};
    let cfg =
        ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-demo.toml")).unwrap();
    let make = || {
        let mut b = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
        b.filled = 4;
        for pos in 0..4 {
            for u in 0..cfg.effective_depth() {
                let k: Vec<f32> = (0..cfg.n_kv_heads * cfg.head_dim)
                    .map(|i| (pos * 7 + u * 3 + i) as f32 * 0.125)
                    .collect();
                b.write_position(u, pos, &k, &k);
            }
        }
        b
    };
    let handle = KvHandle::for_model(&cfg, 77, 4, 4);
    let blocks = vec![make()];
    let frame = encode_transfer_frame(&handle, &blocks).unwrap();
    let (h2, b2) = decode_transfer_frame(&frame).unwrap();
    assert_eq!(h2, handle);
    assert_eq!(b2, blocks);

    // Corrupt frame / bad magic / truncation / trailing bytes.
    let mut bad = frame.clone();
    bad[0] ^= 0xff;
    assert!(matches!(
        decode_transfer_frame(&bad),
        Err(TransportError::Corrupt(_))
    ));
    let mut bad = frame.clone();
    let n = bad.len();
    bad[n - 1] ^= 0x01;
    assert!(matches!(
        decode_transfer_frame(&bad),
        Err(TransportError::Corrupt(_))
    ));
    assert!(decode_transfer_frame(&frame[..20]).is_err());
    let mut trailing = frame.clone();
    trailing.push(0);
    assert!(matches!(
        decode_transfer_frame(&trailing),
        Err(TransportError::Corrupt(_))
    ));

    // Real TCP loopback pair.
    let (mut client, mut server) = TcpTransport::pair_loopback().unwrap();
    client.send_blocks(&handle, blocks.clone()).unwrap();
    let wrong = KvHandle {
        request_id: 78,
        ..handle.clone()
    };
    assert!(matches!(
        server.recv_blocks(&wrong),
        Err(TransportError::HandleMismatch(_))
    ));
    let got = server.recv_blocks(&handle).unwrap();
    assert_eq!(got, blocks);

    // End-to-end workers over TCP: prefill sends, decode receives and matches
    // single-engine greedy generation.
    let (pre_t, dec_t) = TcpTransport::pair_loopback().unwrap();
    let mut pre = PrefillWorker::new(tiny_model(41), greedy(41), 4, pre_t);
    let mut dec = DecodeWorker::new(tiny_model(41), greedy(41), 4, dec_t);
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6, 5];
    let pr = pre.prefill_and_handoff(501, &prompt).unwrap();
    let res = dec
        .decode(
            &DecodeRequest {
                handle: pr.handle,
                first_token: pr.first_token,
                max_new: 10,
                eos: None,
                context_tail: pr.context_tail,
            },
            |_| {},
        )
        .unwrap();
    let expected = Engine::new(tiny_model(41), greedy(41))
        .generate(&prompt, 10, None, |_| {})
        .unwrap();
    assert_eq!(res.tokens, expected);
}
