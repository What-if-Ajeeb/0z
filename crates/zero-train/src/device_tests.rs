use super::*;

#[test]
fn layout_matches_flatten_weights_for_tied_and_untied() {
    for tie in [true, false] {
        let mut cfg =
            ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-demo.toml"))
                .unwrap();
        cfg.tie_embeddings = tie;
        let layout = ParamLayout::for_config(&cfg);
        let mut rng = zero_core::Rng::new(7);
        let w = Weights::random(&cfg, &mut rng);
        let flat = flatten_weights(&w, &cfg);
        assert_eq!(layout.len(), flat.len());
        for (a, b) in layout.params.iter().zip(&flat) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.rows, b.rows);
            assert_eq!(a.cols, b.cols);
            assert_eq!(a.rows * a.cols, b.data.len());
        }
        let rebuilt = weights_from_flat(
            &cfg,
            &flat.iter().map(|p| p.data.clone()).collect::<Vec<_>>(),
        );
        assert_eq!(rebuilt.embed, w.embed);
        assert_eq!(rebuilt.blocks.len(), w.blocks.len());
        assert_eq!(rebuilt.head.is_some(), w.head.is_some());
    }
}

#[test]
fn routing_matches_reference_loss() {
    // Compare the standalone routing helper against the Tape's MoE
    // router loss by building a tiny MoE graph is covered in parity tests;
    // here check shape invariants and exact tie-breaking.
    let logits = vec![1.0f32, 2.0, 2.0, 0.0];
    let r = route_logits(&logits, 1, 4, 2, 0.01, 0.001);
    // Descending logits, ties broken by lower expert index: 1 then 2.
    let exps: Vec<usize> = r.selected[0].iter().map(|&(e, _)| e).collect();
    assert_eq!(exps, vec![1, 2]);
    assert!((r.selected[0][0].1 + r.selected[0][1].1 - 1.0).abs() < 1e-6);
}
