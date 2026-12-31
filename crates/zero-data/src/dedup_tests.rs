use super::*;

#[test]
fn exact_dedup_normalizes_whitespace() {
    let mut d = ExactDeduper::new();
    assert!(d.add("hello   world\n"));
    assert!(!d.add("hello world"));
    assert!(d.add("different text"));
    assert_eq!(d.len(), 2);
    assert_eq!(d.duplicates(), 1);
}

#[test]
fn minhash_keeps_unique_and_drops_near_dups() {
    let cfg = MinHashConfig {
        threshold: 0.6,
        ..Default::default()
    };
    let mut d = MinHashDeduper::new(cfg);
    let base = "the quick brown fox jumps over the lazy dog near the river bank today";
    assert!(d.add(base));
    // Identical copy.
    assert!(!d.add(base));
    // One-word change in a long sentence: high Jaccard -> near-dup.
    let changed = "the quick brown fox jumps over the lazy dog near the river bank tonight";
    assert!(!d.add(changed));
    // Completely different document is kept.
    assert!(d.add("quantum computing uses qubits and superposition to solve certain problems"));
    // Another unique one.
    assert!(d.add("আমি বাংলায় গান গাই এবং এটি একটি ভিন্ন নথি"));
    assert_eq!(d.len(), 3);
    assert_eq!(d.near_duplicates(), 2);
}

#[test]
fn jaccard_and_lsh_threshold_sane() {
    let a: HashSet<u64> = [1, 2, 3, 4].into_iter().collect();
    let b: HashSet<u64> = [1, 2, 3, 5].into_iter().collect();
    assert!((jaccard(&a, &b) - 0.6).abs() < 1e-6);
    let cfg = MinHashConfig::default();
    assert_eq!(cfg.rows_per_band(), 4);
    assert!((cfg.lsh_threshold() - 0.42).abs() < 0.01);
}
