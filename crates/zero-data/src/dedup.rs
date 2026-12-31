//! Exact and MinHash near-duplicate detection.
//!
//! Own FNV-1a / SplitMix64 hashing (no third-party crates). The MinHash
//! deduper is a reference LSH implementation: shingle documents, compute
//! `num_hashes` min-hashes, bucket signatures by band, and verify candidate
//! pairs with exact Jaccard similarity on the shingle sets.

use std::collections::{HashMap, HashSet};

use zero_tokenizer::normalize;

/// 64-bit FNV-1a over bytes.
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn hash128(data: &[u8]) -> u128 {
    let h1 = fnv1a_64(data);
    let mut data2 = data.to_vec();
    data2.push(0xff);
    let h2 = fnv1a_64(&data2) ^ splitmix64(h1);
    ((h1 as u128) << 64) | h2 as u128
}

/// Exact deduplication by normalized-text hash (128-bit).
#[derive(Debug, Default, Clone)]
pub struct ExactDeduper {
    seen: HashSet<u128>,
    duplicates: u64,
}

impl ExactDeduper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the document is new (kept), `false` if duplicate.
    pub fn add(&mut self, text: &str) -> bool {
        let norm = normalize(text);
        if self.seen.insert(hash128(norm.as_bytes())) {
            true
        } else {
            self.duplicates += 1;
            false
        }
    }

    pub fn duplicates(&self) -> u64 {
        self.duplicates
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

/// MinHash / LSH configuration.
#[derive(Debug, Clone)]
pub struct MinHashConfig {
    /// Number of independent min-hash values in each signature.
    pub num_hashes: usize,
    /// Number of LSH bands; `num_hashes % bands == 0`.
    pub bands: usize,
    /// Word shingle size.
    pub shingle_words: usize,
    /// Exact Jaccard threshold above which a candidate is considered a near-dup.
    pub threshold: f32,
}

impl Default for MinHashConfig {
    fn default() -> Self {
        MinHashConfig {
            num_hashes: 128,
            bands: 32,
            shingle_words: 5,
            threshold: 0.7,
        }
    }
}

impl MinHashConfig {
    pub fn rows_per_band(&self) -> usize {
        self.num_hashes / self.bands.max(1)
    }

    /// Approximate LSH S-curve threshold `(1 / bands)^(1 / rows)`.
    pub fn lsh_threshold(&self) -> f32 {
        let rows = self.rows_per_band().max(1) as f32;
        (1.0 / self.bands.max(1) as f32).powf(1.0 / rows)
    }
}

fn shingles(text: &str, n: usize) -> HashSet<u64> {
    let norm = normalize(text);
    let words: Vec<&str> = norm.split_whitespace().collect();
    let mut set = HashSet::new();
    if words.is_empty() {
        set.insert(splitmix64(fnv1a_64(b"")));
        return set;
    }
    if words.len() < n.max(1) {
        // Short document: one shingle of the whole normalized text.
        set.insert(splitmix64(fnv1a_64(norm.as_bytes())));
        return set;
    }
    let n = n.max(1);
    for w in words.windows(n) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, tok) in w.iter().enumerate() {
            if i > 0 {
                h ^= b' ' as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            for &b in tok.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        set.insert(splitmix64(h));
    }
    set
}

fn signature(shingles: &HashSet<u64>, num_hashes: usize) -> Vec<u64> {
    let mut sig = vec![u64::MAX; num_hashes];
    // Order-independent: each hash function is a fixed splitmix permutation
    // seeded by the hash-function index, and we take the minimum over shingles.
    for &s in shingles {
        for (i, slot) in sig.iter_mut().enumerate() {
            let v = splitmix64(s ^ (i as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95));
            if v < *slot {
                *slot = v;
            }
        }
    }
    // Empty shingle sets cannot happen (`shingles` inserts a placeholder), but
    // guard anyway.
    for slot in &mut sig {
        if *slot == u64::MAX {
            *slot = 0;
        }
    }
    sig
}

fn jaccard(a: &HashSet<u64>, b: &HashSet<u64>) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.iter().filter(|x| b.contains(x)).count() as f32;
    let union = (a.len() + b.len()) as f32 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn band_key(sig: &[u64], band: usize, rows: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in &sig[band * rows..(band + 1) * rows] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// MinHash LSH near-duplicate filter with exact Jaccard verification.
pub struct MinHashDeduper {
    cfg: MinHashConfig,
    signatures: Vec<Vec<u64>>,
    shingle_sets: Vec<HashSet<u64>>,
    /// `buckets[band][key] = document indices`.
    buckets: Vec<HashMap<u64, Vec<usize>>>,
    near_duplicates: u64,
}

impl MinHashDeduper {
    pub fn new(cfg: MinHashConfig) -> Self {
        assert!(cfg.num_hashes > 0, "num_hashes must be > 0");
        assert!(cfg.bands > 0, "bands must be > 0");
        assert!(
            cfg.num_hashes.is_multiple_of(cfg.bands),
            "num_hashes must be divisible by bands"
        );
        assert!(cfg.shingle_words > 0, "shingle_words must be > 0");
        let bands = cfg.bands;
        MinHashDeduper {
            cfg,
            signatures: Vec::new(),
            shingle_sets: Vec::new(),
            buckets: (0..bands).map(|_| HashMap::new()).collect(),
            near_duplicates: 0,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(MinHashConfig::default())
    }

    pub fn config(&self) -> &MinHashConfig {
        &self.cfg
    }

    /// Returns `true` if the document is new (kept), `false` if near-duplicate.
    pub fn add(&mut self, text: &str) -> bool {
        let sh = shingles(text, self.cfg.shingle_words);
        let sig = signature(&sh, self.cfg.num_hashes);
        let rows = self.cfg.rows_per_band();
        let mut candidates: HashSet<usize> = HashSet::new();
        for (band, bucket) in self.buckets.iter().enumerate() {
            let key = band_key(&sig, band, rows);
            if let Some(list) = bucket.get(&key) {
                candidates.extend(list.iter().copied());
            }
        }
        for idx in candidates {
            let j = jaccard(&sh, &self.shingle_sets[idx]);
            if j >= self.cfg.threshold {
                self.near_duplicates += 1;
                return false;
            }
        }
        let idx = self.signatures.len();
        self.signatures.push(sig);
        self.shingle_sets.push(sh);
        let sig_ref = &self.signatures[idx];
        for band in 0..self.cfg.bands {
            let key = band_key(sig_ref, band, rows);
            self.buckets[band].entry(key).or_default().push(idx);
        }
        true
    }

    pub fn near_duplicates(&self) -> u64 {
        self.near_duplicates
    }

    pub fn len(&self) -> usize {
        self.signatures.len()
    }

    pub fn is_empty(&self) -> bool {
        self.signatures.is_empty()
    }
}

#[cfg(test)]
mod tests {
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
}
