use std::collections::HashMap;

use crate::bpe::pretokenize;
use crate::normalize::normalize;
use crate::vocab::{BpeVocab, FIRST_MERGE_ID};

/// Reference byte-level BPE trainer.
///
/// Usage:
/// ```ignore
/// let mut t = BpeTrainer::new(48000);
/// t.feed("hello world");
/// t.feed("আমি 0z");
/// let vocab = t.train();
/// ```
pub struct BpeTrainer {
    target_vocab: u32,
    words: HashMap<Vec<u8>, u64>,
}

impl BpeTrainer {
    pub fn new(target_vocab: u32) -> Self {
        BpeTrainer {
            target_vocab: target_vocab.max(FIRST_MERGE_ID),
            words: HashMap::new(),
        }
    }

    pub fn feed(&mut self, text: &str) {
        let norm = normalize(text);
        for chunk in pretokenize(&norm) {
            *self.words.entry(chunk.to_vec()).or_insert(0) += 1;
        }
    }

    pub fn train(self) -> BpeVocab {
        let mut vocab = BpeVocab::base();
        // Working copy: word -> ids with current vocab.
        let mut words: Vec<(Vec<u32>, u64)> = self
            .words
            .into_iter()
            .map(|(w, c)| (w.iter().map(|&b| b as u32).collect(), c))
            .collect();

        while vocab.vocab_size < self.target_vocab {
            let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();
            for (ids, count) in &words {
                for win in ids.windows(2) {
                    *pair_counts.entry((win[0], win[1])).or_insert(0) += *count;
                }
            }
            // Choose most frequent pair; deterministic tie-break on ids.
            let best = pair_counts
                .into_iter()
                .max_by(|(pa, ca), (pb, cb)| ca.cmp(cb).then_with(|| pb.cmp(pa)));
            let Some(((left, right), count)) = best else {
                break;
            };
            if count == 0 {
                break;
            }
            let new_id = vocab.add_merge(left, right);
            for (ids, _) in words.iter_mut() {
                if ids.len() < 2 {
                    continue;
                }
                let mut merged = Vec::with_capacity(ids.len());
                let mut i = 0;
                while i < ids.len() {
                    if i + 1 < ids.len() && ids[i] == left && ids[i + 1] == right {
                        merged.push(new_id);
                        i += 2;
                    } else {
                        merged.push(ids[i]);
                        i += 1;
                    }
                }
                *ids = merged;
            }
        }
        vocab
    }
}
