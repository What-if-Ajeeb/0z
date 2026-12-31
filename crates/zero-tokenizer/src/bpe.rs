use crate::normalize::normalize;
use crate::vocab::{BpeVocab, BOS_ID, EOS_ID, FIRST_MERGE_ID, UNK_ID};

/// Pre-tokenize normalized text into chunks.
///
/// A chunk is an optional whitespace run followed by a non-whitespace run:
/// for `"hello world"` the chunks are `"hello"` and `" world"`; for
/// `"def f():\n    return 1"` the second chunk is `"\n    return"`. Newlines
/// and indentation stay attached to the following word so BPE can learn
/// code-layout tokens without splitting words apart.
pub fn pretokenize(text: &str) -> Vec<&[u8]> {
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\n' | b'\t' | b'\r')
    }
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        while i < b.len() && is_ws(b[i]) {
            i += 1;
        }
        if i < b.len() {
            while i < b.len() && !is_ws(b[i]) {
                i += 1;
            }
        }
        out.push(&b[start..i]);
    }
    out
}

/// Apply BPE merges to one pre-tokenized chunk.
fn encode_chunk(chunk: &[u8], vocab: &BpeVocab) -> Vec<u32> {
    let mut ids: Vec<u32> = chunk.iter().map(|&b| b as u32).collect();
    while ids.len() >= 2 {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..ids.len() - 1 {
            if let Some(&r) = vocab.rank.get(&(ids[i], ids[i + 1])) {
                if best.map_or(true, |(br, _)| r < br) {
                    best = Some((r, i));
                }
            }
        }
        match best {
            Some((r, i)) => {
                ids[i] = FIRST_MERGE_ID + r;
                ids.remove(i + 1);
            }
            None => break,
        }
    }
    ids
}

/// Encode text into token ids. Does not add BOS/EOS.
pub fn encode(text: &str, vocab: &BpeVocab) -> Vec<u32> {
    let norm = normalize(text);
    let mut out = Vec::new();
    for chunk in pretokenize(&norm) {
        out.extend_from_slice(&encode_chunk(chunk, vocab));
    }
    out
}

/// Encode a prompt for autoregressive generation: prepend BOS (when the
/// vocabulary has it) but not EOS, since the model should continue the text.
pub fn encode_prompt(text: &str, vocab: &BpeVocab) -> Vec<u32> {
    let mut out = Vec::with_capacity(text.len() / 3 + 1);
    if vocab.len() > BOS_ID {
        out.push(BOS_ID);
    }
    out.extend(encode(text, vocab));
    out
}

/// Encode text and wrap with BOS/EOS.
pub fn encode_with_specials(text: &str, vocab: &BpeVocab) -> Vec<u32> {
    let mut out = Vec::with_capacity(text.len() / 3 + 2);
    out.push(BOS_ID);
    out.extend(encode(text, vocab));
    out.push(EOS_ID);
    out
}

/// Decode token ids back to text. Special tokens are skipped, invalid ids become U+FFFD.
pub fn decode(ids: &[u32], vocab: &BpeVocab) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
        if id == BOS_ID || id == EOS_ID || id == UNK_ID {
            continue;
        }
        match vocab.token_bytes(id) {
            Some(t) => bytes.extend_from_slice(t),
            None => bytes.extend_from_slice("\u{FFFD}".as_bytes()),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Encode text while assigning a 0/1 mask to each produced token based on
/// marked input byte spans (e.g. assistant reply targets for SFT).
///
/// The token stream is identical to [`encode`] on the same input; only the
/// marks are propagated through normalization. A token is marked 1 when any
/// byte of its normalized byte span is marked.
pub fn encode_marked(text: &str, marks: &[bool], vocab: &BpeVocab) -> (Vec<u32>, Vec<f32>) {
    let (norm, norm_marks) = crate::normalize::normalize_marked(text, marks);
    let base = norm.as_ptr() as usize;
    let mut out_ids = Vec::new();
    let mut out_mask = Vec::new();
    for chunk in pretokenize(&norm) {
        let chunk_start = chunk.as_ptr() as usize - base;
        let ids = encode_chunk(chunk, vocab);
        let mut pos = chunk_start;
        for id in ids {
            let len = vocab.token_bytes(id).map(|b| b.len()).unwrap_or(0);
            let end = (pos + len).min(norm.len());
            let marked = if pos < end && end <= norm_marks.len() {
                norm_marks[pos..end].iter().any(|&m| m)
            } else {
                false
            };
            out_mask.push(if marked { 1.0 } else { 0.0 });
            out_ids.push(id);
            pos = end;
        }
    }
    (out_ids, out_mask)
}
