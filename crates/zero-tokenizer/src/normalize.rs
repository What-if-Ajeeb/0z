//! Text normalization before tokenization.
//!
//! Deliberately conservative for Bangla and Devanagari: no Unicode NFC/NFKC
//! recomposition yet (needs Unicode tables), only whitespace normalization.
//! We never strip combining marks (matras, virama, nukta, zwj/zwnj).

/// Normalize whitespace: CRLF/CR/TAB/NBSP etc. become a single ASCII space,
/// runs of spaces collapse, and leading/trailing spaces are trimmed.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;

    for ch in text.chars() {
        let is_space = ch.is_whitespace() || ch == '\u{200B}' || ch == '\u{FEFF}';
        if is_space {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}
