//! Text normalization before tokenization.
//!
//! Deliberately conservative for Bangla and Devanagari: no Unicode NFC/NFKC
//! recomposition yet (needs Unicode tables), only whitespace normalization.
//! We never strip combining marks (matras, virama, nukta, zwj/zwnj).
//!
//! Newlines and leading indentation are preserved so that code documents keep
//! their line structure; trailing whitespace and internal runs of spaces/tabs
//! are collapsed. Leading tabs are expanded to four spaces.

/// Normalize horizontal whitespace and line endings while preserving line
/// breaks and code indentation.
pub fn normalize(text: &str) -> String {
    // Normalize CRLF / CR to LF and drop zero-width formatting characters.
    let cleaned: String = {
        let mut s = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    s.push('\n');
                }
                '\u{200B}' | '\u{FEFF}' => {}
                _ => s.push(ch),
            }
        }
        s
    };

    let mut out_lines: Vec<String> = Vec::new();
    for raw_line in cleaned.split('\n') {
        let mut out = String::with_capacity(raw_line.len());
        let mut chars = raw_line.chars().peekable();
        // Preserve indentation, expanding tabs at line start to 4 spaces.
        while let Some(&ch) = chars.peek() {
            match ch {
                ' ' => {
                    out.push(' ');
                    chars.next();
                }
                '\t' => {
                    out.push_str("    ");
                    chars.next();
                }
                _ => break,
            }
        }
        let mut pending_space = false;
        for ch in chars {
            let is_space = ch.is_whitespace() || ch == '\u{200B}' || ch == '\u{FEFF}';
            if is_space {
                pending_space = true;
            } else {
                if pending_space {
                    out.push(' ');
                    pending_space = false;
                }
                out.push(ch);
            }
        }
        // Trailing spaces were never pushed (pending_space only flushes before
        // a real character), so the line is already right-trimmed.
        out_lines.push(out);
    }

    let joined = out_lines.join("\n");
    joined.trim().to_string()
}
