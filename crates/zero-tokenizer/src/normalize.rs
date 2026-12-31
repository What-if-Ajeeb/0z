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

/// Normalize text while carrying a per-byte mark (e.g. supervised target
/// spans) through whitespace collapsing, tab expansion and trimming.
///
/// `marks` should have the same byte length as `text`; the returned mark
/// vector has one entry per byte of the normalized output. The normalized text
/// is byte-for-byte identical to [`normalize`]. If `marks` is shorter than
/// `text`, bytes without a corresponding mark are treated as unmarked; extra
/// marks are ignored.
pub fn normalize_marked(text: &str, marks: &[bool]) -> (String, Vec<bool>) {
    // Convert to (char, marked) pairs. A character is marked if any of its
    // UTF-8 bytes is marked.
    let mut chars: Vec<(char, bool)> = Vec::new();
    for (i, ch) in text.char_indices() {
        let end = i + ch.len_utf8();
        let m = marks
            .get(i..end)
            .is_some_and(|slice| slice.iter().any(|&b| b));
        chars.push((ch, m));
    }

    // CRLF / CR -> LF, drop zero-width formatting characters.
    let mut cleaned: Vec<(char, bool)> = Vec::with_capacity(chars.len());
    let mut it = chars.into_iter().peekable();
    while let Some((ch, m)) = it.next() {
        match ch {
            '\r' => {
                let next_is_lf = matches!(it.peek(), Some(('\n', _)));
                if next_is_lf {
                    if let Some((_, m2)) = it.next() {
                        cleaned.push(('\n', m || m2));
                    }
                } else {
                    cleaned.push(('\n', m));
                }
            }
            '\u{200B}' | '\u{FEFF}' => {}
            _ => cleaned.push((ch, m)),
        }
    }

    let mut out: Vec<(char, bool)> = Vec::with_capacity(cleaned.len());
    let mut i = 0usize;
    while i < cleaned.len() {
        let start = i;
        while i < cleaned.len() && cleaned[i].0 != '\n' {
            i += 1;
        }
        let line = &cleaned[start..i];

        let mut out_line: Vec<(char, bool)> = Vec::with_capacity(line.len());
        let mut j = 0usize;
        // Leading indentation: spaces kept, tabs expanded to 4 spaces.
        while j < line.len() {
            match line[j].0 {
                ' ' => {
                    out_line.push((' ', line[j].1));
                    j += 1;
                }
                '\t' => {
                    for _ in 0..4 {
                        out_line.push((' ', line[j].1));
                    }
                    j += 1;
                }
                _ => break,
            }
        }
        // Remaining horizontal/unicode whitespace collapses to a single space
        // that is emitted before the next real character (trailing dropped).
        let mut pending: Option<bool> = None;
        while j < line.len() {
            let (ch, m) = line[j];
            j += 1;
            let is_space = ch.is_whitespace() || ch == '\u{200B}' || ch == '\u{FEFF}';
            if is_space {
                pending = Some(pending.unwrap_or(false) || m);
            } else {
                if let Some(pm) = pending.take() {
                    out_line.push((' ', pm));
                }
                out_line.push((ch, m));
            }
        }
        out.extend(out_line);

        if i < cleaned.len() {
            // Preserve the newline and its mark (newlines inside assistant
            // replies are supervised targets).
            out.push(cleaned[i]);
            i += 1;
        }
    }

    // `joined.trim()` equivalent, preserving marks on kept whitespace.
    let is_ws = |c: char| c.is_whitespace();
    let start = out
        .iter()
        .position(|&(c, _)| !is_ws(c))
        .unwrap_or(out.len());
    let end = out
        .iter()
        .rposition(|&(c, _)| !is_ws(c))
        .map_or(start, |i| i + 1);
    let out = &out[start..end];

    let mut text_out = String::with_capacity(out.iter().map(|(c, _)| c.len_utf8()).sum());
    let mut marks_out = Vec::with_capacity(text_out.capacity());
    for &(ch, m) in out {
        text_out.push(ch);
        marks_out.extend(std::iter::repeat_n(m, ch.len_utf8()));
    }
    (text_out, marks_out)
}
