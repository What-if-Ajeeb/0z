//! Shared chat template used by both serving and SFT data preparation.
//!
//! Format (matching the web/chat CLI):
//! `role: content` messages joined by newlines. During generation the last
//! role marker is prefilled (`"\nassistant:"`, without trailing space) so the
//! model starts directly at the reply; during SFT the reply's leading space and
//! content are supervised, plus a trailing EOS.

use crate::bpe::{encode, encode_marked};
use crate::vocab::{BpeVocab, BOS_ID, EOS_ID};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Render the generation prompt passed to [`crate::encode_prompt`].
pub fn chat_prompt_text(messages: &[ChatMessage]) -> String {
    let mut text = String::new();
    let mut last_role = "";
    for (i, m) in messages.iter().enumerate() {
        last_role = &m.role;
        if i > 0 {
            text.push('\n');
        }
        text.push_str(&m.role);
        text.push_str(": ");
        text.push_str(&m.content);
    }
    if !messages.is_empty() && last_role != "assistant" {
        text.push_str("\nassistant:");
    }
    text
}

/// Encode chat messages into the exact token prompt used by serving.
pub fn encode_chat_prompt(messages: &[ChatMessage], vocab: &BpeVocab) -> Vec<u32> {
    let mut out = Vec::new();
    if vocab.len() > BOS_ID {
        out.push(BOS_ID);
    }
    out.extend(encode(&chat_prompt_text(messages), vocab));
    out
}

/// Render the full supervised training conversation text: every message
/// formatted as `role: content` joined by newlines (no prefilled marker).
pub fn chat_sft_text(messages: &[ChatMessage]) -> String {
    let mut text = String::new();
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            text.push('\n');
        }
        text.push_str(&m.role);
        text.push_str(": ");
        text.push_str(&m.content);
    }
    text
}

/// Encode a supervised conversation into `(tokens, mask)` where `mask[i]` is
/// 1 when token `i` is an assistant target (the leading space after
/// `assistant:`, the reply content, or the final EOS) and 0 for context.
///
/// The last message must be an `assistant` reply. The tokens up to the
/// prefilled prompt match [`encode_chat_prompt`] for the same history.
pub fn encode_chat_sft(
    messages: &[ChatMessage],
    vocab: &BpeVocab,
) -> Result<(Vec<u32>, Vec<f32>), String> {
    let Some(last) = messages.last() else {
        return Err("chat example has no messages".into());
    };
    if last.role != "assistant" {
        return Err(format!(
            "chat example must end with an assistant reply (got `{}`)",
            last.role
        ));
    }
    if last.content.trim().is_empty() {
        return Err("assistant reply is empty".into());
    }

    let mut text = String::new();
    let mut marks: Vec<bool> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            text.push('\n');
            marks.push(false);
        }
        let projected = m.role == "assistant";
        text.push_str(&m.role);
        marks.extend(std::iter::repeat_n(false, m.role.len()));
        text.push(':');
        marks.push(false);
        // The single separator space after the colon belongs to the reply
        // because serving prefills only `assistant:` (no trailing space).
        text.push(' ');
        marks.push(projected);
        text.push_str(&m.content);
        marks.extend(std::iter::repeat_n(projected, m.content.len()));
    }

    let (mut tokens, mut mask) = encode_marked(&text, &marks, vocab);
    if vocab.len() > BOS_ID {
        tokens.insert(0, BOS_ID);
        mask.insert(0, 0.0);
    }
    if vocab.len() > EOS_ID {
        tokens.push(EOS_ID);
        mask.push(1.0);
    }
    Ok((tokens, mask))
}
