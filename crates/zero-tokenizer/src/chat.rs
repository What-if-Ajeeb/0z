//! Shared chat template used by both serving and SFT data preparation.
//!
//! Format (matching the web/chat CLI):
//! `role: content` messages joined by newlines. During generation the last
//! role marker is prefilled (`"\nassistant:"`, without trailing space) so the
//! model starts directly at the reply; during SFT the reply's leading space and
//! content are supervised, plus a trailing EOS.
//!
//! Reasoning-enabled assistant messages carry an optional `reasoning` text and
//! render it as:
//! `assistant: <think>\n{reasoning}\n</think>\n\n{content}`.
//! In thinking mode serving prefills `assistant: <think>` so the model starts
//! directly at the reasoning body, while SFT masks that forced prefix out of
//! the loss and supervises the reasoning, closing tag and final answer.

use crate::bpe::{encode, encode_marked};
use crate::reasoning::{THINK_CLOSE, THINK_OPEN};
use crate::vocab::{BpeVocab, BOS_ID, EOS_ID};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Optional private reasoning trace attached to an assistant message.
    pub reasoning: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            reasoning: None,
        }
    }

    pub fn with_reasoning(
        role: impl Into<String>,
        content: impl Into<String>,
        reasoning: impl Into<String>,
    ) -> Self {
        let reasoning = reasoning.into();
        ChatMessage {
            role: role.into(),
            content: content.into(),
            reasoning: (!reasoning.trim().is_empty()).then_some(reasoning),
        }
    }

    pub fn has_reasoning(&self) -> bool {
        self.reasoning
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty())
    }
}

fn rendered_content(m: &ChatMessage) -> String {
    if let Some(reasoning) = &m.reasoning {
        let reasoning = reasoning.trim();
        if !reasoning.is_empty() {
            return format!("{THINK_OPEN}\n{reasoning}\n{THINK_CLOSE}\n\n{}", m.content);
        }
    }
    m.content.clone()
}

fn render_prompt(messages: &[ChatMessage], thinking: bool) -> String {
    let mut text = String::new();
    let mut last_role = "";
    for (i, m) in messages.iter().enumerate() {
        last_role = &m.role;
        if i > 0 {
            text.push('\n');
        }
        text.push_str(&m.role);
        text.push_str(": ");
        text.push_str(&rendered_content(m));
    }
    if !messages.is_empty() && last_role != "assistant" {
        text.push_str("\nassistant:");
        if thinking {
            text.push(' ');
            text.push_str(THINK_OPEN);
        }
    }
    text
}

/// Render the generation prompt passed to [`crate::encode_prompt`].
pub fn chat_prompt_text(messages: &[ChatMessage]) -> String {
    render_prompt(messages, false)
}

/// Render a generation prompt, optionally prefilling the opening reasoning
/// tag (`assistant: <think>`) so the model starts inside a thinking block.
pub fn chat_prompt_text_with_thinking(messages: &[ChatMessage], thinking: bool) -> String {
    render_prompt(messages, thinking)
}

/// Encode chat messages into the exact token prompt used by serving.
pub fn encode_chat_prompt(messages: &[ChatMessage], vocab: &BpeVocab) -> Vec<u32> {
    encode_chat_prompt_with_thinking(messages, vocab, false)
}

/// Encode a chat prompt with optional thinking-mode prefill.
pub fn encode_chat_prompt_with_thinking(
    messages: &[ChatMessage],
    vocab: &BpeVocab,
    thinking: bool,
) -> Vec<u32> {
    let mut out = Vec::new();
    if vocab.len() > BOS_ID {
        out.push(BOS_ID);
    }
    out.extend(encode(&render_prompt(messages, thinking), vocab));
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
        text.push_str(&rendered_content(m));
    }
    text
}

/// Encode a supervised conversation into `(tokens, mask)` where `mask[i]` is
/// 1 when token `i` is an assistant target (the leading space after
/// `assistant:`, the reply content, or the final EOS) and 0 for context.
///
/// The last message must be an `assistant` reply. The tokens up to the
/// prefilled prompt match [`encode_chat_prompt`] for the same history (and
/// match [`encode_chat_prompt_with_thinking`] for a final reasoning reply,
/// whose forced `assistant: <think>` prefix is masked out).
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
        let has_reasoning = m.has_reasoning();
        let is_final = i + 1 == messages.len();
        let prefill_open = projected && has_reasoning && is_final;

        text.push_str(&m.role);
        marks.extend(std::iter::repeat_n(false, m.role.len()));
        text.push(':');
        marks.push(false);
        // The single separator space after the colon belongs to the reply
        // because serving prefills only `assistant:` (no trailing space).
        // For a final reasoning reply, serving prefills `assistant: <think>`,
        // so both the space and opening tag are prompt tokens (mask 0).
        text.push(' ');
        marks.push(projected && !prefill_open);

        if has_reasoning {
            let reasoning = m.reasoning.as_deref().unwrap_or("").trim();
            text.push_str(THINK_OPEN);
            marks.extend(std::iter::repeat_n(
                projected && !prefill_open,
                THINK_OPEN.len(),
            ));
            let rest = format!("\n{reasoning}\n{THINK_CLOSE}\n\n{}", m.content);
            marks.extend(std::iter::repeat_n(projected, rest.len()));
            text.push_str(&rest);
        } else {
            text.push_str(&m.content);
            marks.extend(std::iter::repeat_n(projected, m.content.len()));
        }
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
