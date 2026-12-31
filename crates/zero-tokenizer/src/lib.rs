//! Own byte-level BPE tokenizer for 0z.
//!
//! Vocabulary layout:
//! - `0..=255`   : raw byte tokens
//! - `256`       : `<|bos|>`
//! - `257`       : `<|eos|>`
//! - `258`       : `<|unk|>`
//! - `259..`     : learned merge tokens, in merge-rank order
//!
//! The trainer here is a clean reference implementation (O(vocab × corpus));
//! a sharded/parallel trainer will replace it for the 30B-token corpus.

pub mod bpe;
pub mod chat;
pub mod normalize;
pub mod reasoning;
pub mod trainer;
pub mod vocab;

pub use bpe::{decode, encode, encode_marked, encode_prompt, encode_with_specials, pretokenize};
pub use chat::{
    chat_prompt_text, chat_prompt_text_with_thinking, chat_sft_text, encode_chat_prompt,
    encode_chat_prompt_with_thinking, encode_chat_sft, ChatMessage,
};
pub use normalize::normalize;
pub use reasoning::{split_reasoning, ReasoningSplit, ReasoningStream, THINK_CLOSE, THINK_OPEN};
pub use trainer::BpeTrainer;
pub use vocab::{BpeVocab, TokenizerError, BOS_ID, EOS_ID, FIRST_MERGE_ID, UNK_ID};

/// Number of raw byte tokens.
pub const BYTE_TOKENS: u32 = 256;
