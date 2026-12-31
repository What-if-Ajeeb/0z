use super::*;
use zero_tokenizer::{THINK_CLOSE, THINK_OPEN};

#[test]
fn thinking_flag_validation_accepts_alias_and_rejects_conflicts() {
    let v = parse_json(r#"{"thinking":true}"#).unwrap();
    assert!(parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"enable_thinking":true}"#).unwrap();
    assert!(parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"thinking":null}"#).unwrap();
    assert!(!parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"thinking":"yes"}"#).unwrap();
    assert!(parse_thinking_flag(&v).is_err());
    let v = parse_json(r#"{"thinking":true,"enable_thinking":false}"#).unwrap();
    assert!(parse_thinking_flag(&v).is_err());
}

#[test]
fn chat_output_splits_reasoning_and_final_content() {
    let tagged = format!("{THINK_OPEN}plan\n{THINK_CLOSE}\nanswer");
    let (content, reasoning, truncated) = split_chat_output(&tagged, false);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert!(!truncated);

    let prefilled = format!("\nplan\n{THINK_CLOSE}\nanswer");
    let (content, reasoning, truncated) = split_chat_output(&prefilled, true);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert!(!truncated);

    let (content, reasoning, truncated) = split_chat_output("\nstill thinking", true);
    assert_eq!(reasoning.as_deref(), Some("still thinking"));
    assert_eq!(content, "");
    assert!(truncated);

    let (content, reasoning, truncated) = split_chat_output("plain answer", false);
    assert_eq!(content, "plain answer");
    assert!(reasoning.is_none());
    assert!(!truncated);
}

#[test]
fn sse_chat_splits_reasoning_into_delta_field() {
    let vocab = BpeVocab::base();
    let raw = format!("{THINK_OPEN}plan\n{THINK_CLOSE}\nanswer");
    let ids = encode(&raw, &vocab);
    let (tx, rx) = mpsc::channel();
    for &id in &ids {
        tx.send(StreamEvent::Token(id)).unwrap();
    }
    tx.send(StreamEvent::Done(Generation {
        tokens: ids.clone(),
        prefix_cache_hit_tokens: 0,
    }))
    .unwrap();
    let stream = SseStream {
        chat: true,
        thinking: false,
        prompt_tokens: 1,
        max_tokens: 64,
        eos: None,
        rx,
    };
    let mut bytes = Vec::new();
    write_sse(&mut bytes, stream, &vocab).unwrap();
    let out = String::from_utf8(bytes).unwrap();
    let mut reasoning = String::new();
    let mut content = String::new();
    for line in out.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let v = parse_json(payload).unwrap();
        let delta = v.get("choices").unwrap().as_array().unwrap()[0]
            .get("delta")
            .unwrap();
        if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
            reasoning.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
            content.push_str(c);
        }
    }
    assert_eq!(reasoning, "plan");
    assert_eq!(content, "answer");
    assert!(out.contains("data: [DONE]"));
    assert!(!out.contains("reasoning_truncated"));
}

#[test]
fn sse_chat_flags_unclosed_reasoning_block() {
    let vocab = BpeVocab::base();
    let raw = "unfinished thinking";
    let ids = encode(raw, &vocab);
    let (tx, rx) = mpsc::channel();
    for &id in &ids {
        tx.send(StreamEvent::Token(id)).unwrap();
    }
    tx.send(StreamEvent::Done(Generation {
        tokens: ids.clone(),
        prefix_cache_hit_tokens: 0,
    }))
    .unwrap();
    let stream = SseStream {
        chat: true,
        thinking: true,
        prompt_tokens: 1,
        max_tokens: 64,
        eos: None,
        rx,
    };
    let mut bytes = Vec::new();
    write_sse(&mut bytes, stream, &vocab).unwrap();
    let out = String::from_utf8(bytes).unwrap();
    let mut truncated = false;
    for line in out.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let v = parse_json(payload).unwrap();
        let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
        if choice.get("reasoning_truncated").and_then(|x| x.as_bool()) == Some(true) {
            truncated = true;
        }
    }
    assert!(truncated, "{out}");
}
