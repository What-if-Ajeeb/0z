//! TCP RPC services and clients for disaggregated prefill/decode workers.
//!
//! Each service listens on a TCP address and handles one length-prefixed
//! binary request per connection:
//!
//! - **Prefill service** (`0ZPREQ` -> `0ZPRSP`): accepts `request_id` +
//!   prompt tokens, prefills on its own model/paged cache, returns
//!   `PrefillResult` metadata plus the encoded `0ZKVBAT` KV blocks.
//! - **Decode service** (`0ZDREQ` -> `0ZDRSP`): accepts the handle, first
//!   token, decoding parameters, prompt tail and encoded KV blocks, imports
//!   them into its paged cache and returns generated token ids.
//! - **Streaming decode** (`0ZDSTM` -> repeated `0ZDTKN` token frames followed
//!   by one final `0ZDRSP`): same request payload as `0ZDREQ`, token-level
//!   streaming over the same connection. If the client disconnects, the worker
//!   stops generating via `DecodeWorker::decode_controlled`.
//!
//! The KV payload inside the RPC messages uses the exact `0ZKVBLK`/`0ZKVBAT`
//! wire format from `zero-model`, so the same bytes can be relayed over
//! `TcpTransport` / `0ZKVTX` when prefill and decode are on different hosts.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use zero_infer::{SamplerConfig, SamplerOverrides};
use zero_model::{decode_kv_batch, try_encode_kv_batch, KvBlock, Model};

use crate::protocol::{validate_transfer, KvHandle, TransportError};
use crate::transport::KvTransport;
use crate::worker::{
    DecodeRequest, DecodeResult, DecodeWorker, PrefillResult, PrefillWorker, ServeError,
};

const RPC_MAX_MESSAGE: usize = 1 << 30;
const MAX_RPC_CONNECTIONS: usize = 128;
const RPC_IO_TIMEOUT: Duration = Duration::from_secs(30);
const RPC_MESSAGE_DEADLINE: Duration = Duration::from_secs(120);

/// Runtime limits for RPC worker services.
#[derive(Debug, Clone)]
pub struct RpcConfig {
    pub max_message_bytes: usize,
    pub max_connections: usize,
    pub io_timeout: Duration,
    pub message_deadline: Duration,
}

impl Default for RpcConfig {
    fn default() -> Self {
        RpcConfig {
            max_message_bytes: RPC_MAX_MESSAGE,
            max_connections: MAX_RPC_CONNECTIONS,
            io_timeout: RPC_IO_TIMEOUT,
            message_deadline: RPC_MESSAGE_DEADLINE,
        }
    }
}
const RPC_VERSION: u32 = 1;
const PREQ_MAGIC: [u8; 8] = *b"0ZPREQ\0\0";
const PRSP_MAGIC: [u8; 8] = *b"0ZPRSP\0\0";
const DREQ_MAGIC: [u8; 8] = *b"0ZDREQ\0\0";
const DSTM_MAGIC: [u8; 8] = *b"0ZDSTM\0\0";
const DTKN_MAGIC: [u8; 8] = *b"0ZDTKN\0\0";
const DRSP_MAGIC: [u8; 8] = *b"0ZDRSP\0\0";

/// Transport that captures blocks sent by a `PrefillWorker` for RPC return.
#[derive(Default)]
pub struct CaptureTransport {
    queued: Option<(KvHandle, Vec<KvBlock>)>,
}

impl CaptureTransport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn take_blocks(&mut self, handle: &KvHandle) -> Option<Vec<KvBlock>> {
        match self.queued.take() {
            Some((h, blocks)) if &h == handle => Some(blocks),
            Some((h, blocks)) => {
                self.queued = Some((h, blocks));
                None
            }
            None => None,
        }
    }
}

impl KvTransport for CaptureTransport {
    fn send_blocks(
        &mut self,
        handle: &KvHandle,
        blocks: Vec<KvBlock>,
    ) -> Result<(), TransportError> {
        validate_transfer(handle, &blocks)?;
        if self.queued.is_some() {
            return Err(TransportError::DuplicateRequest(handle.request_id));
        }
        self.queued = Some((handle.clone(), blocks));
        Ok(())
    }

    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError> {
        match self.queued.take() {
            Some((h, blocks)) if &h == handle => Ok(blocks),
            Some((h, blocks)) => {
                self.queued = Some((h, blocks));
                Err(TransportError::HandleMismatch(
                    "queued handle differs".into(),
                ))
            }
            None => Err(TransportError::NotFound(handle.request_id)),
        }
    }
}

/// Transport that yields exactly one pre-received block set to a
/// `DecodeWorker` (used by the RPC decode service).
pub struct OneShotTransport {
    handle: KvHandle,
    blocks: Vec<KvBlock>,
}

impl OneShotTransport {
    pub fn new(handle: KvHandle, blocks: Vec<KvBlock>) -> Self {
        OneShotTransport { handle, blocks }
    }
}

impl KvTransport for OneShotTransport {
    fn send_blocks(
        &mut self,
        _handle: &KvHandle,
        _blocks: Vec<KvBlock>,
    ) -> Result<(), TransportError> {
        Err(TransportError::Io(
            "OneShotTransport is receive-only".into(),
        ))
    }

    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError> {
        if &self.handle != handle {
            return Err(TransportError::HandleMismatch(
                "decode request handle differs from preloaded blocks".into(),
            ));
        }
        Ok(std::mem::take(&mut self.blocks))
    }
}

// ---- binary helpers ----

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), TransportError> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| TransportError::Corrupt("RPC byte field too large".into()))?;
    put_u32(out, len);
    out.extend_from_slice(bytes);
    Ok(())
}

fn put_u32_vec(out: &mut Vec<u8>, ids: &[u32]) -> Result<(), TransportError> {
    let len = u32::try_from(ids.len())
        .map_err(|_| TransportError::Corrupt("RPC vector too large".into()))?;
    put_u32(out, len);
    for &id in ids {
        put_u32(out, id);
    }
    Ok(())
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Encoding of optional per-request sampler overrides appended to RPC
/// requests. Older messages without the trailing block parse as "no
/// overrides" (matching v1 framing).
const SAMPLER_TEMP: u8 = 1 << 0;
const SAMPLER_TOP_K: u8 = 1 << 1;
const SAMPLER_TOP_P: u8 = 1 << 2;
const SAMPLER_REP: u8 = 1 << 3;
const SAMPLER_SEED: u8 = 1 << 4;

fn put_sampler_overrides(out: &mut Vec<u8>, s: &SamplerOverrides) {
    let mut mask = 0u8;
    if s.temperature.is_some() {
        mask |= SAMPLER_TEMP;
    }
    if s.top_k.is_some() {
        mask |= SAMPLER_TOP_K;
    }
    if s.top_p.is_some() {
        mask |= SAMPLER_TOP_P;
    }
    if s.repetition_penalty.is_some() {
        mask |= SAMPLER_REP;
    }
    if s.seed.is_some() {
        mask |= SAMPLER_SEED;
    }
    out.push(mask);
    if let Some(v) = s.temperature {
        put_f32(out, v);
    }
    if let Some(v) = s.top_k {
        put_u64(out, v as u64);
    }
    if let Some(v) = s.top_p {
        put_f32(out, v);
    }
    if let Some(v) = s.repetition_penalty {
        put_f32(out, v);
    }
    if let Some(v) = s.seed {
        put_u64(out, v);
    }
}

fn put_handle(out: &mut Vec<u8>, h: &KvHandle) -> Result<(), TransportError> {
    let u32_field = |v: usize, name: &str| -> Result<u32, TransportError> {
        u32::try_from(v)
            .map_err(|_| TransportError::HandleMismatch(format!("{name} does not fit in RPC u32")))
    };
    put_u64(out, h.request_id);
    put_u32(out, u32_field(h.token_count, "token_count")?);
    put_u32(out, u32_field(h.block_size, "block_size")?);
    put_u32(out, u32_field(h.kv_layers, "kv_layers")?);
    put_u32(out, u32_field(h.n_kv_heads, "n_kv_heads")?);
    put_u32(out, u32_field(h.head_dim, "head_dim")?);
    put_u32(out, u32_field(h.num_blocks, "num_blocks")?);
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Reader { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], TransportError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| TransportError::Corrupt("RPC offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(TransportError::Corrupt(format!(
                "truncated RPC message: need {n} bytes at {}, have {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn magic(&mut self, expected: &[u8; 8]) -> Result<(), TransportError> {
        let got = self.take(8)?;
        if got != expected {
            return Err(TransportError::Corrupt("bad RPC magic".into()));
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, TransportError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, TransportError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, TransportError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, TransportError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes(b.try_into().unwrap()))
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn version(&mut self) -> Result<(), TransportError> {
        let v = self.u32()?;
        if v != RPC_VERSION {
            return Err(TransportError::Corrupt(format!(
                "unsupported RPC version {v}"
            )));
        }
        Ok(())
    }

    fn u32_vec(&mut self) -> Result<Vec<u32>, TransportError> {
        let n = self.u32()? as usize;
        if n > self.remaining() / 4 {
            return Err(TransportError::Corrupt(format!(
                "truncated RPC u32 vector: declares {n} entries, have {} bytes",
                self.remaining()
            )));
        }
        let mut out = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Ok(out)
    }

    fn handle(&mut self) -> Result<KvHandle, TransportError> {
        Ok(KvHandle {
            request_id: self.u64()?,
            token_count: self.u32()? as usize,
            block_size: self.u32()? as usize,
            kv_layers: self.u32()? as usize,
            n_kv_heads: self.u32()? as usize,
            head_dim: self.u32()? as usize,
            num_blocks: self.u32()? as usize,
        })
    }

    fn finish(&self) -> Result<(), TransportError> {
        if self.pos != self.bytes.len() {
            return Err(TransportError::Corrupt(format!(
                "trailing {} bytes in RPC message",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }

    fn sampler_overrides(&mut self) -> Result<SamplerOverrides, TransportError> {
        if self.remaining() == 0 {
            return Ok(SamplerOverrides::default());
        }
        let mask = self.u8()?;
        if mask & !(SAMPLER_TEMP | SAMPLER_TOP_K | SAMPLER_TOP_P | SAMPLER_REP | SAMPLER_SEED) != 0
        {
            return Err(TransportError::Corrupt(format!(
                "unknown sampler override mask {mask}"
            )));
        }
        let mut s = SamplerOverrides::default();
        if mask & SAMPLER_TEMP != 0 {
            s.temperature = Some(self.f32()?);
        }
        if mask & SAMPLER_TOP_K != 0 {
            let k = self.u64()?;
            s.top_k = Some(
                usize::try_from(k)
                    .map_err(|_| TransportError::Corrupt("top_k out of range".into()))?,
            );
        }
        if mask & SAMPLER_TOP_P != 0 {
            s.top_p = Some(self.f32()?);
        }
        if mask & SAMPLER_REP != 0 {
            s.repetition_penalty = Some(self.f32()?);
        }
        if mask & SAMPLER_SEED != 0 {
            s.seed = Some(self.u64()?);
        }
        if let Some(t) = s.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(TransportError::Corrupt(
                    "invalid sampler temperature override".into(),
                ));
            }
        }
        if let Some(p) = s.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(TransportError::Corrupt(
                    "invalid sampler top_p override".into(),
                ));
            }
        }
        if let Some(p) = s.repetition_penalty {
            if !p.is_finite() || p <= 0.0 {
                return Err(TransportError::Corrupt(
                    "invalid sampler repetition_penalty override".into(),
                ));
            }
        }
        Ok(s)
    }
}

fn send_msg(stream: &mut TcpStream, msg: &[u8]) -> Result<(), TransportError> {
    let len = u32::try_from(msg.len())
        .map_err(|_| TransportError::Corrupt("RPC message too large".into()))?;
    stream
        .write_all(&len.to_le_bytes())
        .map_err(|e| TransportError::Io(e.to_string()))?;
    stream
        .write_all(msg)
        .map_err(|e| TransportError::Io(e.to_string()))?;
    stream
        .flush()
        .map_err(|e| TransportError::Io(e.to_string()))
}

fn read_exact_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    io_timeout: Duration,
) -> Result<(), TransportError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| TransportError::Io("RPC message read timed out".into()))?;
        stream
            .set_read_timeout(Some(remaining.min(io_timeout)))
            .map_err(|e| TransportError::Io(e.to_string()))?;
        match stream.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(TransportError::Io(format!(
                    "truncated RPC message: unexpected EOF after {filled} bytes"
                )))
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(TransportError::Io("RPC message read timed out".into()))
            }
            Err(e) => return Err(TransportError::Io(e.to_string())),
        }
    }
    Ok(())
}

fn recv_msg_with_config(
    stream: &mut TcpStream,
    cfg: &RpcConfig,
) -> Result<Vec<u8>, TransportError> {
    recv_msg_impl(
        stream,
        Instant::now() + cfg.message_deadline,
        cfg.max_message_bytes,
        cfg.io_timeout,
    )
}

#[cfg(test)]
fn recv_msg_with_deadline(
    stream: &mut TcpStream,
    deadline: Instant,
) -> Result<Vec<u8>, TransportError> {
    recv_msg_impl(stream, deadline, RPC_MAX_MESSAGE, RPC_IO_TIMEOUT)
}

fn recv_msg_impl(
    stream: &mut TcpStream,
    deadline: Instant,
    max_message_bytes: usize,
    io_timeout: Duration,
) -> Result<Vec<u8>, TransportError> {
    let mut len_buf = [0u8; 4];
    read_exact_deadline(stream, &mut len_buf, deadline, io_timeout)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > max_message_bytes {
        return Err(TransportError::Corrupt(format!(
            "RPC message {len} bytes exceeds limit {max_message_bytes}"
        )));
    }
    // Grow as bytes actually arrive instead of eagerly allocating up to the
    // configured limit from an untrusted length prefix on a slow connection.
    let mut buf = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    while buf.len() < len {
        let want = (len - buf.len()).min(chunk.len());
        read_exact_deadline(stream, &mut chunk[..want], deadline, io_timeout)?;
        buf.try_reserve(want)
            .map_err(|_| TransportError::Io("RPC message allocation failed".into()))?;
        buf.extend_from_slice(&chunk[..want]);
    }
    Ok(buf)
}

fn set_timeouts(stream: &TcpStream, io_timeout: Duration) {
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));
    let _ = stream.set_nodelay(true);
}

// ---- prefill RPC ----

fn encode_prefill_request(
    request_id: u64,
    prompt: &[u32],
    overrides: &SamplerOverrides,
) -> Result<Vec<u8>, TransportError> {
    let mut out = Vec::new();
    out.extend_from_slice(&PREQ_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    put_u64(&mut out, request_id);
    put_u32_vec(&mut out, prompt)?;
    if !overrides.is_empty() {
        put_sampler_overrides(&mut out, overrides);
    }
    Ok(out)
}

fn parse_prefill_request(
    bytes: &[u8],
) -> Result<(u64, Vec<u32>, SamplerOverrides), TransportError> {
    let mut r = Reader::new(bytes);
    r.magic(&PREQ_MAGIC)?;
    r.version()?;
    let request_id = r.u64()?;
    let prompt = r.u32_vec()?;
    let overrides = r.sampler_overrides()?;
    r.finish()?;
    Ok((request_id, prompt, overrides))
}

fn encode_prefill_ok(
    result: &PrefillResult,
    blocks: &[KvBlock],
) -> Result<Vec<u8>, TransportError> {
    let payload = try_encode_kv_batch(blocks)
        .map_err(|e| TransportError::Corrupt(format!("KV batch encode failed: {e}")))?;
    let mut out = Vec::new();
    out.extend_from_slice(&PRSP_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    out.push(0); // ok
    put_handle(&mut out, &result.handle)?;
    put_u32(&mut out, result.first_token);
    put_u32_vec(&mut out, &result.context_tail)?;
    put_bytes(&mut out, &payload)?;
    Ok(out)
}

fn encode_prefill_err(message: &str) -> Result<Vec<u8>, TransportError> {
    let mut out = Vec::new();
    out.extend_from_slice(&PRSP_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    out.push(1); // error
    put_bytes(&mut out, message.as_bytes())?;
    Ok(out)
}

enum PrefillReply {
    Ok {
        result: PrefillResult,
        blocks: Vec<KvBlock>,
    },
    Err(String),
}

fn parse_prefill_reply(bytes: &[u8]) -> Result<PrefillReply, TransportError> {
    let mut r = Reader::new(bytes);
    r.magic(&PRSP_MAGIC)?;
    r.version()?;
    let status = r.u8()?;
    if status == 1 {
        let len = r.u32()? as usize;
        let bytes = r.take(len)?;
        let msg = String::from_utf8_lossy(bytes).into_owned();
        r.finish()?;
        return Ok(PrefillReply::Err(msg));
    }
    if status != 0 {
        return Err(TransportError::Corrupt(format!("unknown status {status}")));
    }
    let handle = r.handle()?;
    let first_token = r.u32()?;
    let context_tail = r.u32_vec()?;
    if context_tail.len() > 128 {
        return Err(TransportError::Corrupt(format!(
            "context_tail has {} tokens (max 128)",
            context_tail.len()
        )));
    }
    let payload_len = r.u32()? as usize;
    let payload = r.take(payload_len)?;
    r.finish()?;
    let blocks = decode_kv_batch(payload)
        .map_err(|e| TransportError::Corrupt(format!("KV batch decode failed: {e}")))?;
    validate_transfer(&handle, &blocks)?;
    Ok(PrefillReply::Ok {
        result: PrefillResult {
            handle,
            first_token,
            context_tail,
        },
        blocks,
    })
}

// ---- decode RPC ----

fn encode_decode_request_with_magic(
    req: &DecodeRequest,
    blocks: &[KvBlock],
    magic: [u8; 8],
    overrides: &SamplerOverrides,
) -> Result<Vec<u8>, TransportError> {
    let max_new = u32::try_from(req.max_new).map_err(|_| {
        TransportError::Corrupt(format!("max_new {} does not fit in RPC u32", req.max_new))
    })?;
    let payload = try_encode_kv_batch(blocks)
        .map_err(|e| TransportError::Corrupt(format!("KV batch encode failed: {e}")))?;
    let mut out = Vec::new();
    out.extend_from_slice(&magic);
    put_u32(&mut out, RPC_VERSION);
    put_handle(&mut out, &req.handle)?;
    put_u32(&mut out, req.first_token);
    put_u32(&mut out, max_new);
    match req.eos {
        Some(eos) => {
            out.push(1);
            put_u32(&mut out, eos);
        }
        None => out.push(0),
    }
    put_u32_vec(&mut out, &req.context_tail)?;
    put_bytes(&mut out, &payload)?;
    if !overrides.is_empty() {
        put_sampler_overrides(&mut out, overrides);
    }
    Ok(out)
}

fn parse_decode_request(
    bytes: &[u8],
) -> Result<(bool, DecodeRequest, Vec<KvBlock>, SamplerOverrides), TransportError> {
    if bytes.len() < 8 {
        return Err(TransportError::Corrupt("short decode request".into()));
    }
    let (streaming, magic) = if bytes[0..8] == DSTM_MAGIC {
        (true, DSTM_MAGIC)
    } else if bytes[0..8] == DREQ_MAGIC {
        (false, DREQ_MAGIC)
    } else {
        return Err(TransportError::Corrupt("bad decode RPC magic".into()));
    };
    let mut r = Reader::new(bytes);
    r.magic(&magic)?;
    r.version()?;
    let handle = r.handle()?;
    let first_token = r.u32()?;
    let max_new = r.u32()? as usize;
    let eos_flag = r.u8()?;
    let eos = match eos_flag {
        0 => None,
        1 => Some(r.u32()?),
        other => return Err(TransportError::Corrupt(format!("bad eos flag {other}"))),
    };
    let context_tail = r.u32_vec()?;
    if context_tail.len() > 128 {
        return Err(TransportError::Corrupt(format!(
            "context_tail has {} tokens (max 128)",
            context_tail.len()
        )));
    }
    let payload_len = r.u32()? as usize;
    let payload = r.take(payload_len)?;
    let overrides = r.sampler_overrides()?;
    r.finish()?;
    let blocks = decode_kv_batch(payload)
        .map_err(|e| TransportError::Corrupt(format!("KV batch decode failed: {e}")))?;
    validate_transfer(&handle, &blocks)?;
    Ok((
        streaming,
        DecodeRequest {
            handle,
            first_token,
            max_new,
            eos,
            context_tail,
        },
        blocks,
        overrides,
    ))
}

fn encode_token_frame(token: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&DTKN_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    put_u32(&mut out, token);
    out
}

fn parse_token_frame(bytes: &[u8]) -> Result<u32, TransportError> {
    let mut r = Reader::new(bytes);
    r.magic(&DTKN_MAGIC)?;
    r.version()?;
    let token = r.u32()?;
    r.finish()?;
    Ok(token)
}

fn encode_decode_ok(tokens: &[u32]) -> Result<Vec<u8>, TransportError> {
    let mut out = Vec::new();
    out.extend_from_slice(&DRSP_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    out.push(0);
    put_u32_vec(&mut out, tokens)?;
    Ok(out)
}

fn encode_decode_err(message: &str) -> Result<Vec<u8>, TransportError> {
    let mut out = Vec::new();
    out.extend_from_slice(&DRSP_MAGIC);
    put_u32(&mut out, RPC_VERSION);
    out.push(1);
    put_bytes(&mut out, message.as_bytes())?;
    Ok(out)
}

fn parse_decode_reply(bytes: &[u8]) -> Result<Result<Vec<u32>, String>, TransportError> {
    let mut r = Reader::new(bytes);
    r.magic(&DRSP_MAGIC)?;
    r.version()?;
    let status = r.u8()?;
    let reply = match status {
        0 => Ok(r.u32_vec()?),
        1 => {
            let len = r.u32()? as usize;
            let bytes = r.take(len)?;
            Err(String::from_utf8_lossy(bytes).into_owned())
        }
        other => return Err(TransportError::Corrupt(format!("unknown status {other}"))),
    };
    r.finish()?;
    Ok(reply)
}

// ---- services ----

/// Handle to a spawned RPC worker service.
pub struct ServiceHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    requests: Arc<AtomicU64>,
}

impl ServiceHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Number of parsed RPC requests handled by this service so far.
    pub fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

struct ActiveRpcConnection(Arc<AtomicUsize>);

impl Drop for ActiveRpcConnection {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn accept_loop<F>(
    listener: TcpListener,
    stop: Arc<AtomicBool>,
    cfg: Arc<RpcConfig>,
    handler: F,
) where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    let handler = Arc::new(handler);
    let active = Arc::new(AtomicUsize::new(0));
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                if active.load(Ordering::SeqCst) >= cfg.max_connections {
                    drop(stream);
                    continue;
                }
                active.fetch_add(1, Ordering::SeqCst);
                let guard = ActiveRpcConnection(Arc::clone(&active));
                let handler = Arc::clone(&handler);
                let io_timeout = cfg.io_timeout;
                let _ = thread::Builder::new()
                    .name("0z-rpc-conn".into())
                    .spawn(move || {
                        let _guard = guard;
                        set_timeouts(&stream, io_timeout);
                        handler(stream);
                    });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Spawn a TCP prefill worker service on `addr` (e.g. `127.0.0.1:0`).
pub fn spawn_prefill_service(
    addr: &str,
    model: Arc<Model>,
    sampler: SamplerConfig,
    block_size: usize,
) -> std::io::Result<ServiceHandle> {
    spawn_prefill_service_with_config(addr, model, sampler, block_size, RpcConfig::default())
}

/// Spawn a TCP prefill worker service with explicit runtime limits.
pub fn spawn_prefill_service_with_config(
    addr: &str,
    model: Arc<Model>,
    sampler: SamplerConfig,
    block_size: usize,
    config: RpcConfig,
) -> std::io::Result<ServiceHandle> {
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    let base_sampler = sampler.clone();
    let worker = Arc::new(Mutex::new(PrefillWorker::new_shared(
        model,
        sampler,
        block_size,
        CaptureTransport::new(),
    )));
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let requests = Arc::new(AtomicU64::new(0));
    let requests_thread = Arc::clone(&requests);
    let config = Arc::new(config);
    let config_handler = Arc::clone(&config);
    thread::Builder::new()
        .name("0z-prefill-svc".into())
        .spawn(move || {
            accept_loop(listener, stop_thread, config, move |mut stream| {
                let response: Result<Vec<u8>, TransportError> = (|| {
                    let msg = recv_msg_with_config(&mut stream, &config_handler)?;
                    let (request_id, prompt, overrides) = parse_prefill_request(&msg)?;
                    requests_thread.fetch_add(1, Ordering::Relaxed);
                    let merged = overrides.apply(&base_sampler);
                    let mut w = match worker.lock() {
                        Ok(w) => w,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    let result = w
                        .prefill_and_handoff_with_sampler(request_id, &prompt, &merged)
                        .map_err(|e| e.to_string());
                    match result {
                        Ok(pr) => {
                            let blocks = w
                                .transport
                                .take_blocks(&pr.handle)
                                .ok_or_else(|| "prefill worker did not emit KV blocks".to_string());
                            match blocks {
                                Ok(blocks) => encode_prefill_ok(&pr, &blocks),
                                Err(e) => encode_prefill_err(&e),
                            }
                        }
                        Err(e) => encode_prefill_err(&e),
                    }
                })();
                if let Ok(resp) = response {
                    let _ = send_msg(&mut stream, &resp);
                }
            });
        })?;
    Ok(ServiceHandle {
        addr: local_addr,
        stop,
        requests,
    })
}

/// Spawn a TCP decode worker service on `addr` (e.g. `127.0.0.1:0`).
pub fn spawn_decode_service(
    addr: &str,
    model: Arc<Model>,
    sampler: SamplerConfig,
    block_size: usize,
) -> std::io::Result<ServiceHandle> {
    spawn_decode_service_with_config(addr, model, sampler, block_size, RpcConfig::default())
}

/// Spawn a TCP decode worker service with explicit runtime limits.
pub fn spawn_decode_service_with_config(
    addr: &str,
    model: Arc<Model>,
    sampler: SamplerConfig,
    block_size: usize,
    config: RpcConfig,
) -> std::io::Result<ServiceHandle> {
    let listener = TcpListener::bind(addr)?;
    let local_addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    let base_sampler = sampler.clone();
    let worker = Arc::new(Mutex::new(DecodeWorker::new_shared(
        model,
        sampler,
        block_size,
        OneShotTransport::new(KvHandle::new(0, 0, block_size, 1, 1, 1), Vec::new()),
    )));
    let stop = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let requests = Arc::new(AtomicU64::new(0));
    let requests_thread = Arc::clone(&requests);
    let config = Arc::new(config);
    let config_handler = Arc::clone(&config);
    thread::Builder::new()
        .name("0z-decode-svc".into())
        .spawn(move || {
            accept_loop(listener, stop_thread, config, move |mut stream| {
                let msg = match recv_msg_with_config(&mut stream, &config_handler) {
                    Ok(msg) => msg,
                    Err(_) => return,
                };
                let (streaming, req, blocks, overrides) = match parse_decode_request(&msg) {
                    Ok(v) => {
                        requests_thread.fetch_add(1, Ordering::Relaxed);
                        v
                    }
                    Err(e) => {
                        if let Ok(resp) = encode_decode_err(&e.to_string()) {
                            let _ = send_msg(&mut stream, &resp);
                        }
                        return;
                    }
                };
                let merged = overrides.apply(&base_sampler);
                let mut w = match worker.lock() {
                    Ok(w) => w,
                    Err(poisoned) => poisoned.into_inner(),
                };
                w.transport = OneShotTransport::new(req.handle.clone(), blocks);
                if streaming {
                    let mut alive = true;
                    let result = w.decode_controlled_with_sampler(&req, &merged, |tok| {
                        if !alive {
                            return false;
                        }
                        if send_msg(&mut stream, &encode_token_frame(tok)).is_ok() {
                            true
                        } else {
                            alive = false;
                            false
                        }
                    });
                    if !alive {
                        return;
                    }
                    let resp = match result {
                        Ok(res) => encode_decode_ok(&res.tokens),
                        Err(e) => encode_decode_err(&e.to_string()),
                    };
                    if let Ok(resp) = resp {
                        let _ = send_msg(&mut stream, &resp);
                    }
                } else {
                    let resp = match w.decode_with_sampler(&req, &merged, |_| {}) {
                        Ok(res) => encode_decode_ok(&res.tokens),
                        Err(e) => encode_decode_err(&e.to_string()),
                    };
                    if let Ok(resp) = resp {
                        let _ = send_msg(&mut stream, &resp);
                    }
                }
            });
        })?;
    Ok(ServiceHandle {
        addr: local_addr,
        stop,
        requests,
    })
}

// ---- clients ----

fn connect_client(addr: SocketAddr, cfg: &RpcConfig) -> Result<TcpStream, ServeError> {
    let stream = TcpStream::connect_timeout(&addr, cfg.io_timeout)
        .map_err(|e| ServeError::Transport(TransportError::Io(e.to_string())))?;
    set_timeouts(&stream, cfg.io_timeout);
    Ok(stream)
}

/// Client for a remote prefill service.
#[derive(Debug, Clone)]
pub struct PrefillClient {
    addr: SocketAddr,
    config: RpcConfig,
}

impl PrefillClient {
    pub fn new(addr: SocketAddr) -> Self {
        PrefillClient {
            addr,
            config: RpcConfig::default(),
        }
    }

    /// Construct a client with explicit connect/read limits.
    pub fn with_config(addr: SocketAddr, config: RpcConfig) -> Self {
        PrefillClient { addr, config }
    }

    pub fn from_addr<A: ToSocketAddrs>(addr: A) -> Result<Self, TransportError> {
        let addr = resolve_addr(addr, "prefill")?;
        Ok(PrefillClient::new(addr))
    }

    /// Resolve an address and construct a client with explicit limits.
    pub fn from_addr_with_config<A: ToSocketAddrs>(
        addr: A,
        config: RpcConfig,
    ) -> Result<Self, TransportError> {
        let addr = resolve_addr(addr, "prefill")?;
        Ok(PrefillClient::with_config(addr, config))
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn config(&self) -> &RpcConfig {
        &self.config
    }

    /// Run prefill remotely; returns the handoff result and transferable blocks.
    pub fn prefill(
        &self,
        request_id: u64,
        prompt: &[u32],
    ) -> Result<(PrefillResult, Vec<KvBlock>), ServeError> {
        self.prefill_with_sampler(request_id, prompt, &SamplerOverrides::default())
    }

    /// Run prefill remotely with per-request sampler overrides.
    pub fn prefill_with_sampler(
        &self,
        request_id: u64,
        prompt: &[u32],
        overrides: &SamplerOverrides,
    ) -> Result<(PrefillResult, Vec<KvBlock>), ServeError> {
        if prompt.len() > u32::MAX as usize {
            return Err(ServeError::Invalid("prompt too long for RPC".into()));
        }
        let mut stream = connect_client(self.addr, &self.config)?;
        let msg = encode_prefill_request(request_id, prompt, overrides)?;
        send_msg(&mut stream, &msg)?;
        let reply = recv_msg_with_config(&mut stream, &self.config)?;
        match parse_prefill_reply(&reply)? {
            PrefillReply::Ok { result, blocks } => Ok((result, blocks)),
            PrefillReply::Err(e) => Err(ServeError::Invalid(e)),
        }
    }
}

fn resolve_addr<A: ToSocketAddrs>(
    addr: A,
    service: &str,
) -> Result<SocketAddr, TransportError> {
    addr.to_socket_addrs()
        .map_err(|e| TransportError::Io(e.to_string()))?
        .next()
        .ok_or_else(|| TransportError::Io(format!("could not resolve {service} address")))
}

/// Client for a remote decode service.
#[derive(Debug, Clone)]
pub struct DecodeClient {
    addr: SocketAddr,
    config: RpcConfig,
}

impl DecodeClient {
    pub fn new(addr: SocketAddr) -> Self {
        DecodeClient {
            addr,
            config: RpcConfig::default(),
        }
    }

    /// Construct a client with explicit connect/read limits.
    pub fn with_config(addr: SocketAddr, config: RpcConfig) -> Self {
        DecodeClient { addr, config }
    }

    pub fn from_addr<A: ToSocketAddrs>(addr: A) -> Result<Self, TransportError> {
        let addr = resolve_addr(addr, "decode")?;
        Ok(DecodeClient::new(addr))
    }

    /// Resolve an address and construct a client with explicit limits.
    pub fn from_addr_with_config<A: ToSocketAddrs>(
        addr: A,
        config: RpcConfig,
    ) -> Result<Self, TransportError> {
        let addr = resolve_addr(addr, "decode")?;
        Ok(DecodeClient::with_config(addr, config))
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn config(&self) -> &RpcConfig {
        &self.config
    }

    fn validate_req(req: &DecodeRequest, blocks: &[KvBlock]) -> Result<(), ServeError> {
        if req.max_new > u32::MAX as usize {
            return Err(ServeError::Invalid(format!(
                "max_new {} does not fit in RPC u32",
                req.max_new
            )));
        }
        let h = &req.handle;
        for (name, value) in [
            ("token_count", h.token_count),
            ("block_size", h.block_size),
            ("kv_layers", h.kv_layers),
            ("n_kv_heads", h.n_kv_heads),
            ("head_dim", h.head_dim),
            ("num_blocks", h.num_blocks),
        ] {
            if value > u32::MAX as usize {
                return Err(ServeError::Invalid(format!(
                    "{name} {value} does not fit in RPC u32"
                )));
            }
        }
        validate_transfer(h, blocks)?;
        Ok(())
    }

    /// Run decode remotely, forwarding the prompt KV blocks.
    pub fn decode(
        &self,
        req: &DecodeRequest,
        blocks: &[KvBlock],
    ) -> Result<DecodeResult, ServeError> {
        self.decode_with_sampler(req, blocks, &SamplerOverrides::default())
    }

    /// Run decode remotely with per-request sampler overrides.
    pub fn decode_with_sampler(
        &self,
        req: &DecodeRequest,
        blocks: &[KvBlock],
        overrides: &SamplerOverrides,
    ) -> Result<DecodeResult, ServeError> {
        Self::validate_req(req, blocks)?;
        let mut stream = connect_client(self.addr, &self.config)?;
        let msg = encode_decode_request_with_magic(req, blocks, DREQ_MAGIC, overrides)?;
        send_msg(&mut stream, &msg)?;
        let reply = recv_msg_with_config(&mut stream, &self.config)?;
        match parse_decode_reply(&reply)? {
            Ok(tokens) => Ok(DecodeResult {
                request_id: req.handle.request_id,
                tokens,
            }),
            Err(e) => Err(ServeError::Invalid(e)),
        }
    }

    /// Streaming decode: invokes `on_token` for each token frame as the decode
    /// worker produces it. Returning `false` from `on_token` stops the client
    /// early: the connection is closed and `DecodeResult` contains tokens seen
    /// so far. The worker's token send then fails and it aborts via
    /// `DecodeWorker::decode_controlled` (best-effort cancellation).
    pub fn decode_stream<F: FnMut(u32) -> bool>(
        &self,
        req: &DecodeRequest,
        blocks: &[KvBlock],
        on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        self.decode_stream_with_sampler(req, blocks, &SamplerOverrides::default(), on_token)
    }

    /// Streaming decode with per-request sampler overrides.
    pub fn decode_stream_with_sampler<F: FnMut(u32) -> bool>(
        &self,
        req: &DecodeRequest,
        blocks: &[KvBlock],
        overrides: &SamplerOverrides,
        mut on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        Self::validate_req(req, blocks)?;
        let mut stream = connect_client(self.addr, &self.config)?;
        let msg = encode_decode_request_with_magic(req, blocks, DSTM_MAGIC, overrides)?;
        send_msg(&mut stream, &msg)?;
        let mut seen = Vec::new();
        loop {
            let frame = recv_msg_with_config(&mut stream, &self.config)?;
            if frame.len() >= 8 && frame[0..8] == DRSP_MAGIC {
                return match parse_decode_reply(&frame)? {
                    Ok(tokens) => {
                        // Tokens actually delivered via callback are
                        // authoritative; fall back to the final frame only if
                        // no per-token frames were sent.
                        let tokens = if seen.is_empty() { tokens } else { seen };
                        Ok(DecodeResult {
                            request_id: req.handle.request_id,
                            tokens,
                        })
                    }
                    Err(e) => Err(ServeError::Invalid(e)),
                };
            }
            if frame.len() >= 8 && frame[0..8] == DTKN_MAGIC {
                let token = parse_token_frame(&frame)?;
                seen.push(token);
                if !on_token(token) {
                    drop(stream);
                    return Ok(DecodeResult {
                        request_id: req.handle.request_id,
                        tokens: seen,
                    });
                }
                continue;
            }
            return Err(ServeError::Transport(TransportError::Corrupt(
                "unexpected frame in decode stream".into(),
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clients_accept_custom_rpc_config() {
        let addr: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let cfg = RpcConfig {
            max_message_bytes: 1024,
            max_connections: 2,
            io_timeout: Duration::from_millis(100),
            message_deadline: Duration::from_millis(250),
        };
        let pre = PrefillClient::with_config(addr, cfg.clone());
        assert_eq!(pre.addr(), addr);
        assert_eq!(pre.config().max_message_bytes, 1024);
        assert_eq!(pre.config().message_deadline, Duration::from_millis(250));
        let dec = DecodeClient::from_addr_with_config("127.0.0.1:9", cfg).unwrap();
        assert_eq!(dec.addr(), addr);
        assert_eq!(dec.config().max_connections, 2);
    }

    #[test]
    fn recv_msg_deadline_bounds_trickled_frame() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let writer = thread::spawn(move || {
            let mut sock = TcpStream::connect(addr).unwrap();
            for _ in 0..30 {
                if sock.write_all(b"\x01").is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
        });
        let (mut server, _) = listener.accept().unwrap();
        let deadline = Instant::now() + Duration::from_millis(100);
        let start = Instant::now();
        let err = recv_msg_with_deadline(&mut server, deadline).unwrap_err();
        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );
        assert!(
            start.elapsed() < Duration::from_millis(800),
            "trickled RPC frame was not bounded: {:?}",
            start.elapsed()
        );
        drop(server);
        writer.join().unwrap();
    }
}
