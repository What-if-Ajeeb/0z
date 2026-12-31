//! KV transport trait and in-process reference implementation.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use zero_model::KvBlock;

use crate::protocol::{
    decode_transfer_frame, encode_transfer_frame, validate_transfer, KvHandle, TransportError,
    KV_FRAME_HEADER_LEN, KV_FRAME_MAGIC, KV_FRAME_VERSION,
};

/// Abstract KV handoff channel between prefill and decode workers.
pub trait KvTransport {
    /// Ship the KV blocks for `handle` to the decode side.
    fn send_blocks(
        &mut self,
        handle: &KvHandle,
        blocks: Vec<KvBlock>,
    ) -> Result<(), TransportError>;
    /// Fetch the KV blocks queued for `handle.request_id`.
    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError>;
}

#[derive(Default)]
struct Bus {
    // Preserve insertion order for deterministic FIFO behaviour / diagnostics.
    order: Vec<u64>,
    entries: HashMap<u64, (KvHandle, Vec<KvBlock>)>,
}

/// In-process mock transport: a shared FIFO map keyed by request id.
///
/// `InProcessTransport::pair()` returns a sender-side and receiver-side handle
/// sharing the same bus; both endpoints can technically send and receive,
/// which makes tests and single-process demos simple. No serialization copy is
/// performed here (blocks move by value); network transports will use
/// `KvBlock::to_bytes` / `encode_kv_batch`.
#[derive(Clone)]
pub struct InProcessTransport {
    bus: Arc<Mutex<Bus>>,
}

impl InProcessTransport {
    pub fn pair() -> (Self, Self) {
        let bus = Arc::new(Mutex::new(Bus::default()));
        (
            InProcessTransport {
                bus: Arc::clone(&bus),
            },
            InProcessTransport { bus },
        )
    }

    pub fn pending(&self) -> usize {
        self.bus
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .order
            .len()
    }

    /// Inspect the queued handle for `request_id` without removing it.
    pub fn peek_handle(&self, request_id: u64) -> Option<KvHandle> {
        let bus = self
            .bus
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        bus.entries.get(&request_id).map(|(h, _)| h.clone())
    }
}

impl KvTransport for InProcessTransport {
    fn send_blocks(
        &mut self,
        handle: &KvHandle,
        blocks: Vec<KvBlock>,
    ) -> Result<(), TransportError> {
        validate_transfer(handle, &blocks)?;
        let mut bus = self
            .bus
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if bus.entries.contains_key(&handle.request_id) {
            return Err(TransportError::DuplicateRequest(handle.request_id));
        }
        bus.order.push(handle.request_id);
        bus.entries
            .insert(handle.request_id, (handle.clone(), blocks));
        Ok(())
    }

    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError> {
        let mut bus = self
            .bus
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((stored_handle, blocks)) = bus.entries.remove(&handle.request_id) else {
            return Err(TransportError::NotFound(handle.request_id));
        };
        bus.order.retain(|&id| id != handle.request_id);
        if &stored_handle != handle {
            // Put it back so a corrected handle can retry without data loss.
            bus.order.push(handle.request_id);
            bus.entries
                .insert(handle.request_id, (stored_handle, blocks));
            return Err(TransportError::HandleMismatch(
                "request handle differs from the sent handle".into(),
            ));
        }
        Ok(blocks)
    }
}

/// TCP/framed `KvTransport`: one `0ZKVTX` frame per `send_blocks`.
///
/// `TcpTransport` wraps a connected `TcpStream` and can send and receive
/// frames on the same stream. In a typical prefill/decode pair one side only
/// sends and the other only receives; `pair_loopback()` builds such a pair on
/// `127.0.0.1:0` for tests/demos. Calls are blocking; send/recv of large KV
/// payloads should run on separate threads (or use `set_read_timeout`).
pub struct TcpTransport {
    stream: TcpStream,
    pending: Option<(KvHandle, Vec<KvBlock>)>,
}

const MAX_FRAME_PAYLOAD: usize = 1 << 30;
const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(30);

impl TcpTransport {
    pub fn from_stream(stream: TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(DEFAULT_IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(DEFAULT_IO_TIMEOUT));
        TcpTransport {
            stream,
            pending: None,
        }
    }

    pub fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self, TransportError> {
        let stream = TcpStream::connect(addr).map_err(|e| TransportError::Io(e.to_string()))?;
        Ok(Self::from_stream(stream))
    }

    pub fn accept(listener: &TcpListener) -> Result<Self, TransportError> {
        let (stream, _) = listener
            .accept()
            .map_err(|e| TransportError::Io(e.to_string()))?;
        Ok(Self::from_stream(stream))
    }

    /// Create a connected client/server pair on an ephemeral loopback port.
    pub fn pair_loopback() -> Result<(Self, Self), TransportError> {
        let listener =
            TcpListener::bind("127.0.0.1:0").map_err(|e| TransportError::Io(e.to_string()))?;
        let addr = listener
            .local_addr()
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let connector = thread::spawn(move || TcpStream::connect(addr));
        let server = Self::accept(&listener)?;
        let client_stream = connector
            .join()
            .map_err(|_| TransportError::Io("connector thread panicked".into()))?
            .map_err(|e| TransportError::Io(e.to_string()))?;
        Ok((Self::from_stream(client_stream), server))
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> Result<(), TransportError> {
        self.stream
            .set_read_timeout(timeout)
            .map_err(|e| TransportError::Io(e.to_string()))
    }

    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> Result<(), TransportError> {
        self.stream
            .set_write_timeout(timeout)
            .map_err(|e| TransportError::Io(e.to_string()))
    }

    pub fn local_addr(&self) -> Result<std::net::SocketAddr, TransportError> {
        self.stream
            .local_addr()
            .map_err(|e| TransportError::Io(e.to_string()))
    }
}

impl KvTransport for TcpTransport {
    fn send_blocks(
        &mut self,
        handle: &KvHandle,
        blocks: Vec<KvBlock>,
    ) -> Result<(), TransportError> {
        let frame = encode_transfer_frame(handle, &blocks)?;
        self.stream
            .write_all(&frame)
            .map_err(|e| TransportError::Io(e.to_string()))?;
        self.stream
            .flush()
            .map_err(|e| TransportError::Io(e.to_string()))?;
        Ok(())
    }

    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError> {
        if let Some((stored, blocks)) = self.pending.take() {
            if &stored == handle {
                return Ok(blocks);
            }
            self.pending = Some((stored, blocks));
            return Err(TransportError::HandleMismatch(
                "pending received frame has a different handle".into(),
            ));
        }
        let mut header = [0u8; KV_FRAME_HEADER_LEN];
        self.stream
            .read_exact(&mut header)
            .map_err(|e| TransportError::Io(format!("reading frame header: {e}")))?;
        if header[0..8] != KV_FRAME_MAGIC {
            return Err(TransportError::Corrupt("bad KV frame magic".into()));
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != KV_FRAME_VERSION {
            return Err(TransportError::Corrupt(format!(
                "unsupported KV frame version {version}"
            )));
        }
        let payload_len = u32::from_le_bytes(header[44..48].try_into().unwrap()) as usize;
        if payload_len > MAX_FRAME_PAYLOAD {
            return Err(TransportError::Corrupt(format!(
                "KV frame payload {payload_len} exceeds limit {MAX_FRAME_PAYLOAD}"
            )));
        }
        // Grow only as bytes actually arrive instead of reserving up to the
        // untrusted length prefix immediately.
        let mut frame = Vec::with_capacity(KV_FRAME_HEADER_LEN + payload_len.min(64 * 1024));
        frame.extend_from_slice(&header);
        let read = (&mut self.stream)
            .take(payload_len as u64)
            .read_to_end(&mut frame)
            .map_err(|e| TransportError::Io(format!("reading frame payload: {e}")))?;
        if read != payload_len || frame.len() != KV_FRAME_HEADER_LEN + payload_len {
            return Err(TransportError::Corrupt(format!(
                "truncated KV frame payload: expected {payload_len}, got {read}"
            )));
        }
        let (received_handle, blocks) = decode_transfer_frame(&frame)?;
        if &received_handle != handle {
            self.pending = Some((received_handle, blocks));
            return Err(TransportError::HandleMismatch(
                "received frame handle differs from requested handle".into(),
            ));
        }
        Ok(blocks)
    }
}
