//! KV transport trait and in-process reference implementation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use zero_model::KvBlock;

use crate::protocol::{validate_transfer, KvHandle, TransportError};

/// Abstract KV handoff channel between prefill and decode workers.
pub trait KvTransport {
    /// Ship the KV blocks for `handle` to the decode side.
    fn send_blocks(&mut self, handle: &KvHandle, blocks: Vec<KvBlock>)
        -> Result<(), TransportError>;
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
            InProcessTransport { bus: Arc::clone(&bus) },
            InProcessTransport { bus },
        )
    }

    pub fn pending(&self) -> usize {
        self.bus.lock().unwrap().order.len()
    }

    /// Inspect the queued handle for `request_id` without removing it.
    pub fn peek_handle(&self, request_id: u64) -> Option<KvHandle> {
        let bus = self.bus.lock().unwrap();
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
        let mut bus = self.bus.lock().unwrap();
        if bus.entries.contains_key(&handle.request_id) {
            return Err(TransportError::DuplicateRequest(handle.request_id));
        }
        bus.order.push(handle.request_id);
        bus.entries.insert(handle.request_id, (handle.clone(), blocks));
        Ok(())
    }

    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError> {
        let mut bus = self.bus.lock().unwrap();
        let Some((stored_handle, blocks)) = bus.entries.remove(&handle.request_id) else {
            return Err(TransportError::NotFound(handle.request_id));
        };
        bus.order.retain(|&id| id != handle.request_id);
        if &stored_handle != handle {
            // Put it back so a corrected handle can retry without data loss.
            bus.order.push(handle.request_id);
            bus.entries.insert(handle.request_id, (stored_handle, blocks));
            return Err(TransportError::HandleMismatch(
                "request handle differs from the sent handle".into(),
            ));
        }
        Ok(blocks)
    }
}
