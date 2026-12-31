//! Collectives for distributed training: ring all-reduce over a generic
//! point-to-point transport (host reference; NCCL / CUDA P2P backend lands in a
//! later P3 step behind the same algorithm).

use std::fmt;

/// Errors from distributed collectives / planning.
#[derive(Debug, Clone)]
pub enum DistError {
    InvalidWorld(usize),
    InvalidRank { rank: usize, world: usize },
    Truncated { expected: usize, got: usize },
    InvalidArgument(String),
    Transport(String),
}

impl fmt::Display for DistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DistError::InvalidWorld(w) => write!(f, "world size must be > 0, got {w}"),
            DistError::InvalidRank { rank, world } => {
                write!(f, "rank {rank} out of range for world {world}")
            }
            DistError::Truncated { expected, got } => {
                write!(f, "message length mismatch: expected {expected}, got {got}")
            }
            DistError::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            DistError::Transport(m) => write!(f, "transport error: {m}"),
        }
    }
}

impl std::error::Error for DistError {}

/// Point-to-point transport between ranks. `send` may buffer/queue the message;
/// `recv` blocks until the message with `(src, tag)` arrives.
pub trait Transport {
    fn rank(&self) -> usize;
    fn world(&self) -> usize;
    fn send(&mut self, dst: usize, tag: u32, data: &[f32]) -> Result<(), DistError>;
    fn recv(&mut self, src: usize, tag: u32) -> Result<Vec<f32>, DistError>;
}

fn chunk_table(len: usize, world: usize) -> Vec<(usize, usize)> {
    let base = len / world;
    let rem = len % world;
    let mut table = Vec::with_capacity(world);
    let mut off = 0usize;
    for i in 0..world {
        let size = base + usize::from(i < rem);
        table.push((off, off + size));
        off += size;
    }
    debug_assert_eq!(off, len);
    table
}

/// In-place sum all-reduce of `data` across all ranks using the ring algorithm
/// (reduce-scatter followed by all-gather), so each rank sends/receives
/// `2 * (N - 1) / N` of the buffer. Works for any `data.len()` (chunks may
/// differ in size by one element) and `world == 1` is a no-op.
///
/// After the call every rank holds the element-wise sum of all ranks' inputs.
pub fn ring_all_reduce<T: Transport + ?Sized>(
    transport: &mut T,
    data: &mut [f32],
) -> Result<(), DistError> {
    let world = transport.world();
    let rank = transport.rank();
    if world == 0 {
        return Err(DistError::InvalidWorld(world));
    }
    if rank >= world {
        return Err(DistError::InvalidRank { rank, world });
    }
    if world == 1 {
        return Ok(());
    }

    let chunks = chunk_table(data.len(), world);
    let next = (rank + 1) % world;
    let prev = (rank + world - 1) % world;

    // Reduce-scatter: after N-1 steps rank r owns fully reduced chunk (r+1)%N.
    for step in 0..world - 1 {
        let send_chunk = (rank + world - (step % world)) % world;
        let recv_chunk = (rank + world - ((step + 1) % world)) % world;
        let tag = step as u32;

        let (ss, se) = chunks[send_chunk];
        let outgoing = data[ss..se].to_vec();
        transport.send(next, tag, &outgoing)?;

        let incoming = transport.recv(prev, tag)?;
        let (rs, re) = chunks[recv_chunk];
        if incoming.len() != re - rs {
            return Err(DistError::Truncated {
                expected: re - rs,
                got: incoming.len(),
            });
        }
        for (dst, src) in data[rs..re].iter_mut().zip(incoming.iter()) {
            *dst += *src;
        }
    }

    // All-gather: at step i, send reduced chunk (rank+1-i)%N and receive
    // reduced chunk (rank-i)%N from prev; all ranks end up with every chunk.
    for step in 0..world - 1 {
        let send_chunk = (rank + world + 1 - (step % world)) % world;
        let recv_chunk = (rank + world - (step % world)) % world;
        let tag = (world + step) as u32;

        let (ss, se) = chunks[send_chunk];
        let outgoing = data[ss..se].to_vec();
        transport.send(next, tag, &outgoing)?;

        let incoming = transport.recv(prev, tag)?;
        let (rs, re) = chunks[recv_chunk];
        if incoming.len() != re - rs {
            return Err(DistError::Truncated {
                expected: re - rs,
                got: incoming.len(),
            });
        }
        data[rs..re].copy_from_slice(&incoming);
    }
    Ok(())
}

#[cfg(test)]
#[path = "collectives_tests.rs"]
mod tests;
