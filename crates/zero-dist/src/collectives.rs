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
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, Sender};

    type Message = (u32, Vec<f32>);

    struct MpscTransport {
        rank: usize,
        world: usize,
        senders: Vec<Sender<Message>>,
        rx: Receiver<Message>,
    }

    impl Transport for MpscTransport {
        fn rank(&self) -> usize {
            self.rank
        }
        fn world(&self) -> usize {
            self.world
        }
        fn send(&mut self, dst: usize, tag: u32, data: &[f32]) -> Result<(), DistError> {
            self.senders[dst]
                .send((tag, data.to_vec()))
                .map_err(|e| DistError::Transport(e.to_string()))
        }
        fn recv(&mut self, _src: usize, tag: u32) -> Result<Vec<f32>, DistError> {
            let (got_tag, data) = self
                .rx
                .recv()
                .map_err(|e| DistError::Transport(e.to_string()))?;
            if got_tag != tag {
                return Err(DistError::Transport(format!(
                    "unexpected tag {got_tag}, wanted {tag}"
                )));
            }
            Ok(data)
        }
    }

    fn run_ring(world: usize, len: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = zero_core::Rng::new(seed);
        let inputs: Vec<Vec<f32>> = (0..world)
            .map(|_| (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect())
            .collect();
        let mut expected = vec![0.0f32; len];
        for inp in &inputs {
            for (e, v) in expected.iter_mut().zip(inp) {
                *e += *v;
            }
        }

        let (txs, rxs): (Vec<Sender<Message>>, Vec<Receiver<Message>>) =
            (0..world).map(|_| channel()).unzip();
        let all_senders: Vec<Vec<Sender<Message>>> = (0..world).map(|_| txs.clone()).collect();

        let results: Vec<(usize, Vec<f32>)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, (rx, senders)) in rxs.into_iter().zip(all_senders).enumerate() {
                let mut data = inputs[rank].clone();
                handles.push(scope.spawn(move || {
                    let mut t = MpscTransport {
                        rank,
                        world,
                        senders,
                        rx,
                    };
                    ring_all_reduce(&mut t, &mut data).expect("ring all-reduce");
                    (rank, data)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (rank, data) in &results {
            for (i, (got, want)) in data.iter().zip(&expected).enumerate() {
                assert!(
                    (got - want).abs() < 1e-4,
                    "world={world} len={len} rank={rank} idx={i}: got {got}, want {want}"
                );
            }
        }
        results.into_iter().map(|(_, d)| d).collect()
    }

    #[test]
    fn ring_all_reduce_matches_sum_for_various_worlds_and_lengths() {
        for &world in &[1usize, 2, 3, 4, 8] {
            for &len in &[0usize, 1, 5, 16, 17, 100] {
                let _ = run_ring(world, len, 100 + world as u64 * 31 + len as u64);
            }
        }
    }

    #[test]
    fn ring_rejects_bad_rank_or_world() {
        let (tx, rx) = channel();
        let mut t = MpscTransport {
            rank: 5,
            world: 2,
            senders: vec![tx.clone(), tx],
            rx,
        };
        assert!(matches!(
            ring_all_reduce(&mut t, &mut [1.0]),
            Err(DistError::InvalidRank { .. })
        ));
    }
}
