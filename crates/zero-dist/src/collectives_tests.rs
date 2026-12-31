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
