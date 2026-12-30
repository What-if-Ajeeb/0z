//! Training loop glue: forward graph -> backward -> grad clip -> AdamW -> weights.

use zero_core::ModelConfig;
use zero_model::Weights;

use crate::graph::{write_flat, TrainGraph};
use crate::optim::{AdamW, AdamWConfig};

#[derive(Debug, Clone, Copy)]
pub struct StepStats {
    pub loss: f32,
    pub grad_norm: f32,
    pub tokens: usize,
}

pub struct Trainer {
    pub cfg: ModelConfig,
    pub weights: Weights,
    pub opt: AdamW,
    pub steps: u64,
}

impl Trainer {
    pub fn new(cfg: ModelConfig, weights: Weights, opt_cfg: AdamWConfig) -> Self {
        Trainer { cfg, weights, opt: AdamW::new(opt_cfg), steps: 0 }
    }

    /// Forward-only loss (e.g. for evaluation).
    pub fn eval_loss(&self, input: &[u32], targets: &[u32]) -> f32 {
        let mut g = TrainGraph::new(self.cfg.clone(), &self.weights);
        let loss_id = g.forward_loss(input, targets);
        g.tape.data(loss_id)[0]
    }

    /// One full training step (forward + backward + AdamW update).
    pub fn train_step(&mut self, input: &[u32], targets: &[u32]) -> StepStats {
        let mut g = TrainGraph::new(self.cfg.clone(), &self.weights);
        let loss_id = g.forward_loss(input, targets);
        let loss = g.tape.data(loss_id)[0];
        g.tape.backward(loss_id);

        let mut params = g.params();
        let grads = g.grads();
        let grad_norm = self.opt.step(&mut params, &grads);
        write_flat(&mut self.weights, &self.cfg, &params);
        self.steps += 1;
        StepStats { loss, grad_norm, tokens: input.len() }
    }
}
