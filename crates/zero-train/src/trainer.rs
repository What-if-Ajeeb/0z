//! Training loop glue: forward graph -> backward -> grad clip -> AdamW -> weights.

use zero_core::ModelConfig;
use zero_model::Weights;

use crate::graph::{flatten_weights, write_flat, TrainGraph};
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


    /// Serialized AdamW state for checkpoint sidecar resume.
    pub fn optimizer_state(&self) -> Vec<u8> {
        self.opt.state_bytes()
    }

    /// Load AdamW state matching the current model tensor layout.
    pub fn load_optimizer_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        let lens: Vec<usize> = flatten_weights(&self.weights, &self.cfg)
            .iter()
            .map(|p| p.data.len())
            .collect();
        self.opt.load_state_bytes(bytes, &lens)
    }

    /// Forward-only loss (e.g. for evaluation).
    pub fn eval_loss(&self, input: &[u32], targets: &[u32]) -> f32 {
        self.eval_loss_masked(input, targets, None)
    }

    pub fn eval_loss_masked(
        &self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> f32 {
        let mut g = TrainGraph::new(self.cfg.clone(), &self.weights);
        let loss_id = g.forward_loss_masked(input, targets, mask);
        g.tape.data(loss_id)[0]
    }

    /// One full training step (forward + backward + AdamW update).
    pub fn train_step(&mut self, input: &[u32], targets: &[u32]) -> StepStats {
        self.train_step_masked(input, targets, None)
    }

    pub fn train_step_masked(
        &mut self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> StepStats {
        let mut g = TrainGraph::new(self.cfg.clone(), &self.weights);
        let loss_id = g.forward_loss_masked(input, targets, mask);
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
