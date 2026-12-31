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
        Trainer {
            cfg,
            weights,
            opt: AdamW::new(opt_cfg),
            steps: 0,
        }
    }

    /// Serialized AdamW state for checkpoint sidecar resume.
    pub fn optimizer_state(&self) -> Vec<u8> {
        self.opt.state_bytes()
    }

    /// Load AdamW state matching the current model tensor layout. Restores the
    /// global step counter so LR schedules resume where they left off.
    pub fn load_optimizer_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        let lens: Vec<usize> = flatten_weights(&self.weights, &self.cfg)
            .iter()
            .map(|p| p.data.len())
            .collect();
        self.opt.load_state_bytes(bytes, &lens)?;
        self.steps = self.opt.step_count;
        Ok(())
    }

    /// Forward-only loss (e.g. for evaluation).
    pub fn eval_loss(&self, input: &[u32], targets: &[u32]) -> f32 {
        self.eval_loss_masked(input, targets, None)
    }

    pub fn eval_loss_masked(&self, input: &[u32], targets: &[u32], mask: Option<&[f32]>) -> f32 {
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
        StepStats {
            loss,
            grad_norm,
            tokens: input.len(),
        }
    }

    /// One optimizer step over one or more samples (micro-batches).
    ///
    /// Gradients are weighted by the number of active target tokens per
    /// sample, so a masked SFT example contributes in proportion to its
    /// supervised reply tokens and the result equals the global token mean.
    /// Weights are updated once with the averaged gradient.
    #[allow(clippy::type_complexity)]
    pub fn train_batch_masked(&mut self, batch: &[(&[u32], &[u32], Option<&[f32]>)]) -> StepStats {
        assert!(!batch.is_empty(), "train_batch_masked: empty batch");
        if batch.len() == 1 {
            let (input, targets, mask) = batch[0];
            return self.train_step_masked(input, targets, mask);
        }

        let mut total_loss = 0.0f64;
        let mut total_weight = 0.0f64;
        let mut total_tokens = 0usize;
        let mut acc: Option<Vec<Vec<f64>>> = None;
        let mut params_next: Option<Vec<Vec<f32>>> = None;

        for &(input, targets, mask) in batch {
            let active: f64 = match mask {
                Some(m) => m.iter().map(|&x| x.max(0.0) as f64).sum(),
                None => targets.len() as f64,
            };
            if active <= 0.0 {
                continue;
            }
            let mut g = TrainGraph::new(self.cfg.clone(), &self.weights);
            let loss_id = g.forward_loss_masked(input, targets, mask);
            let loss = g.tape.data(loss_id)[0] as f64;
            g.tape.backward(loss_id);
            let grads = g.grads();
            let params = g.params();

            total_loss += loss * active;
            total_weight += active;
            total_tokens += input.len();

            match &mut acc {
                None => {
                    let weighted: Vec<Vec<f64>> = grads
                        .iter()
                        .map(|gs| gs.iter().map(|&x| x as f64 * active).collect())
                        .collect();
                    acc = Some(weighted);
                    params_next = Some(params);
                }
                Some(acc64) => {
                    for (a, gs) in acc64.iter_mut().zip(grads.iter()) {
                        for (x, &gx) in a.iter_mut().zip(gs.iter()) {
                            *x += gx as f64 * active;
                        }
                    }
                    params_next = Some(params);
                }
            }
        }

        let Some(acc64) = acc else {
            return StepStats {
                loss: 0.0,
                grad_norm: 0.0,
                tokens: 0,
            };
        };
        let grads: Vec<Vec<f32>> = acc64
            .into_iter()
            .map(|gs| gs.into_iter().map(|x| (x / total_weight) as f32).collect())
            .collect();
        let mut params = params_next.expect("params set with acc");
        let grad_norm = self.opt.step(&mut params, &grads);
        write_flat(&mut self.weights, &self.cfg, &params);
        self.steps += 1;
        StepStats {
            loss: (total_loss / total_weight) as f32,
            grad_norm,
            tokens: total_tokens,
        }
    }
}
