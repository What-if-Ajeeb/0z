//! Loss aggregation helpers.
//!
//! Evaluation reports use canonical token-weighted loss:
//! `sum(sample_mean_loss * supervised_token_weight) / sum(supervised_token_weight)`.
//! Sample-averaged loss is kept separately and explicitly labelled; it is not
//! the canonical aggregate.

/// Sum of positive (supervised) target weights for one sample.
///
/// `None` means every target position is supervised with weight 1. Masked
/// positions with weight 0 are excluded; non-finite/negative weights are also
/// ignored so malformed masks cannot poison validation totals.
pub fn supervised_token_weight(mask: Option<&[f32]>, targets_len: usize) -> f64 {
    match mask {
        None => targets_len as f64,
        Some(m) => m
            .iter()
            .filter(|w| w.is_finite() && **w > 0.0)
            .map(|&w| w as f64)
            .sum(),
    }
}

/// Accumulates per-sample mean losses into canonical token-weighted loss and
/// a separately labelled sample-averaged loss.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LossAccumulator {
    weighted_loss_sum: f64,
    supervised_token_weight: f64,
    sample_mean_loss_sum: f64,
    samples_evaluated: usize,
    nonfinite_samples: usize,
}

impl LossAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one sample with an explicit positive supervised-token weight.
    ///
    /// Returns `true` when the sample contributed to the totals. Zero/negative
    /// weights and non-finite losses are excluded; non-finite losses increment
    /// [`Self::nonfinite_samples`].
    pub fn add_weighted(&mut self, sample_mean_loss: f32, supervised_weight: f64) -> bool {
        if !supervised_weight.is_finite() || supervised_weight <= 0.0 {
            return false;
        }
        if !sample_mean_loss.is_finite() {
            self.nonfinite_samples += 1;
            return false;
        }
        let loss = sample_mean_loss as f64;
        self.weighted_loss_sum += loss * supervised_weight;
        self.supervised_token_weight += supervised_weight;
        self.sample_mean_loss_sum += loss;
        self.samples_evaluated += 1;
        true
    }

    /// Add one sample using its mask/target length to determine the weight.
    pub fn add_sample(
        &mut self,
        sample_mean_loss: f32,
        mask: Option<&[f32]>,
        targets_len: usize,
    ) -> bool {
        let weight = supervised_token_weight(mask, targets_len);
        self.add_weighted(sample_mean_loss, weight)
    }

    /// Canonical aggregate: total supervised loss / total supervised tokens.
    pub fn token_weighted_loss(&self) -> Option<f64> {
        if self.supervised_token_weight > 0.0 {
            Some(self.weighted_loss_sum / self.supervised_token_weight)
        } else {
            None
        }
    }

    /// Diagnostic only: unweighted mean of per-sample mean losses.
    pub fn sample_averaged_loss(&self) -> Option<f64> {
        if self.samples_evaluated > 0 {
            Some(self.sample_mean_loss_sum / self.samples_evaluated as f64)
        } else {
            None
        }
    }

    pub fn supervised_tokens(&self) -> f64 {
        self.supervised_token_weight
    }

    pub fn samples_evaluated(&self) -> usize {
        self.samples_evaluated
    }

    pub fn nonfinite_samples(&self) -> usize {
        self.nonfinite_samples
    }

    pub fn is_empty(&self) -> bool {
        self.samples_evaluated == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn token_weighted_loss_is_invariant_to_batching_and_order() {
        let (l1, w1) = (2.0f32, 2.0f64);
        let (l2, w2) = (4.0f32, 6.0f64);
        let (l3, w3) = (8.0f32, 2.0f64);

        let mut all = LossAccumulator::new();
        all.add_weighted(l1, w1);
        all.add_weighted(l2, w2);
        all.add_weighted(l3, w3);

        let mut split = LossAccumulator::new();
        {
            let mut batch_a = LossAccumulator::new();
            batch_a.add_weighted(l1, w1);
            batch_a.add_weighted(l2, w2);
            let batch_a_loss = batch_a.token_weighted_loss().unwrap();
            let batch_a_weight = batch_a.supervised_tokens();
            split.add_weighted(batch_a_loss as f32, batch_a_weight);
        }
        {
            let mut batch_b = LossAccumulator::new();
            batch_b.add_weighted(l3, w3);
            let batch_b_loss = batch_b.token_weighted_loss().unwrap();
            let batch_b_weight = batch_b.supervised_tokens();
            split.add_weighted(batch_b_loss as f32, batch_b_weight);
        }

        let mut reversed = LossAccumulator::new();
        reversed.add_weighted(l3, w3);
        reversed.add_weighted(l2, w2);
        reversed.add_weighted(l1, w1);

        let expected = (2.0 * 2.0 + 4.0 * 6.0 + 8.0 * 2.0) / (2.0 + 6.0 + 2.0);
        approx(all.token_weighted_loss().unwrap(), expected);
        approx(4.4, expected);
        // Grouping through rounded batch means can differ at f32 precision,
        // but the token-weighted result remains stable at report precision.
        assert!((split.token_weighted_loss().unwrap() - expected).abs() < 1e-5);
        approx(reversed.token_weighted_loss().unwrap(), expected);
        approx(all.sample_averaged_loss().unwrap(), 14.0 / 3.0);
    }

    #[test]
    fn zero_supervised_tokens_and_nonfinite_losses_are_safe() {
        let mut acc = LossAccumulator::new();
        assert!(!acc.add_sample(1.0, Some(&[0.0, 0.0]), 2));
        assert!(!acc.add_sample(1.0, None, 0));
        assert!(!acc.add_weighted(f32::NAN, 3.0));
        assert_eq!(acc.nonfinite_samples(), 1);
        assert_eq!(acc.samples_evaluated(), 0);
        assert_eq!(acc.token_weighted_loss(), None);
        assert_eq!(acc.sample_averaged_loss(), None);
        assert!(acc.is_empty());

        // Non-positive and non-finite mask weights do not contribute.
        let mut masked = LossAccumulator::new();
        assert!(masked.add_sample(3.0, Some(&[0.0, 1.0, -2.0, f32::NAN]), 4));
        approx(masked.supervised_tokens(), 1.0);
        approx(masked.token_weighted_loss().unwrap(), 3.0);
        assert_eq!(masked.nonfinite_samples(), 0);
    }

    #[test]
    fn mask_none_weights_by_full_target_length() {
        assert_eq!(supervised_token_weight(None, 7), 7.0);
        assert_eq!(supervised_token_weight(Some(&[0.0, 1.0, 1.0, 0.5]), 4), 2.5);
    }
}
