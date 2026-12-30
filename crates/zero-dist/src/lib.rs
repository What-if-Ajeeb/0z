//! Distributed training primitives for 0z: data-parallel ring all-reduce and
//! expert-parallel dispatch planning (host reference for P3; NCCL/CUDA P2P
//! transport plugs into the same `Transport` trait later).

pub mod collectives;
pub mod expert;

pub use collectives::{ring_all_reduce, DistError, Transport};
pub use expert::{
    expert_owner, experts_per_rank, local_expert_id, plan_dispatch, DispatchPlan, RankDispatch,
    TokenRoute,
};

/// Returns the roadmap phase that implements this crate.
pub fn phase() -> &'static str {
    "P3"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_is_p3() {
        assert_eq!(phase(), "P3");
    }
}
