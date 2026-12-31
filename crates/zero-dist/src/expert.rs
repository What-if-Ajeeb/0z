//! Expert-parallel routing plan: contiguous expert shards per rank and the
//! token dispatch table (ordered by destination rank, local expert, token).
//!
//! This is the host-side plan that the CUDA EP all-to-all kernels will consume.

use crate::DistError;

/// One token-to-expert assignment (a token appears `top_k` times).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenRoute {
    pub token: usize,
    pub expert: usize,
    pub weight: f32,
    /// Index of this assignment in the original flat assignment order.
    pub slot: usize,
}

/// Routes destined for one rank, grouped contiguously by expert.
#[derive(Debug, Clone)]
pub struct RankDispatch {
    pub rank: usize,
    /// Local experts owned by this rank (global expert ids).
    pub local_experts: Vec<usize>,
    pub routes: Vec<TokenRoute>,
    /// Number of routed assignments per local expert (same order as local_experts).
    pub counts: Vec<usize>,
}

/// Complete all-to-all dispatch plan for one batch.
#[derive(Debug, Clone)]
pub struct DispatchPlan {
    pub world: usize,
    pub num_experts: usize,
    pub experts_per_rank: usize,
    pub per_rank: Vec<RankDispatch>,
    /// Total assignments per global expert.
    pub expert_counts: Vec<usize>,
}

impl DispatchPlan {
    pub fn total_assignments(&self) -> usize {
        self.expert_counts.iter().sum()
    }
}

/// Validate an expert-parallel layout and return the number of local experts
/// per rank. Requires `num_experts % world == 0`.
pub fn experts_per_rank(world: usize, num_experts: usize) -> Result<usize, DistError> {
    if world == 0 {
        return Err(DistError::InvalidWorld(world));
    }
    if num_experts == 0 || !num_experts.is_multiple_of(world) {
        return Err(DistError::InvalidArgument(format!(
            "num_experts ({num_experts}) must be a positive multiple of world ({world})"
        )));
    }
    Ok(num_experts / world)
}

/// Owner rank of a global expert (contiguous shards).
pub fn expert_owner(expert: usize, world: usize, num_experts: usize) -> Result<usize, DistError> {
    let per = experts_per_rank(world, num_experts)?;
    if expert >= num_experts {
        return Err(DistError::InvalidArgument(format!(
            "expert {expert} >= num_experts {num_experts}"
        )));
    }
    Ok(expert / per)
}

/// Local expert id (0..experts_per_rank) on its owner rank.
pub fn local_expert_id(
    expert: usize,
    world: usize,
    num_experts: usize,
) -> Result<usize, DistError> {
    let per = experts_per_rank(world, num_experts)?;
    if expert >= num_experts {
        return Err(DistError::InvalidArgument(format!(
            "expert {expert} >= num_experts {num_experts}"
        )));
    }
    Ok(expert % per)
}

/// Build the expert-parallel all-to-all dispatch table.
///
/// `selected[t]` is the list of `(expert, weight)` chosen by the router for
/// token `t`. Routes per rank are sorted by `(expert, token, slot)` and each
/// rank's `counts` are contiguous expert-group lengths.
pub fn plan_dispatch(
    selected: &[Vec<(usize, f32)>],
    world: usize,
    num_experts: usize,
) -> Result<DispatchPlan, DistError> {
    let per = experts_per_rank(world, num_experts)?;

    let mut per_rank: Vec<RankDispatch> = (0..world)
        .map(|rank| RankDispatch {
            rank,
            local_experts: (rank * per..(rank + 1) * per).collect(),
            routes: Vec::new(),
            counts: vec![0; per],
        })
        .collect();
    let mut expert_counts = vec![0usize; num_experts];
    let mut slot = 0usize;

    for (token, choices) in selected.iter().enumerate() {
        for &(expert, weight) in choices {
            if expert >= num_experts {
                return Err(DistError::InvalidArgument(format!(
                    "token {token}: expert {expert} >= num_experts {num_experts}"
                )));
            }
            let owner = expert / per;
            let local = expert % per;
            expert_counts[expert] += 1;
            per_rank[owner].counts[local] += 1;
            per_rank[owner].routes.push(TokenRoute {
                token,
                expert,
                weight,
                slot,
            });
            slot += 1;
        }
    }

    for dispatch in &mut per_rank {
        dispatch.routes.sort_by_key(|r| (r.expert, r.token, r.slot));
    }

    Ok(DispatchPlan {
        world,
        num_experts,
        experts_per_rank: per,
        per_rank,
        expert_counts,
    })
}

#[cfg(test)]
#[path = "expert_tests.rs"]
mod tests;
