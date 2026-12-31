use super::*;

#[test]
fn expert_layout_validation() {
    assert_eq!(experts_per_rank(8, 32).unwrap(), 4);
    assert!(experts_per_rank(0, 32).is_err());
    assert!(experts_per_rank(6, 32).is_err());
    assert_eq!(expert_owner(0, 8, 32).unwrap(), 0);
    assert_eq!(expert_owner(31, 8, 32).unwrap(), 7);
    assert_eq!(local_expert_id(9, 8, 32).unwrap(), 1);
    assert!(expert_owner(32, 8, 32).is_err());
}

#[test]
fn dispatch_plan_groups_by_rank_and_expert() {
    // 3 tokens, 2 experts per token, world=2, 4 experts (2 per rank).
    let selected = vec![
        vec![(3, 0.6), (0, 0.4)],
        vec![(1, 0.7), (2, 0.3)],
        vec![(3, 0.5), (1, 0.5)],
    ];
    let plan = plan_dispatch(&selected, 2, 4).unwrap();
    assert_eq!(plan.experts_per_rank, 2);
    assert_eq!(plan.total_assignments(), 6);
    assert_eq!(plan.expert_counts, vec![1, 2, 1, 2]);

    // Rank 1 owns experts 2 and 3.
    assert_eq!(plan.per_rank[1].local_experts, vec![2, 3]);
    assert_eq!(plan.per_rank[1].counts, vec![1, 2]);
    let r1: Vec<(usize, usize)> = plan.per_rank[1]
        .routes
        .iter()
        .map(|r| (r.expert, r.token))
        .collect();
    assert_eq!(r1, vec![(2, 1), (3, 0), (3, 2)]);

    // Rank 0 owns experts 0 and 1.
    assert_eq!(plan.per_rank[0].local_experts, vec![0, 1]);
    assert_eq!(plan.per_rank[0].counts, vec![1, 2]);
    let r0: Vec<(usize, usize)> = plan.per_rank[0]
        .routes
        .iter()
        .map(|r| (r.expert, r.token))
        .collect();
    assert_eq!(r0, vec![(0, 0), (1, 1), (1, 2)]);
}

#[test]
fn dispatch_rejects_bad_expert_id() {
    let selected = vec![vec![(4, 1.0)]];
    assert!(plan_dispatch(&selected, 2, 4).is_err());
}
