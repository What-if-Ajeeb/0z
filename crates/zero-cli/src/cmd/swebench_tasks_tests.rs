use super::*;

#[test]
fn task_ids_are_unique() {
    let mut ids: Vec<&str> = TASKS.iter().map(|t| t.id).collect();
    let n = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), n);
    assert_eq!(n, 56);
}
