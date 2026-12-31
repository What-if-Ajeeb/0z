use super::*;

#[test]
fn parse_model_args_accepts_thinking_flag() {
    let args: Vec<String> = ["--thinking", "--seed", "7", "pos"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let (a, pos) = parse_model_args(&args).unwrap();
    assert!(a.thinking);
    assert_eq!(a.seed, 7);
    assert_eq!(pos, vec!["pos"]);
    assert!(!parse_model_args(&[]).unwrap().0.thinking);
}
