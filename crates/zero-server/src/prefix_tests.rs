use super::*;
use zero_model::KvBlock;

fn block(fill: f32) -> Vec<KvBlock> {
    let mut b = KvBlock::new(1, 1, 1, 4);
    b.filled = 4;
    b.keys[0] = fill;
    b.values[0] = fill;
    vec![b]
}

#[test]
fn longest_prefix_lookup() {
    let mut c = PrefixCache::new(8, 100);
    assert!(c.insert(&[1, 2, 3, 4], block(1.0)));
    assert!(c.insert(&[1, 2, 3, 4, 5, 6, 7, 8], block(2.0)));
    let (len, blocks) = c.lookup(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4).unwrap();
    assert_eq!(len, 8);
    assert_eq!(blocks[0].keys[0], 2.0);
    let (len, blocks) = c.lookup(&[1, 2, 3, 4, 9, 9, 9, 9], 4).unwrap();
    assert_eq!(len, 4);
    assert_eq!(blocks[0].keys[0], 1.0);
    assert!(c.lookup(&[9, 9, 9, 9], 4).is_none());
    assert!(c.lookup(&[1, 2, 3], 4).is_none());
    assert!(!c.insert(&[1, 2, 3, 4], block(9.0)));
    assert_eq!(c.len(), 2);
}

#[test]
fn eviction_by_entries_and_tokens() {
    let mut c = PrefixCache::new(2, 10);
    assert!(c.insert(&[1, 2, 3, 4], block(1.0)));
    assert!(c.insert(&[5, 6, 7, 8], block(2.0)));
    assert_eq!(c.len(), 2);
    assert!(c.insert(&[9, 10, 11, 12], block(3.0)));
    assert_eq!(c.len(), 2);
    assert!(c.lookup(&[1, 2, 3, 4], 4).is_none()); // oldest evicted
    assert!(c.lookup(&[9, 10, 11, 12], 4).is_some());

    let mut c = PrefixCache::new(10, 8);
    assert!(c.insert(&[1, 2, 3, 4], block(1.0)));
    assert!(c.insert(&[5, 6, 7, 8], block(2.0)));
    assert_eq!(c.total_tokens(), 8);
    assert!(c.insert(&[9, 10, 11, 12], block(3.0)));
    assert!(c.lookup(&[1, 2, 3, 4], 4).is_none());
    assert_eq!(c.total_tokens(), 8);
    assert!(!c.insert(&[1, 2, 3, 4, 5, 6, 7, 8, 9], block(4.0))); // > max_tokens
}

#[test]
fn lookup_refreshes_lru_recency() {
    let mut c = PrefixCache::new(2, 100);
    assert!(c.insert(&[1, 2, 3, 4], block(1.0)));
    assert!(c.insert(&[5, 6, 7, 8], block(2.0)));
    // Touch the first entry; inserting a third must evict the second.
    assert!(c.lookup(&[1, 2, 3, 4, 9], 4).is_some());
    assert!(c.insert(&[9, 10, 11, 12], block(3.0)));
    assert!(c.lookup(&[1, 2, 3, 4], 4).is_some());
    assert!(c.lookup(&[5, 6, 7, 8], 4).is_none());
}
