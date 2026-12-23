//! The quiet-prefix cache: the stimulus-free solution on [0, b],
//! shared by every run with the same key (in a threshold sweep, every run).
//!
//! The key is opaque bytes: the binding encodes the model settings, y0, b
//! and the tolerances in it. The cache drops its oldest entry first once
//! it holds `QUIET_CACHE_SIZE` prefixes, or once another would take it past
//! `QUIET_CACHE_BYTES` (#432): a prefix with a late input and a small
//! max_step is many megabytes. One that is larger than that by itself is
//! not kept at all. The cache only saves time: a run is the same from it,
//! solved again, or left out of it.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::consts::{QUIET_CACHE_BYTES, QUIET_CACHE_SIZE};
use crate::integrate::Run;

/// Up to `count` prefixes of `bytes` in all by key, oldest first out.
#[derive(Debug)]
pub struct QuietCache {
    runs: HashMap<Vec<u8>, Arc<Run>>,
    order: VecDeque<Vec<u8>>,
    /// What the entries held take: see [`size`].
    bytes: usize,
    /// The most entries held.
    max_count: usize,
    /// The most that `bytes` may be.
    max_bytes: usize,
}

impl Default for QuietCache {
    /// The process's cache: `QUIET_CACHE_SIZE` and `QUIET_CACHE_BYTES`.
    fn default() -> Self {
        Self::with_limits(QUIET_CACHE_SIZE, QUIET_CACHE_BYTES)
    }
}

/// The bytes an entry is counted as: its times, its states and its key
/// twice (the map's and the queue's). Their lengths, as the binding keeps a
/// run without spare room; the few fixed bytes of each entry are left out.
fn size(key: &[u8], run: &Run) -> usize {
    (run.t.len() + run.y.len())
        .saturating_mul(size_of::<f64>())
        .saturating_add(2 * key.len())
}

impl QuietCache {
    /// An empty cache of at most `count` prefixes and `bytes` in all.
    pub fn with_limits(count: usize, bytes: usize) -> Self {
        Self {
            runs: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_count: count,
            max_bytes: bytes,
        }
    }

    /// The run cached under `key`, if any.
    pub fn get(&self, key: &[u8]) -> Option<Arc<Run>> {
        self.runs.get(key).cloned()
    }

    /// Caches `run` under `key`, dropping the oldest entries until it fits
    /// both limits; a key already held keeps its run and its place (the
    /// first solve wins, as when two threads miss together). A run larger
    /// than the limit by itself is handed back and not kept, and drops
    /// nothing.
    pub fn insert(&mut self, key: Vec<u8>, run: Run) -> Arc<Run> {
        if let Some(held) = self.runs.get(&key) {
            return held.clone();
        }
        let new = size(&key, &run);
        let run = Arc::new(run);
        if new > self.max_bytes || self.max_count == 0 {
            return run;
        }
        while self.order.len() >= self.max_count || self.bytes > self.max_bytes - new {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.runs.remove(&oldest) {
                self.bytes -= size(&oldest, &old);
            }
        }
        self.bytes += new;
        self.order.push_back(key.clone());
        self.runs.insert(key, run.clone());
        run
    }

    /// The number of prefixes held.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether no prefix is held.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// The bytes the prefixes held take, as the limit counts them.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Drops every prefix.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.order.clear();
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(t: f64) -> Run {
        Run {
            t: vec![0.0, t],
            y: vec![1.0, 2.0],
            stopped: false,
        }
    }

    /// A run of `rows` rows of 3 states: 32 bytes a row.
    fn rows(rows: usize) -> Run {
        Run {
            t: vec![0.5; rows],
            y: vec![1.5; 3 * rows],
            stopped: false,
        }
    }

    #[test]
    fn the_oldest_goes_first_once_full() {
        let mut cache = QuietCache::default();
        for i in 0..QUIET_CACHE_SIZE + 5 {
            cache.insert(vec![i as u8], run(i as f64));
        }
        assert_eq!(cache.len(), QUIET_CACHE_SIZE);
        assert!(cache.get(&[0]).is_none() && cache.get(&[4]).is_none());
        assert_eq!(cache.get(&[5]).unwrap().t[1], 5.0);
        assert_eq!(cache.get(&[QUIET_CACHE_SIZE as u8 + 4]).unwrap().t[1], 68.0);
        cache.clear();
        assert!(cache.is_empty() && cache.get(&[5]).is_none());
    }

    #[test]
    fn a_held_key_keeps_its_first_run() {
        let mut cache = QuietCache::default();
        cache.insert(vec![1], run(1.0));
        assert_eq!(cache.insert(vec![1], run(2.0)).t[1], 1.0);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn the_bytes_held_are_those_of_the_entries() {
        let mut cache = QuietCache::default();
        assert_eq!(cache.bytes(), 0);
        cache.insert(vec![1, 2, 3], rows(10));
        assert_eq!(cache.bytes(), 10 * 32 + 2 * 3);
        cache.insert(vec![1, 2, 3], rows(99)); // held already: not counted
        cache.insert(vec![4], run(1.0));
        assert_eq!(cache.bytes(), 10 * 32 + 6 + 4 * 8 + 2);
        cache.clear();
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn the_oldest_go_until_the_bytes_fit() {
        // 10 rows and a key of one byte: 322 bytes an entry, so 3 fit in 1000
        let mut cache = QuietCache::with_limits(64, 1000);
        for i in 0..3 {
            cache.insert(vec![i], rows(10));
        }
        assert_eq!((cache.len(), cache.bytes()), (3, 966));
        cache.insert(vec![3], rows(10));
        assert_eq!((cache.len(), cache.bytes()), (3, 966));
        assert!(cache.get(&[0]).is_none() && cache.get(&[1]).is_some());
        // one of 20 rows (642 bytes) takes the place of two
        cache.insert(vec![4], rows(20));
        assert_eq!((cache.len(), cache.bytes()), (2, 322 + 642));
        assert!(cache.get(&[2]).is_none() && cache.get(&[3]).is_some());
        // exactly the limit fits: 31 rows are 992 bytes, and 8 of key
        cache.insert(vec![5; 4], rows(31));
        assert_eq!((cache.len(), cache.bytes()), (1, 1000));
        assert!(cache.get(&[5; 4]).is_some());
    }

    #[test]
    fn a_run_over_the_limit_is_handed_back_and_not_kept() {
        let mut cache = QuietCache::with_limits(64, 1000);
        cache.insert(vec![0], rows(10));
        let big = cache.insert(vec![1], rows(32)); // 1026 bytes
        assert_eq!(*big, rows(32));
        assert!(cache.get(&[1]).is_none());
        // and what was held stays
        assert_eq!((cache.len(), cache.bytes()), (1, 322));
        assert!(cache.get(&[0]).is_some());
    }

    #[test]
    fn the_count_still_limits_small_runs() {
        let mut cache = QuietCache::with_limits(2, 1000);
        for i in 0..5 {
            cache.insert(vec![i], run(f64::from(i)));
        }
        assert_eq!((cache.len(), cache.bytes()), (2, 2 * 34));
        assert!(cache.get(&[2]).is_none() && cache.get(&[3]).is_some());
        let mut none = QuietCache::with_limits(0, 1000);
        assert_eq!(none.insert(vec![0], run(1.0)).t[1], 1.0);
        assert!(none.is_empty());
    }
}
