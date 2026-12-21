//! `_solve._quiet_prefix`'s cache: the stimulus-free solution on [0, b],
//! shared by every run with the same key (in a threshold sweep, every run).
//!
//! The key is opaque bytes: the binding encodes the model settings, y0, b
//! and the tolerances in it, as `_solve._quiet_prefix` keys its dict. Like
//! that dict (insertion order), the cache drops its oldest entry first once
//! it holds `QUIET_CACHE_SIZE`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::consts::QUIET_CACHE_SIZE;
use crate::integrate::Run;

/// Up to `QUIET_CACHE_SIZE` prefixes by key, oldest first out.
#[derive(Debug, Default)]
pub struct QuietCache {
    runs: HashMap<Vec<u8>, Arc<Run>>,
    order: VecDeque<Vec<u8>>,
}

impl QuietCache {
    /// The run cached under `key`, if any.
    pub fn get(&self, key: &[u8]) -> Option<Arc<Run>> {
        self.runs.get(key).cloned()
    }

    /// Caches `run` under `key`, dropping the oldest entry when full; a key
    /// already held keeps its run and its place (the first solve wins, as
    /// when two threads miss together).
    pub fn insert(&mut self, key: Vec<u8>, run: Run) -> Arc<Run> {
        if let Some(held) = self.runs.get(&key) {
            return held.clone();
        }
        if self.order.len() >= QUIET_CACHE_SIZE {
            if let Some(oldest) = self.order.pop_front() {
                self.runs.remove(&oldest);
            }
        }
        let run = Arc::new(run);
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

    /// Drops every prefix.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.order.clear();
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
}
