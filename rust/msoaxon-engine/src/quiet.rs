//! The quiet-prefix cache: the stimulus-free solution on [0, b],
//! shared by every run with the same key (in a threshold sweep, every run).
//!
//! The key is opaque bytes: the binding encodes the model settings, y0, b
//! and the tolerances in it. Once the cache holds `QUIET_CACHE_SIZE`
//! prefixes, or once another would take it past `QUIET_CACHE_BYTES` (#432),
//! it drops the entry that was used longest ago, and then the next: a prefix
//! with a late input and a small max_step is many megabytes. A hit is a use,
//! so the prefix of the cell at work stays. One that is larger than the
//! limit by itself is not kept at all. The limit is on the buffers held: the
//! room of each run's times and states and of its key, spare room too; the
//! few fixed bytes of an entry are not counted. The cache only saves time: a
//! run is the same from it, solved again, or left out of it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::consts::{QUIET_CACHE_BYTES, QUIET_CACHE_SIZE};
use crate::integrate::Run;

/// Up to `count` prefixes of `bytes` in all by key, the one used longest
/// ago first out.
#[derive(Debug)]
pub struct QuietCache {
    runs: HashMap<Vec<u8>, Held>,
    /// What the entries held take: the sum of their charges.
    bytes: usize,
    /// The uses so far: the next entry used gets this number.
    uses: u64,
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

/// A run held, the bytes it was counted as when it went in (what leaves the
/// count again when it goes), and the number of its last use.
#[derive(Debug)]
struct Held {
    run: Arc<Run>,
    charge: usize,
    used: u64,
}

/// The bytes an entry's buffers take: the room of its times and of its
/// states, and `key`, the room of its key. Room, not length: a vector that
/// grew holds more than it uses, and the binding keeps one as it is when a
/// copy without spare room does not fit (#432). The few fixed bytes of each
/// entry are left out.
fn charge(run: &Run, key: usize) -> usize {
    run.t
        .capacity()
        .saturating_add(run.y.capacity())
        .saturating_mul(size_of::<f64>())
        .saturating_add(key)
}

impl QuietCache {
    /// An empty cache of at most `count` prefixes and `bytes` in all.
    pub fn with_limits(count: usize, bytes: usize) -> Self {
        Self {
            runs: HashMap::new(),
            bytes: 0,
            uses: 0,
            max_count: count,
            max_bytes: bytes,
        }
    }

    /// The run cached under `key`, if any. This is a use of it: it is now
    /// the last entry to go.
    pub fn get(&mut self, key: &[u8]) -> Option<Arc<Run>> {
        let held = self.runs.get_mut(key)?;
        held.used = self.uses;
        self.uses += 1;
        Some(held.run.clone())
    }

    /// Caches `run` under `key`, dropping the entries used longest ago
    /// until it fits both limits; a key already held keeps its run (the
    /// first solve wins, as when two threads miss together), and that is a
    /// use of it. A run larger than the limit by itself is handed back and
    /// not kept, and drops nothing. The key's spare room is given up first, if
    /// the copy without it fits.
    pub fn insert(&mut self, mut key: Vec<u8>, run: Run) -> Arc<Run> {
        if let Some(held) = self.get(&key) {
            return held;
        }
        if key.capacity() > key.len() {
            // a copy without the spare room, if it fits (`shrink_to_fit`
            // ends the process when it does not, #435); else the key as it is
            let mut exact = Vec::new();
            if exact.try_reserve_exact(key.len()).is_ok() {
                exact.extend_from_slice(&key);
                key = exact;
            }
        }
        let new = charge(&run, key.capacity());
        let run = Arc::new(run);
        // no room for one more entry in the map: not kept either
        let full = self.runs.try_reserve(1).is_err();
        if new > self.max_bytes || self.max_count == 0 || full {
            return run;
        }
        while self.runs.len() >= self.max_count || self.bytes > self.max_bytes - new {
            // at most `max_count` numbers to look through, and only here
            let Some(oldest) = self.runs.values().map(|held| held.used).min() else {
                break;
            };
            let bytes = &mut self.bytes;
            self.runs.retain(|_, held| {
                let keep = held.used != oldest;
                if !keep {
                    *bytes -= held.charge;
                }
                keep
            });
        }
        self.bytes += new;
        let held = Held {
            run: run.clone(),
            charge: new,
            used: self.uses,
        };
        self.uses += 1;
        self.runs.insert(key, held);
        run
    }

    /// The number of prefixes held.
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// Whether no prefix is held.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// The bytes the buffers of the prefixes held take, spare room too, as
    /// the limit counts them.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Drops every prefix.
    pub fn clear(&mut self) {
        self.runs.clear();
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

    /// `rows` rows of 3 states in vectors with room for `room` rows.
    fn roomy(rows: usize, room: usize) -> Run {
        let (mut t, mut y) = (Vec::with_capacity(room), Vec::with_capacity(3 * room));
        t.resize(rows, 0.5);
        y.resize(3 * rows, 1.5);
        Run {
            t,
            y,
            stopped: false,
        }
    }

    /// A key of the one byte `k` in a vector with room for 500.
    fn roomy_key(k: u8) -> Vec<u8> {
        let mut key = Vec::with_capacity(500);
        key.push(k);
        key
    }

    /// The bytes that the buffers of the entry under `key` take, read from
    /// the vectors that the cache holds: both of the run, and the key.
    fn room(cache: &QuietCache, key: &[u8]) -> usize {
        let (kept, held) = cache.runs.get_key_value(key).unwrap();
        (held.run.t.capacity() + held.run.y.capacity()) * size_of::<f64>() + kept.capacity()
    }

    #[test]
    fn spare_room_counts_as_held() {
        // 10 rows are 320 bytes by their length, but these hold 30 rows' room
        let mut probe = QuietCache::with_limits(64, usize::MAX);
        probe.insert(roomy_key(0), roomy(10, 30));
        let one = room(&probe, &[0]);
        assert!(one >= 960, "{one}");
        assert_eq!(probe.bytes(), one);
        // the limit from what one such entry takes, whatever room its key
        // kept: one fits, two do not, as two of 321 bytes would
        let limit = one + one / 2;
        assert!(2 * (320 + 1) < limit);
        let mut cache = QuietCache::with_limits(64, limit);
        cache.insert(roomy_key(0), roomy(10, 30));
        assert_eq!(cache.bytes(), room(&cache, &[0]));
        cache.insert(roomy_key(1), roomy(10, 30));
        assert_eq!(cache.len(), 1);
        assert!(cache.get(&[0]).is_none());
        assert_eq!(cache.bytes(), room(&cache, &[1]));
        assert!(cache.bytes() <= limit);
        // and one whose room alone is over the limit is not kept: 32 bytes
        // a row of room, so one row more than the limit holds
        let big = cache.insert(vec![2], roomy(10, limit / 32 + 1));
        assert_eq!(*big, rows(10));
        assert!(cache.get(&[2]).is_none() && cache.get(&[1]).is_some());
        // what goes takes exactly what it brought: nothing is left over
        cache.insert(vec![3], roomy(1, 31));
        assert_eq!((cache.len(), cache.bytes()), (1, room(&cache, &[3])));
        cache.clear();
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn the_one_used_longest_ago_goes_first() {
        // room for two
        let mut cache = QuietCache::with_limits(2, 1000);
        cache.insert(vec![b'a'], run(1.0));
        cache.insert(vec![b'b'], run(2.0));
        assert_eq!(cache.get(b"a").unwrap().t[1], 1.0); // a hit: a use
        cache.insert(vec![b'c'], run(3.0));
        assert!(cache.get(b"b").is_none(), "b was used longest ago");
        assert!(cache.get(b"a").is_some() && cache.get(b"c").is_some());
        // an insert of a key that is held is a use too: now c is the oldest
        assert_eq!(cache.insert(vec![b'a'], run(9.0)).t[1], 1.0);
        cache.insert(vec![b'd'], run(4.0));
        assert!(cache.get(b"c").is_none());
        assert!(cache.get(b"a").is_some() && cache.get(b"d").is_some());
        // and by bytes as by count: 10 rows and a key are 321, so 3 fit
        let mut cache = QuietCache::with_limits(64, 1000);
        for i in 0..3 {
            cache.insert(vec![i], rows(10));
        }
        cache.get(&[0]);
        cache.insert(vec![3], rows(20)); // 641 bytes: two must go
        assert!(cache.get(&[1]).is_none() && cache.get(&[2]).is_none());
        assert!(cache.get(&[0]).is_some() && cache.get(&[3]).is_some());
        assert_eq!(cache.bytes(), 321 + 641);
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
        // the oldest was just used: with the cache full, the next oldest goes
        cache.insert(vec![200], run(200.0));
        assert!(cache.get(&[5]).is_some() && cache.get(&[6]).is_none());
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
        assert_eq!(cache.bytes(), room(&cache, &[1, 2, 3]));
        assert!(cache.bytes() >= 10 * 32 + 3);
        cache.insert(vec![1, 2, 3], rows(99)); // held already: not counted
        cache.insert(vec![4], run(1.0));
        assert_eq!(cache.bytes(), room(&cache, &[1, 2, 3]) + room(&cache, &[4]));
        cache.clear();
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn the_oldest_go_until_the_bytes_fit() {
        // 10 rows and a key of one byte: 321 bytes an entry, so 3 fit in 1000
        let mut cache = QuietCache::with_limits(64, 1000);
        for i in 0..3 {
            cache.insert(vec![i], rows(10));
        }
        assert_eq!((cache.len(), cache.bytes()), (3, 963));
        cache.insert(vec![3], rows(10));
        assert_eq!((cache.len(), cache.bytes()), (3, 963));
        assert!(cache.get(&[0]).is_none());
        // one of 20 rows (641 bytes) takes the place of two: 1 and 2, the
        // two used longest ago
        cache.insert(vec![4], rows(20));
        assert_eq!((cache.len(), cache.bytes()), (2, 321 + 641));
        assert!(cache.get(&[1]).is_none() && cache.get(&[2]).is_none());
        assert!(cache.get(&[3]).is_some());
        // exactly the limit fits: 31 rows are 992 bytes, and 8 of key
        cache.insert(vec![5; 8], rows(31));
        assert_eq!((cache.len(), cache.bytes()), (1, 1000));
        assert!(cache.get(&[5; 8]).is_some());
    }

    #[test]
    fn a_run_over_the_limit_is_handed_back_and_not_kept() {
        let mut cache = QuietCache::with_limits(64, 1000);
        cache.insert(vec![0], rows(10));
        let big = cache.insert(vec![1], rows(32)); // 1025 bytes
        assert_eq!(*big, rows(32));
        assert!(cache.get(&[1]).is_none());
        // and what was held stays
        assert_eq!((cache.len(), cache.bytes()), (1, 321));
        assert!(cache.get(&[0]).is_some());
    }

    #[test]
    fn the_count_still_limits_small_runs() {
        let mut cache = QuietCache::with_limits(2, 1000);
        for i in 0..5 {
            cache.insert(vec![i], run(f64::from(i)));
        }
        assert_eq!((cache.len(), cache.bytes()), (2, 2 * 33));
        assert!(cache.get(&[2]).is_none() && cache.get(&[3]).is_some());
        let mut none = QuietCache::with_limits(0, 1000);
        assert_eq!(none.insert(vec![0], run(1.0)).t[1], 1.0);
        assert!(none.is_empty());
    }
}
