use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const BUCKET_RELEASE_CAPACITY: usize = 65_536;
pub const MAX_BUCKET_RADIX: usize = 1 << 20;

#[inline]
pub fn normalize_radix(requested_radix: usize) -> usize {
    requested_radix.clamp(4, MAX_BUCKET_RADIX).next_power_of_two()
}

#[derive(Clone, Debug)]
struct OverflowEntry<T>(i32, T);

impl<T> PartialEq for OverflowEntry<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T> Eq for OverflowEntry<T> {}

impl<T> PartialOrd for OverflowEntry<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for OverflowEntry<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}

#[derive(Clone, Debug)]
pub struct CircularBucketQueue<T> {
    ring: Vec<Vec<T>>,
    mask: usize,
    radix: i32,
    overflow: BinaryHeap<OverflowEntry<T>>,
    count: usize,
    ring_count: usize,
    current_time: i32,
}

impl<T> CircularBucketQueue<T> {
    pub fn new(requested_radix: usize) -> Self {
        let radix_usize = normalize_radix(requested_radix);
        let mut ring = Vec::with_capacity(radix_usize);
        for _ in 0..radix_usize {
            ring.push(Vec::new());
        }
        Self {
            ring,
            mask: radix_usize - 1,
            radix: radix_usize as i32,
            overflow: BinaryHeap::new(),
            count: 0,
            ring_count: 0,
            current_time: 0,
        }
    }

    pub fn clear(&mut self) {
        for bucket in &mut self.ring {
            if bucket.capacity() > BUCKET_RELEASE_CAPACITY {
                *bucket = Vec::new();
            } else {
                bucket.clear();
            }
        }
        if self.overflow.capacity() > BUCKET_RELEASE_CAPACITY {
            self.overflow = BinaryHeap::new();
        } else {
            self.overflow.clear();
        }
        self.count = 0;
        self.ring_count = 0;
        self.current_time = 0;
    }

    pub fn clear_and_release(&mut self) {
        for bucket in &mut self.ring {
            *bucket = Vec::new();
        }
        self.overflow = BinaryHeap::new();
        self.count = 0;
        self.ring_count = 0;
        self.current_time = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn radix(&self) -> usize {
        self.ring.len()
    }

    #[inline]
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    #[inline]
    pub fn overflow_capacity(&self) -> usize {
        self.overflow.capacity()
    }

    #[inline]
    pub fn max_bucket_capacity(&self) -> usize {
        self.ring.iter().map(Vec::capacity).max().unwrap_or(0)
    }

    #[inline]
    pub fn push(&mut self, time: i32, item: T) {
        assert!(time >= self.current_time, "bucket queue time moved backward");
        let dt = i64::from(time) - i64::from(self.current_time);
        if dt < i64::from(self.radix) {
            let slot = (time as usize) & self.mask;
            self.ring[slot].push(item);
            self.ring_count += 1;
        } else {
            self.overflow.push(OverflowEntry(time, item));
        }
        self.count += 1;
    }

    #[inline]
    pub fn has_at(&self, time: i32) -> bool {
        let dt = i64::from(time) - i64::from(self.current_time);
        if dt < 0 || dt >= i64::from(self.radix) {
            return false;
        }
        !self.ring[(time as usize) & self.mask].is_empty()
    }

    #[inline]
    pub fn pop_at(&mut self, time: i32) -> Option<T> {
        let dt = i64::from(time) - i64::from(self.current_time);
        if dt < 0 || dt >= i64::from(self.radix) {
            return None;
        }
        let slot = (time as usize) & self.mask;
        let bucket = &mut self.ring[slot];
        let item = bucket.pop()?;
        if bucket.is_empty() && bucket.capacity() > BUCKET_RELEASE_CAPACITY {
            *bucket = Vec::new();
        }
        self.count -= 1;
        self.ring_count -= 1;
        Some(item)
    }

    pub fn advance_to(&mut self, new_time: i32) {
        assert!(
            new_time >= self.current_time,
            "bucket queue time moved backward"
        );
        if new_time == self.current_time {
            return;
        }
        if self.ring_count > 0 {
            let delta = i64::from(new_time) - i64::from(self.current_time);
            let radix = i64::from(self.radix);
            if delta >= radix {
                panic!("bucket queue advanced past undrained entry");
            }
            let steps = delta as usize;
            let base = self.current_time as usize;
            for dt in 0..steps {
                let slot = base.wrapping_add(dt) & self.mask;
                assert!(
                    self.ring[slot].is_empty(),
                    "bucket queue advanced past undrained entry"
                );
            }
        }
        if let Some(entry) = self.overflow.peek() {
            assert!(
                entry.0 >= new_time,
                "bucket queue advanced past undrained overflow entry"
            );
        }
        self.current_time = new_time;
        if !self.overflow.is_empty() {
            let limit = i64::from(new_time) + i64::from(self.radix);
            while let Some(entry) = self.overflow.peek() {
                if i64::from(entry.0) < limit {
                    if let Some(OverflowEntry(t, item)) = self.overflow.pop() {
                        debug_assert!(t >= new_time);
                        let slot = (t as usize) & self.mask;
                        self.ring[slot].push(item);
                        self.ring_count += 1;
                    }
                } else {
                    break;
                }
            }
            if self.overflow.is_empty() && self.overflow.capacity() > BUCKET_RELEASE_CAPACITY {
                self.overflow = BinaryHeap::new();
            }
        }
    }

    pub fn peek_next_time(&self, from_time: i32) -> Option<i32> {
        if self.count == 0 {
            return None;
        }
        let start = from_time.max(self.current_time);
        let window_end = i64::from(self.current_time) + i64::from(self.radix);
        if self.ring_count > 0 && i64::from(start) < window_end {
            let max_scan = (window_end - i64::from(start)) as i32;
            for dt in 0..max_scan {
                if let Some(t) = start.checked_add(dt) {
                    if !self.ring[(t as usize) & self.mask].is_empty() {
                        return Some(t);
                    }
                } else {
                    break;
                }
            }
        }
        if let Some(entry) = self.overflow.peek() {
            if entry.0 >= start {
                return Some(entry.0);
            }
            return self
                .overflow
                .iter()
                .map(|e| e.0)
                .filter(|&t| t >= start)
                .min();
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_queue_rejects_out_of_window_aliasing_and_overflow_queries() {
        let mut q = CircularBucketQueue::new(4);
        assert_eq!(q.radix(), 4);
        q.push(1, 11u32);
        q.push(5, 55u32);
        assert!(!q.has_at(-1));
        assert_eq!(q.pop_at(-1), None);
        assert!(!q.has_at(5));
        assert_eq!(q.pop_at(5), None);
        assert!(!q.has_at(4));
        assert_eq!(q.pop_at(4), None);
        assert!(q.has_at(1));
        assert_eq!(q.pop_at(1), Some(11));
        assert!(!q.has_at(5));
        assert_eq!(q.pop_at(5), None);
        assert_eq!(q.overflow_len(), 1);
        q.advance_to(2);
        assert_eq!(q.overflow_len(), 0);
        assert!(q.has_at(5));
        assert_eq!(q.pop_at(5), Some(55));
        assert!(q.is_empty());
    }

    #[test]
    #[should_panic(expected = "bucket queue time moved backward")]
    fn bucket_queue_rejects_push_before_current_time() {
        let mut q = CircularBucketQueue::new(4);
        q.advance_to(3);
        q.push(2, 7u32);
    }

    #[test]
    #[should_panic(expected = "bucket queue time moved backward")]
    fn bucket_queue_rejects_advance_backward() {
        let mut q = CircularBucketQueue::<u32>::new(4);
        q.advance_to(3);
        q.advance_to(2);
    }

    #[test]
    #[should_panic(expected = "bucket queue advanced past undrained entry")]
    fn bucket_queue_rejects_advance_past_undrained_ring_entry() {
        let mut q = CircularBucketQueue::new(4);
        q.push(1, 42u32);
        q.advance_to(2);
    }

    #[test]
    #[should_panic(expected = "bucket queue advanced past undrained entry")]
    fn bucket_queue_rejects_advance_by_full_radix_with_ring_entry() {
        let mut q = CircularBucketQueue::new(4);
        q.push(1, 42u32);
        q.advance_to(5);
    }

    #[test]
    #[should_panic(expected = "bucket queue advanced past undrained overflow entry")]
    fn bucket_queue_rejects_advance_past_undrained_overflow_entry() {
        let mut q = CircularBucketQueue::new(4);
        q.push(5, 55u32);
        q.advance_to(6);
    }

    #[test]
    fn bucket_queue_advance_panic_leaves_state_unchanged() {
        let mut q = CircularBucketQueue::new(4);
        q.push(1, 42u32);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            q.advance_to(2);
        }));
        assert!(res.is_err());
        assert!(q.has_at(1));
        assert!(!q.has_at(5));
        assert_eq!(q.pop_at(1), Some(42));
        assert!(q.is_empty());
        q.advance_to(2);
    }

    #[test]
    fn bucket_queue_peek_next_time_prevents_aliasing() {
        let mut q = CircularBucketQueue::new(4);
        q.push(1, 42u32);
        assert_eq!(q.peek_next_time(i32::MIN), Some(1));
        assert_eq!(q.peek_next_time(0), Some(1));
        assert_eq!(q.peek_next_time(1), Some(1));
        assert_eq!(q.peek_next_time(2), None);
        assert_eq!(q.peek_next_time(4), None);
        assert_eq!(q.peek_next_time(6), None);
        assert_eq!(q.pop_at(1), Some(42));

        q.push(5, 55u32);
        q.advance_to(2);
        assert_eq!(q.peek_next_time(0), Some(5));
        assert_eq!(q.peek_next_time(1), Some(5));
        assert_eq!(q.peek_next_time(2), Some(5));
        assert_eq!(q.peek_next_time(5), Some(5));
        assert_eq!(q.peek_next_time(6), None);
        assert_eq!(q.pop_at(5), Some(55));
        assert!(q.is_empty());

        q.push(10, 99u32);
        assert_eq!(q.peek_next_time(0), Some(10));
        assert_eq!(q.peek_next_time(6), Some(10));
        assert_eq!(q.peek_next_time(10), Some(10));
        assert_eq!(q.peek_next_time(11), None);

        let mut q2 = CircularBucketQueue::new(4);
        q2.push(5, 50u32);
        q2.push(10, 100u32);
        assert_eq!(q2.peek_next_time(0), Some(5));
        assert_eq!(q2.peek_next_time(5), Some(5));
        assert_eq!(q2.peek_next_time(6), Some(10));
        assert_eq!(q2.peek_next_time(10), Some(10));
        assert_eq!(q2.peek_next_time(11), None);
        q2.push(7, 70u32);
        assert_eq!(q2.peek_next_time(6), Some(7));
    }
}
