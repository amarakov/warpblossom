const BUCKET_SHRINK_THRESHOLD: usize = 4096;
const BUCKET_SHRINK_TARGET: usize = 1024;

#[inline]
fn clear_and_trim<T>(v: &mut Vec<T>) {
    v.clear();
    if v.capacity() > BUCKET_SHRINK_THRESHOLD {
        v.shrink_to(BUCKET_SHRINK_TARGET);
    }
}

#[derive(Clone, Debug)]
pub struct RadixHeap<T> {
    buckets: [Vec<(u32, T)>; 33],
    bucket_min: [u32; 33],
    non_empty: u64,
    last_key: u32,
    len: usize,
    peak_len: usize,
}

impl<T> Default for RadixHeap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> RadixHeap<T> {
    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| Vec::new()),
            bucket_min: [u32::MAX; 33],
            non_empty: 0,
            last_key: 0,
            len: 0,
            peak_len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn last_key(&self) -> u32 {
        self.last_key
    }

    #[inline]
    fn bucket_index(diff: u32) -> usize {
        if diff == 0 {
            0
        } else {
            (32 - diff.leading_zeros()) as usize
        }
    }

    #[inline]
    pub fn push(&mut self, key: u32, val: T) {
        assert!(key >= self.last_key, "radix heap key moved backward");
        let b = Self::bucket_index(key ^ self.last_key);
        self.buckets[b].push((key, val));
        self.non_empty |= 1u64 << b;
        if key < self.bucket_min[b] {
            self.bucket_min[b] = key;
        }
        self.len += 1;
        self.peak_len = self.peak_len.max(self.len);
    }

    #[inline]
    pub fn pop_min(&mut self) -> Option<(u32, T)> {
        if self.len == 0 {
            return None;
        }
        if let Some(item) = self.buckets[0].pop() {
            self.len -= 1;
            if self.buckets[0].is_empty() {
                self.non_empty &= !1u64;
                self.bucket_min[0] = u32::MAX;
            }
            return Some(item);
        }
        self.pull_and_pop()
    }

    fn pull_and_pop(&mut self) -> Option<(u32, T)> {
        debug_assert!(self.non_empty != 0);
        let b = self.non_empty.trailing_zeros() as usize;
        debug_assert!(b > 0 && b < 33);
        self.non_empty &= !(1u64 << b);
        let min_key = self.bucket_min[b];
        self.bucket_min[b] = u32::MAX;
        if self.buckets[b].len() == 1 {
            let (k, v) = self.buckets[b].pop()?;
            debug_assert_eq!(k, min_key);
            self.last_key = k;
            self.len -= 1;
            return Some((k, v));
        }
        self.last_key = min_key;
        let mut src = std::mem::take(&mut self.buckets[b]);
        for (k, v) in src.drain(..) {
            let nb = Self::bucket_index(k ^ min_key);
            self.buckets[nb].push((k, v));
            self.non_empty |= 1u64 << nb;
            if k < self.bucket_min[nb] {
                self.bucket_min[nb] = k;
            }
        }
        self.buckets[b] = src;
        let item = self.buckets[0].pop()?;
        self.len -= 1;
        if self.buckets[0].is_empty() {
            self.non_empty &= !1u64;
            self.bucket_min[0] = u32::MAX;
        }
        Some(item)
    }

    pub fn clear(&mut self) {
        if self.peak_len > BUCKET_SHRINK_THRESHOLD / 2 {
            for (b, bucket) in self.buckets.iter_mut().enumerate() {
                clear_and_trim(bucket);
                self.bucket_min[b] = u32::MAX;
            }
        } else {
            let mut mask = self.non_empty;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                clear_and_trim(&mut self.buckets[b]);
                self.bucket_min[b] = u32::MAX;
                mask &= mask - 1;
            }
        }
        self.non_empty = 0;
        self.last_key = 0;
        self.len = 0;
        self.peak_len = 0;
    }
}

const SHRINK_TAG: u64 = 1u64 << 63;
const PAYLOAD_MASK: u64 = !SHRINK_TAG;
const WHEEL_BITS: u32 = 6;
const WHEEL_SIZE: usize = 1 << WHEEL_BITS;
const WHEEL_MASK_U64: u64 = (WHEEL_SIZE as u64) - 1;
const RADIX_BUCKETS: usize = (64 - WHEEL_BITS) as usize;
const RADIX_SHIFT_BASE: u32 = 63 - WHEEL_BITS;

#[derive(Clone, Debug)]
pub struct EventRadixHeap {
    shrink_now: Vec<u64>,
    edge_now: Vec<u64>,
    wheel: [Vec<u64>; WHEEL_SIZE],
    wheel_mask: u64,
    wheel_has_shrink: u64,
    buckets: [Vec<(u64, u64)>; RADIX_BUCKETS],
    bucket_min: [u64; RADIX_BUCKETS],
    non_empty: u64,
    last_key: u64,
    len: usize,
    peak_len: usize,
}

impl Default for EventRadixHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl EventRadixHeap {
    pub fn new() -> Self {
        Self {
            shrink_now: Vec::new(),
            edge_now: Vec::new(),
            wheel: std::array::from_fn(|_| Vec::new()),
            wheel_mask: 0,
            wheel_has_shrink: 0,
            buckets: std::array::from_fn(|_| Vec::new()),
            bucket_min: [u64::MAX; RADIX_BUCKETS],
            non_empty: 0,
            last_key: 0,
            len: 0,
            peak_len: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn push_edge(&mut self, key: u64, payload: u64) {
        assert!(key >= self.last_key, "radix heap key moved backward");
        assert!(
            (payload & SHRINK_TAG) == 0,
            "radix heap payload high bit is reserved"
        );
        let diff = key ^ self.last_key;
        if diff == 0 {
            self.edge_now.push(payload);
        } else if diff <= WHEEL_MASK_U64 {
            let slot = (key & WHEEL_MASK_U64) as usize;
            self.wheel[slot].push(payload);
            self.wheel_mask |= 1u64 << slot;
        } else {
            let b = (RADIX_SHIFT_BASE - diff.leading_zeros()) as usize;
            self.buckets[b].push((key, payload));
            self.non_empty |= 1u64 << b;
            if key < self.bucket_min[b] {
                self.bucket_min[b] = key;
            }
        }
        self.len += 1;
        self.peak_len = self.peak_len.max(self.len);
    }

    #[inline]
    pub fn push_shrink(&mut self, key: u64, payload: u64) {
        assert!(key >= self.last_key, "radix heap key moved backward");
        assert!(
            (payload & SHRINK_TAG) == 0,
            "radix heap payload high bit is reserved"
        );
        let diff = key ^ self.last_key;
        if diff == 0 {
            self.shrink_now.push(payload);
        } else if diff <= WHEEL_MASK_U64 {
            let slot = (key & WHEEL_MASK_U64) as usize;
            let bit = 1u64 << slot;
            self.wheel[slot].push(payload | SHRINK_TAG);
            self.wheel_mask |= bit;
            self.wheel_has_shrink |= bit;
        } else {
            let b = (RADIX_SHIFT_BASE - diff.leading_zeros()) as usize;
            self.buckets[b].push((key, payload | SHRINK_TAG));
            self.non_empty |= 1u64 << b;
            if key < self.bucket_min[b] {
                self.bucket_min[b] = key;
            }
        }
        self.len += 1;
        self.peak_len = self.peak_len.max(self.len);
    }

    #[inline]
    pub fn pop_min(&mut self) -> Option<(u64, bool, u64)> {
        if let Some(p) = self.shrink_now.pop() {
            self.len -= 1;
            return Some((self.last_key, true, p));
        }
        if let Some(p) = self.edge_now.pop() {
            self.len -= 1;
            return Some((self.last_key, false, p));
        }
        if self.wheel_mask != 0 {
            let slot = self.wheel_mask.trailing_zeros() as usize;
            let bit = 1u64 << slot;
            self.wheel_mask &= !bit;
            let has_shrink = (self.wheel_has_shrink & bit) != 0;
            self.wheel_has_shrink &= !bit;
            self.last_key = (self.last_key & !WHEEL_MASK_U64) | (slot as u64);
            if !has_shrink {
                debug_assert!(self.edge_now.is_empty());
                if self.wheel[slot].len() == 1 {
                    let p = self.wheel[slot].pop()?;
                    debug_assert_eq!(p & SHRINK_TAG, 0);
                    self.len -= 1;
                    return Some((self.last_key, false, p));
                }
                if self.wheel[slot].len() <= 8
                    && self.edge_now.capacity() > BUCKET_SHRINK_THRESHOLD
                {
                    self.edge_now.append(&mut self.wheel[slot]);
                } else {
                    std::mem::swap(&mut self.edge_now, &mut self.wheel[slot]);
                }
                let p = self.edge_now.pop()?;
                debug_assert_eq!(p & SHRINK_TAG, 0);
                self.len -= 1;
                return Some((self.last_key, false, p));
            }
            let bucket = &mut self.wheel[slot];
            if bucket.len() == 1 {
                let tagged = bucket.pop()?;
                self.len -= 1;
                return Some((
                    self.last_key,
                    (tagged & SHRINK_TAG) != 0,
                    tagged & PAYLOAD_MASK,
                ));
            }
            for tagged in bucket.drain(..) {
                if (tagged & SHRINK_TAG) != 0 {
                    self.shrink_now.push(tagged & PAYLOAD_MASK);
                } else {
                    self.edge_now.push(tagged);
                }
            }
            if let Some(p) = self.shrink_now.pop() {
                self.len -= 1;
                return Some((self.last_key, true, p));
            }
            let p = self.edge_now.pop()?;
            self.len -= 1;
            return Some((self.last_key, false, p));
        }
        if self.non_empty == 0 {
            return None;
        }
        self.pull_and_pop()
    }

    fn pull_and_pop(&mut self) -> Option<(u64, bool, u64)> {
        debug_assert_eq!(self.wheel_mask, 0);
        debug_assert_eq!(self.wheel_has_shrink, 0);
        let b = self.non_empty.trailing_zeros() as usize;
        self.non_empty &= !(1u64 << b);
        let min_key = self.bucket_min[b];
        self.bucket_min[b] = u64::MAX;
        if self.buckets[b].len() == 1 {
            let (k, tagged) = self.buckets[b].pop()?;
            self.last_key = k;
            self.len -= 1;
            return Some((k, (tagged & SHRINK_TAG) != 0, tagged & PAYLOAD_MASK));
        }
        self.last_key = min_key;
        let mut src = std::mem::take(&mut self.buckets[b]);
        for (k, tagged) in src.drain(..) {
            let diff = k ^ min_key;
            if diff == 0 {
                if (tagged & SHRINK_TAG) != 0 {
                    self.shrink_now.push(tagged & PAYLOAD_MASK);
                } else {
                    self.edge_now.push(tagged);
                }
            } else if diff <= WHEEL_MASK_U64 {
                let slot = (k & WHEEL_MASK_U64) as usize;
                self.wheel[slot].push(tagged);
                self.wheel_mask |= 1u64 << slot;
                self.wheel_has_shrink |= (tagged >> 63) << slot;
            } else {
                let nb = (RADIX_SHIFT_BASE - diff.leading_zeros()) as usize;
                self.buckets[nb].push((k, tagged));
                self.non_empty |= 1u64 << nb;
                if k < self.bucket_min[nb] {
                    self.bucket_min[nb] = k;
                }
            }
        }
        self.buckets[b] = src;
        if let Some(p) = self.shrink_now.pop() {
            self.len -= 1;
            return Some((self.last_key, true, p));
        }
        let p = self.edge_now.pop()?;
        self.len -= 1;
        Some((self.last_key, false, p))
    }

    pub fn clear(&mut self) {
        clear_and_trim(&mut self.shrink_now);
        clear_and_trim(&mut self.edge_now);
        if self.peak_len > BUCKET_SHRINK_THRESHOLD / 2 {
            for slot in &mut self.wheel {
                clear_and_trim(slot);
            }
            for (b, bucket) in self.buckets.iter_mut().enumerate() {
                clear_and_trim(bucket);
                self.bucket_min[b] = u64::MAX;
            }
        } else {
            let mut wmask = self.wheel_mask;
            while wmask != 0 {
                let s = wmask.trailing_zeros() as usize;
                clear_and_trim(&mut self.wheel[s]);
                wmask &= wmask - 1;
            }
            let mut mask = self.non_empty;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                clear_and_trim(&mut self.buckets[b]);
                self.bucket_min[b] = u64::MAX;
                mask &= mask - 1;
            }
        }
        self.wheel_mask = 0;
        self.wheel_has_shrink = 0;
        self.non_empty = 0;
        self.last_key = 0;
        self.len = 0;
        self.peak_len = 0;
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        let wheel_bytes: usize = self
            .wheel
            .iter()
            .map(|v| v.capacity() * size_of::<u64>())
            .sum();
        let bucket_bytes: usize = self
            .buckets
            .iter()
            .map(|v| v.capacity() * size_of::<(u64, u64)>())
            .sum();
        self.shrink_now.capacity() * size_of::<u64>()
            + self.edge_now.capacity() * size_of::<u64>()
            + wheel_bytes
            + bucket_bytes
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.shrink_now.clear();
        self.shrink_now.shrink_to_fit();
        self.edge_now.clear();
        self.edge_now.shrink_to_fit();
        for slot in &mut self.wheel {
            slot.clear();
            slot.shrink_to_fit();
        }
        for (b, bucket) in self.buckets.iter_mut().enumerate() {
            bucket.clear();
            bucket.shrink_to_fit();
            self.bucket_min[b] = u64::MAX;
        }
        self.wheel_mask = 0;
        self.wheel_has_shrink = 0;
        self.non_empty = 0;
        self.last_key = 0;
        self.len = 0;
        self.peak_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_radix_heap_pure_edge_wheel_slot_swaps_in_o1() {
        let mut heap = EventRadixHeap::new();
        for i in 0..32u64 {
            heap.push_edge(5, i + 100);
        }
        assert_eq!(heap.wheel_has_shrink, 0);
        let wheel_ptr = heap.wheel[5].as_ptr();
        let first = heap.pop_min().unwrap();
        assert_eq!(first, (5, false, 131));
        assert_eq!(heap.edge_now.as_ptr(), wheel_ptr);
        assert!(heap.wheel[5].is_empty());
        assert_eq!(heap.wheel_has_shrink, 0);

        for expected in (100..131u64).rev() {
            assert_eq!(heap.pop_min(), Some((5, false, expected)));
        }
        assert!(heap.is_empty());
    }

    #[test]
    fn event_radix_heap_mixed_wheel_slot_and_clear_shrink() {
        let mut heap = EventRadixHeap::new();
        heap.push_edge(7, 1);
        heap.push_shrink(7, 2);
        heap.push_edge(7, 3);
        assert_ne!(heap.wheel_has_shrink & (1u64 << 7), 0);
        assert_eq!(heap.pop_min(), Some((7, true, 2)));
        assert_eq!(heap.wheel_has_shrink, 0);
        assert_eq!(heap.pop_min(), Some((7, false, 3)));
        assert_eq!(heap.pop_min(), Some((7, false, 1)));
        assert!(heap.is_empty());

        for i in 0..10_000u64 {
            heap.push_edge(7, i);
            heap.push_edge(10, i);
            heap.push_edge(500, i);
        }
        for i in 0..64u64 {
            heap.push_edge(1_000_000, i);
        }
        let small_bucket_idx = heap.buckets.iter().position(|b| b.len() == 64).unwrap();
        let small_cap = heap.buckets[small_bucket_idx].capacity();
        assert!(small_cap <= BUCKET_SHRINK_THRESHOLD);
        assert!(heap.edge_now.capacity() > BUCKET_SHRINK_THRESHOLD);
        assert!(heap.wheel[10].capacity() > BUCKET_SHRINK_THRESHOLD);
        assert!(heap.buckets.iter().any(|b| b.capacity() > BUCKET_SHRINK_THRESHOLD));

        while heap.pop_min().is_some() {}
        assert!(heap.is_empty());

        heap.clear();
        assert!(heap.edge_now.capacity() <= BUCKET_SHRINK_THRESHOLD);
        assert!(heap.shrink_now.capacity() <= BUCKET_SHRINK_THRESHOLD);
        assert!(heap.wheel.iter().all(|w| w.capacity() <= BUCKET_SHRINK_THRESHOLD));
        assert!(heap.buckets.iter().all(|b| b.capacity() <= BUCKET_SHRINK_THRESHOLD));
        assert_eq!(heap.buckets[small_bucket_idx].capacity(), small_cap);
        assert_eq!(heap.wheel_has_shrink, 0);
        assert_eq!(heap.peak_len, 0);

        for i in 0..32u64 {
            heap.push_edge(3, i);
            heap.push_edge(10_000, i);
        }
        assert!(heap.peak_len <= BUCKET_SHRINK_THRESHOLD / 2);
        let fast_b = heap.buckets.iter().position(|b| b.len() == 32).unwrap();
        let cap_before_fast_clear = heap.buckets[fast_b].capacity();
        while heap.pop_min().is_some() {}
        let wheel3_cap_after_pop = heap.wheel[3].capacity();
        heap.clear();
        assert_eq!(heap.buckets[fast_b].capacity(), cap_before_fast_clear);
        assert_eq!(heap.wheel[3].capacity(), wheel3_cap_after_pop);
        assert_eq!(heap.peak_len, 0);
    }

    #[test]
    fn event_radix_heap_does_not_ping_pong_oversized_edge_now_into_tiny_wheel_slot() {
        let mut heap = EventRadixHeap::new();
        for i in 0..6000u64 {
            heap.push_edge(0, i);
        }
        let big_ptr = heap.edge_now.as_ptr();
        assert!(heap.edge_now.capacity() > BUCKET_SHRINK_THRESHOLD);
        for i in 0..4u64 {
            heap.push_edge(5, 10_000 + i);
        }
        let tiny_wheel_cap = heap.wheel[5].capacity();
        assert!(tiny_wheel_cap <= 8);

        for _ in 0..6000 {
            let _ = heap.pop_min().unwrap();
        }
        assert!(heap.edge_now.is_empty());
        assert_eq!(heap.edge_now.as_ptr(), big_ptr);

        assert_eq!(heap.pop_min(), Some((5, false, 10_003)));
        assert_eq!(heap.edge_now.as_ptr(), big_ptr);
        assert_eq!(heap.wheel[5].capacity(), tiny_wheel_cap);
        assert_eq!(heap.pop_min(), Some((5, false, 10_002)));
        assert_eq!(heap.pop_min(), Some((5, false, 10_001)));
        assert_eq!(heap.pop_min(), Some((5, false, 10_000)));
        assert!(heap.is_empty());
    }

    #[test]
    fn radix_heap_bucket_min_and_single_element_fast_path() {
        let mut heap: RadixHeap<u32> = RadixHeap::new();
        heap.push(100, 1);
        heap.push(10_000, 2);
        heap.push(u32::MAX, 3);
        assert_eq!(heap.pop_min(), Some((100, 1)));
        assert_eq!(heap.pop_min(), Some((10_000, 2)));
        assert_eq!(heap.pop_min(), Some((u32::MAX, 3)));
        assert_eq!(heap.pop_min(), None);
        assert!(heap.bucket_min.iter().all(|&m| m == u32::MAX));

        heap.clear();
        heap.push(0, 10);
        heap.push(1, 11);
        heap.push(u32::MAX, 12);
        heap.clear();
        assert!(heap.bucket_min.iter().all(|&m| m == u32::MAX));
        assert_eq!(heap.last_key(), 0);
    }

    #[test]
    #[should_panic(expected = "radix heap payload high bit is reserved")]
    fn event_radix_heap_rejects_reserved_high_bit_on_push_edge() {
        let mut heap = EventRadixHeap::new();
        heap.push_edge(0, SHRINK_TAG);
    }

    #[test]
    #[should_panic(expected = "radix heap payload high bit is reserved")]
    fn event_radix_heap_rejects_reserved_high_bit_on_push_shrink() {
        let mut heap = EventRadixHeap::new();
        heap.push_shrink(0, SHRINK_TAG | 1);
    }

    #[test]
    #[should_panic(expected = "radix heap key moved backward")]
    fn event_radix_heap_rejects_backward_key_on_push_edge() {
        let mut heap = EventRadixHeap::new();
        heap.push_edge(10, 1);
        assert_eq!(heap.pop_min(), Some((10, false, 1)));
        heap.push_edge(9, 2);
    }

    #[test]
    #[should_panic(expected = "radix heap key moved backward")]
    fn radix_heap_rejects_backward_key() {
        let mut heap: RadixHeap<u32> = RadixHeap::new();
        heap.push(10, 1);
        assert_eq!(heap.pop_min(), Some((10, 1)));
        heap.push(9, 2);
    }
}
