#[derive(Clone, Debug)]
pub struct RadixHeap<T> {
    buckets: [Vec<(u32, T)>; 33],
    non_empty: u64,
    last_key: u32,
    len: usize,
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
            non_empty: 0,
            last_key: 0,
            len: 0,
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
        debug_assert!(key >= self.last_key);
        let b = Self::bucket_index(key ^ self.last_key);
        self.buckets[b].push((key, val));
        self.non_empty |= 1u64 << b;
        self.len += 1;
    }

    pub fn pop_min(&mut self) -> Option<(u32, T)> {
        if self.len == 0 {
            return None;
        }
        if self.buckets[0].is_empty() {
            self.pull();
        }
        let item = self.buckets[0].pop()?;
        self.len -= 1;
        if self.buckets[0].is_empty() {
            self.non_empty &= !1u64;
        }
        Some(item)
    }

    fn pull(&mut self) {
        debug_assert!(self.non_empty != 0);
        let b = self.non_empty.trailing_zeros() as usize;
        debug_assert!(b > 0 && b < 33);
        let mut min_key = u32::MAX;
        for &(k, _) in &self.buckets[b] {
            if k < min_key {
                min_key = k;
            }
        }
        self.last_key = min_key;
        self.non_empty &= !(1u64 << b);
        let mut src = std::mem::take(&mut self.buckets[b]);
        for (k, v) in src.drain(..) {
            let nb = Self::bucket_index(k ^ min_key);
            self.buckets[nb].push((k, v));
            self.non_empty |= 1u64 << nb;
        }
        self.buckets[b] = src;
    }

    pub fn clear(&mut self) {
        let mut mask = self.non_empty;
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            self.buckets[b].clear();
            mask &= mask - 1;
        }
        self.non_empty = 0;
        self.last_key = 0;
        self.len = 0;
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
    buckets: [Vec<(u64, u64)>; RADIX_BUCKETS],
    bucket_min: [u64; RADIX_BUCKETS],
    non_empty: u64,
    last_key: u64,
    len: usize,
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
            buckets: std::array::from_fn(|_| Vec::new()),
            bucket_min: [u64::MAX; RADIX_BUCKETS],
            non_empty: 0,
            last_key: 0,
            len: 0,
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
        debug_assert!(key >= self.last_key);
        debug_assert!((payload & SHRINK_TAG) == 0);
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
    }

    #[inline]
    pub fn push_shrink(&mut self, key: u64, payload: u64) {
        debug_assert!(key >= self.last_key);
        debug_assert!((payload & SHRINK_TAG) == 0);
        let diff = key ^ self.last_key;
        if diff == 0 {
            self.shrink_now.push(payload);
        } else if diff <= WHEEL_MASK_U64 {
            let slot = (key & WHEEL_MASK_U64) as usize;
            self.wheel[slot].push(payload | SHRINK_TAG);
            self.wheel_mask |= 1u64 << slot;
        } else {
            let b = (RADIX_SHIFT_BASE - diff.leading_zeros()) as usize;
            self.buckets[b].push((key, payload | SHRINK_TAG));
            self.non_empty |= 1u64 << b;
            if key < self.bucket_min[b] {
                self.bucket_min[b] = key;
            }
        }
        self.len += 1;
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
            self.wheel_mask &= !(1u64 << slot);
            self.last_key = (self.last_key & !WHEEL_MASK_U64) | (slot as u64);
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
        self.shrink_now.clear();
        self.edge_now.clear();
        let mut wmask = self.wheel_mask;
        while wmask != 0 {
            let s = wmask.trailing_zeros() as usize;
            self.wheel[s].clear();
            wmask &= wmask - 1;
        }
        self.wheel_mask = 0;
        let mut mask = self.non_empty;
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            self.buckets[b].clear();
            self.bucket_min[b] = u64::MAX;
            mask &= mask - 1;
        }
        self.non_empty = 0;
        self.last_key = 0;
        self.len = 0;
    }
}
