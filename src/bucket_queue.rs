#[derive(Clone, Debug)]
pub struct CircularBucketQueue<T> {
    ring: Vec<Vec<T>>,
    mask: usize,
    radix: i32,
    overflow: Vec<(i32, T)>,
    count: usize,
    ring_count: usize,
    current_time: i32,
}

impl<T> CircularBucketQueue<T> {
    pub fn new(requested_radix: usize) -> Self {
        let radix_usize = requested_radix.max(4).next_power_of_two();
        let mut ring = Vec::with_capacity(radix_usize);
        for _ in 0..radix_usize {
            ring.push(Vec::new());
        }
        Self {
            ring,
            mask: radix_usize - 1,
            radix: radix_usize as i32,
            overflow: Vec::new(),
            count: 0,
            ring_count: 0,
            current_time: 0,
        }
    }

    pub fn clear(&mut self) {
        for bucket in &mut self.ring {
            bucket.clear();
        }
        self.overflow.clear();
        self.count = 0;
        self.ring_count = 0;
        self.current_time = 0;
    }

    pub fn clear_and_release(&mut self) {
        for bucket in &mut self.ring {
            *bucket = Vec::new();
        }
        self.overflow = Vec::new();
        self.count = 0;
        self.ring_count = 0;
        self.current_time = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn push(&mut self, time: i32, item: T) {
        debug_assert!(time >= self.current_time);
        let dt = time - self.current_time;
        if dt < self.radix {
            let slot = (time as usize) & self.mask;
            self.ring[slot].push(item);
            self.ring_count += 1;
        } else {
            self.overflow.push((time, item));
        }
        self.count += 1;
    }

    #[inline]
    pub fn has_at(&self, time: i32) -> bool {
        !self.ring[(time as usize) & self.mask].is_empty()
    }

    #[inline]
    pub fn pop_at(&mut self, time: i32) -> Option<T> {
        let slot = (time as usize) & self.mask;
        let item = self.ring[slot].pop()?;
        self.count -= 1;
        self.ring_count -= 1;
        Some(item)
    }

    pub fn advance_to(&mut self, new_time: i32) {
        if new_time <= self.current_time {
            return;
        }
        self.current_time = new_time;
        if !self.overflow.is_empty() {
            let limit = new_time + self.radix;
            let mut i = 0;
            while i < self.overflow.len() {
                if self.overflow[i].0 < limit {
                    let (t, item) = self.overflow.swap_remove(i);
                    let slot = (t as usize) & self.mask;
                    self.ring[slot].push(item);
                    self.ring_count += 1;
                } else {
                    i += 1;
                }
            }
        }
    }

    pub fn peek_next_time(&self, from_time: i32) -> Option<i32> {
        if self.count == 0 {
            return None;
        }
        if self.ring_count > 0 {
            let max_scan = self.radix;
            for dt in 0..max_scan {
                let t = from_time + dt;
                if !self.ring[(t as usize) & self.mask].is_empty() {
                    return Some(t);
                }
            }
        }
        let mut min_t = i32::MAX;
        for &(t, _) in &self.overflow {
            if t < min_t {
                min_t = t;
            }
        }
        if min_t == i32::MAX {
            None
        } else {
            Some(min_t)
        }
    }
}
