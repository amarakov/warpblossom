use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const MAX_SPIN_WORKERS: usize = 32;

const SLOT_IDLE: u64 = 0;
const SLOT_PARKED: u64 = 1;
const SLOT_READY: u64 = 2;
const SLOT_DONE: u64 = 3;
const SLOT_SHUTDOWN: u64 = 4;
const SLOT_DONE_PARKED: u64 = 5;

#[inline]
const fn is_done_state(st: u64) -> bool {
    st == SLOT_DONE || st == SLOT_DONE_PARKED
}

const WORKER_SPIN_DURATION: Duration = Duration::from_micros(750);
const JOINER_SPIN_DURATION: Duration = Duration::from_micros(250);
const SPIN_CHECK_BATCH: u32 = 256;

fn noop_task(_data: *mut ()) {}

#[repr(align(64))]
struct WorkerSlot {
    state: AtomicU64,
    task_fn: UnsafeCell<fn(*mut ())>,
    task_data: AtomicPtr<()>,
    done_waiting: AtomicBool,
    panic_payload: UnsafeCell<Option<Box<dyn Any + Send>>>,
    park_lock: Mutex<bool>,
    park_cvar: Condvar,
    done_lock: Mutex<bool>,
    done_cvar: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(SLOT_IDLE),
            task_fn: UnsafeCell::new(noop_task),
            task_data: AtomicPtr::new(ptr::null_mut()),
            done_waiting: AtomicBool::new(false),
            panic_payload: UnsafeCell::new(None),
            park_lock: Mutex::new(false),
            park_cvar: Condvar::new(),
            done_lock: Mutex::new(false),
            done_cvar: Condvar::new(),
        }
    }
}

struct SpinPoolInner {
    num_workers: usize,
    avail_mask: AtomicU64,
    parked_mask: AtomicU64,
    dispatch_gen: AtomicU64,
    slots: Box<[WorkerSlot]>,
}

impl SpinPoolInner {
    fn new(num_workers: usize) -> Self {
        let mut slots = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            slots.push(WorkerSlot::new());
        }
        let init_mask = if num_workers == 0 {
            0
        } else if num_workers >= 64 {
            u64::MAX
        } else {
            (1u64 << num_workers) - 1
        };
        Self {
            num_workers,
            avail_mask: AtomicU64::new(init_mask),
            parked_mask: AtomicU64::new(0),
            dispatch_gen: AtomicU64::new(0),
            slots: slots.into_boxed_slice(),
        }
    }

    #[inline]
    fn try_claim_worker(&self, max_workers: usize) -> Option<usize> {
        let limit = max_workers.min(self.num_workers);
        if limit == 0 {
            return None;
        }
        let allowed_mask = if limit >= 64 {
            u64::MAX
        } else {
            (1u64 << limit) - 1
        };
        let mut cur = self.avail_mask.load(Ordering::Acquire);
        loop {
            let candidates = cur & allowed_mask;
            if candidates == 0 {
                return None;
            }
            let parked = self.parked_mask.load(Ordering::Relaxed);
            let hot = candidates & !parked;
            let pick = if hot != 0 { hot } else { candidates };
            let idx = pick.trailing_zeros() as usize;
            let bit = 1u64 << idx;
            match self.avail_mask.compare_exchange_weak(
                cur,
                cur & !bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(idx),
                Err(next) => cur = next,
            }
        }
    }
}

struct InnerPtr(*const SpinPoolInner);

unsafe impl Send for InnerPtr {}

fn worker_loop(inner_ptr: InnerPtr, idx: usize) {
    let inner = unsafe { &*inner_ptr.0 };
    let slot = &inner.slots[idx];
    let bit = 1u64 << idx;
    let mut spin_start = Instant::now();
    let mut spin_iters: u32 = 0;

    loop {
        let st = slot.state.load(Ordering::Acquire);
        if st == SLOT_READY {
            let func = unsafe { *slot.task_fn.get() };
            let data = slot.task_data.load(Ordering::Relaxed);
            let res = panic::catch_unwind(AssertUnwindSafe(|| func(data)));
            if let Err(payload) = res {
                unsafe {
                    *slot.panic_payload.get() = Some(payload);
                }
            }
            slot.state.store(SLOT_DONE, Ordering::SeqCst);
            if slot.done_waiting.load(Ordering::SeqCst) {
                let _guard = slot.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.done_cvar.notify_one();
            }
            spin_start = Instant::now();
            spin_iters = 0;
            continue;
        }
        if st == SLOT_SHUTDOWN {
            return;
        }

        std::hint::spin_loop();
        spin_iters = spin_iters.wrapping_add(1);
        if (spin_iters & (SPIN_CHECK_BATCH - 1)) == 0
            && (st == SLOT_IDLE || st == SLOT_DONE)
            && spin_start.elapsed() >= WORKER_SPIN_DURATION
        {
            let mut guard = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            let parked_ok = loop {
                let cur = slot.state.load(Ordering::Acquire);
                let target = match cur {
                    SLOT_IDLE => SLOT_PARKED,
                    SLOT_DONE => SLOT_DONE_PARKED,
                    _ => break false,
                };
                if slot
                    .state
                    .compare_exchange(cur, target, Ordering::SeqCst, Ordering::Acquire)
                    .is_ok()
                {
                    break true;
                }
            };
            if parked_ok {
                inner.parked_mask.fetch_or(bit, Ordering::Release);
                loop {
                    let cur = slot.state.load(Ordering::Acquire);
                    if cur != SLOT_PARKED && cur != SLOT_DONE_PARKED {
                        break;
                    }
                    guard = slot
                        .park_cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                inner.parked_mask.fetch_and(!bit, Ordering::Release);
                spin_start = Instant::now();
                spin_iters = 0;
            }
        }
    }
}

struct TaskEnvelope<F, R> {
    func: Option<F>,
    result: Option<R>,
}

fn invoke_task<F, R>(data: *mut ())
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let env = unsafe { &mut *(data as *mut TaskEnvelope<F, R>) };
    if let Some(f) = env.func.take() {
        env.result = Some(f());
    }
}

struct JoinGuard<'a> {
    inner: &'a SpinPoolInner,
    idx: usize,
    completed: bool,
}

impl<'a> JoinGuard<'a> {
    fn wait_and_release(&mut self) -> Option<Box<dyn Any + Send>> {
        if self.completed {
            return None;
        }
        let slot = &self.inner.slots[self.idx];
        let mut spin_start: Option<Instant> = None;
        let mut spin_iters: u32 = 0;
        while !is_done_state(slot.state.load(Ordering::Acquire)) {
            std::hint::spin_loop();
            spin_iters = spin_iters.wrapping_add(1);
            if (spin_iters & (SPIN_CHECK_BATCH - 1)) == 0 {
                let start = *spin_start.get_or_insert_with(Instant::now);
                if start.elapsed() >= JOINER_SPIN_DURATION {
                    let mut guard = slot.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                    slot.done_waiting.store(true, Ordering::SeqCst);
                    while !is_done_state(slot.state.load(Ordering::SeqCst)) {
                        guard = slot
                            .done_cvar
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    slot.done_waiting.store(false, Ordering::Relaxed);
                    break;
                }
            }
        }
        let worker_panic = unsafe { (*slot.panic_payload.get()).take() };
        if slot
            .state
            .compare_exchange(
                SLOT_DONE,
                SLOT_IDLE,
                Ordering::Release,
                Ordering::Relaxed,
            )
            .is_err()
        {
            let prev = slot.state.swap(SLOT_PARKED, Ordering::Release);
            debug_assert_eq!(prev, SLOT_DONE_PARKED);
        }
        self.inner
            .avail_mask
            .fetch_or(1u64 << self.idx, Ordering::Release);
        self.completed = true;
        worker_panic
    }
}

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.wait_and_release();
        }
    }
}

pub struct SpinPool {
    inner: *const SpinPoolInner,
    handles: Vec<JoinHandle<()>>,
}

unsafe impl Send for SpinPool {}
unsafe impl Sync for SpinPool {}

static GLOBAL_SPIN_POOL: OnceLock<SpinPool> = OnceLock::new();

fn default_worker_count() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .saturating_sub(1)
        .clamp(1, MAX_SPIN_WORKERS)
}

impl SpinPool {
    pub fn global() -> &'static SpinPool {
        GLOBAL_SPIN_POOL.get_or_init(|| SpinPool::new(default_worker_count()))
    }

    pub fn new(num_workers: usize) -> Self {
        Self::new_with_spawner(num_workers, |idx, ptr| {
            thread::Builder::new()
                .name(format!("warp-spin-{}", idx))
                .spawn(move || worker_loop(ptr, idx))
        })
        .expect("spawn spin worker thread")
    }

    fn new_with_spawner<F>(num_workers: usize, mut spawn: F) -> std::io::Result<Self>
    where
        F: FnMut(usize, InnerPtr) -> std::io::Result<JoinHandle<()>>,
    {
        let count = num_workers.min(MAX_SPIN_WORKERS);
        let mut pool = Self {
            inner: Box::into_raw(Box::new(SpinPoolInner::new(count))),
            handles: Vec::with_capacity(count),
        };
        for idx in 0..count {
            let ptr = InnerPtr(pool.inner);
            let handle = spawn(idx, ptr)?;
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    #[inline]
    fn inner(&self) -> &SpinPoolInner {
        unsafe { &*self.inner }
    }

    #[inline]
    pub fn num_workers(&self) -> usize {
        self.inner().num_workers
    }

    #[inline]
    pub fn total_threads(&self) -> usize {
        self.num_workers() + 1
    }

    #[inline]
    pub fn dispatch_count(&self) -> u64 {
        self.inner().dispatch_gen.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn parked_worker_count(&self) -> u32 {
        self.inner().parked_mask.load(Ordering::Acquire).count_ones()
    }

    #[inline]
    pub fn join<A, B, RA, RB>(&self, oper_a: A, oper_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        self.join_with_limit(self.num_workers(), oper_a, oper_b)
    }

    pub fn join_with_limit<A, B, RA, RB>(
        &self,
        max_workers: usize,
        oper_a: A,
        oper_b: B,
    ) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        let inner = self.inner();
        let Some(idx) = inner.try_claim_worker(max_workers) else {
            let ra = oper_a();
            let rb = oper_b();
            return (ra, rb);
        };

        let mut env_b = TaskEnvelope {
            func: Some(oper_b),
            result: None,
        };
        let slot = &inner.slots[idx];
        unsafe {
            *slot.task_fn.get() = invoke_task::<B, RB>;
            *slot.panic_payload.get() = None;
        }
        slot.task_data
            .store((&mut env_b as *mut TaskEnvelope<B, RB>).cast::<()>(), Ordering::Relaxed);
        inner.dispatch_gen.fetch_add(1, Ordering::Relaxed);

        let mut guard = JoinGuard {
            inner,
            idx,
            completed: false,
        };
        let prev = slot.state.swap(SLOT_READY, Ordering::SeqCst);
        debug_assert!(prev == SLOT_IDLE || prev == SLOT_PARKED);
        if prev == SLOT_PARKED {
            let _park_g = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            slot.park_cvar.notify_one();
        }

        let res_a = panic::catch_unwind(AssertUnwindSafe(oper_a));
        let worker_panic = guard.wait_and_release();

        match (res_a, worker_panic) {
            (Err(pa), _) => panic::resume_unwind(pa),
            (Ok(_), Some(pb)) => panic::resume_unwind(pb),
            (Ok(ra), None) => (ra, env_b.result.take().expect("worker task result")),
        }
    }

    pub fn for_each_index<F>(&self, max_workers: usize, len: usize, min_chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let chunk = min_chunk.max(1);
        self.for_each_index_rec(max_workers, 0, len, chunk, &f);
    }

    fn for_each_index_rec<F>(
        &self,
        max_workers: usize,
        start: usize,
        end: usize,
        min_chunk: usize,
        f: &F,
    ) where
        F: Fn(usize, usize) + Sync,
    {
        let len = end - start;
        if len == 0 {
            return;
        }
        if max_workers == 0 || len <= min_chunk {
            f(start, end);
            return;
        }
        let mid = start + len / 2;
        self.join_with_limit(
            max_workers,
            || self.for_each_index_rec(max_workers, start, mid, min_chunk, f),
            || self.for_each_index_rec(max_workers, mid, end, min_chunk, f),
        );
    }

    pub fn for_each_mut<T, F>(&self, max_workers: usize, slice: &mut [T], min_chunk: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let chunk = min_chunk.max(1);
        self.for_each_mut_rec(max_workers, 0, slice, chunk, &f);
    }

    fn for_each_mut_rec<T, F>(
        &self,
        max_workers: usize,
        base_idx: usize,
        slice: &mut [T],
        min_chunk: usize,
        f: &F,
    ) where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return;
        }
        if max_workers == 0 || len <= min_chunk {
            f(base_idx, slice);
            return;
        }
        let mid = len / 2;
        let (left, right) = slice.split_at_mut(mid);
        self.join_with_limit(
            max_workers,
            || self.for_each_mut_rec(max_workers, base_idx, left, min_chunk, f),
            || self.for_each_mut_rec(max_workers, base_idx + mid, right, min_chunk, f),
        );
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        let inner = self.inner();
        for slot in inner.slots.iter() {
            let _guard = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            slot.state.store(SLOT_SHUTDOWN, Ordering::SeqCst);
            slot.park_cvar.notify_one();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        unsafe {
            drop(Box::from_raw(self.inner as *mut SpinPoolInner));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn spin_pool_partial_spawn_failure_shuts_down_started_workers() {
        static EXITED: AtomicUsize = AtomicUsize::new(0);
        EXITED.store(0, Ordering::SeqCst);
        let res = SpinPool::new_with_spawner(4, |idx, ptr| {
            if idx == 2 {
                return Err(io::Error::other("simulated spawn failure"));
            }
            thread::Builder::new().spawn(move || {
                worker_loop(ptr, idx);
                EXITED.fetch_add(1, Ordering::SeqCst);
            })
        });
        assert!(res.is_err());
        assert_eq!(EXITED.load(Ordering::SeqCst), 2);
    }
}
