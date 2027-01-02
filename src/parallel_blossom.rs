use crate::arena::{
    ensure_bounded_push_cap, BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_MINUS,
    STATE_PLUS,
};
use crate::bucket_queue::CircularBucketQueue;
use crate::grid::{
    weighted_torus_crossing_lazy, ImplicitGrid, MagicDiv, WeightedTorusPathFinder, DIR_BOUNDARY,
    DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP, MAX_EDGE_EVENT_NODES,
};
use crate::prematch::prematch_two_pass;
use crate::spin_pool::SpinPool;
use crate::traits::{DualGridMetric, MwpmBackend};
use crate::types::{
    dual_sum_2x_to_weight_u32, BlossomDualEntry, BlossomId, BoundaryMode, DualCertificate,
    GridEdgeWeights, MatchedPair, MatchingSolution, NodeId, SolveStats, SolverConfig, Topology,
    WarpError, WeightMode,
};
use crate::warm_start::WarmArenaSnapshot;
use crate::WarpBlossomSolver;
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParallelExecutor {
    SpinPool,
    Rayon,
}

#[inline]
fn exec_join<A, B, RA, RB>(
    executor: ParallelExecutor,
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
    if max_workers == 0 {
        let ra = oper_a();
        let rb = oper_b();
        return (ra, rb);
    }
    match executor {
        ParallelExecutor::SpinPool => SpinPool::global().join_with_limit(max_workers, oper_a, oper_b),
        ParallelExecutor::Rayon => rayon::join(oper_a, oper_b),
    }
}

pub(crate) struct GlobalNodeArena {
    width: u32,
    height: u32,
    num_nodes: usize,
    owner: UnsafeCell<Vec<u32>>,
    source_leaf: UnsafeCell<Vec<u32>>,
    vert_next: UnsafeCell<Vec<u32>>,
    frozen_excess: UnsafeCell<Vec<i32>>,
}

impl GlobalNodeArena {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        let num_nodes = (width as usize) * (height as usize);
        Self {
            width,
            height,
            num_nodes,
            owner: UnsafeCell::new(vec![0u32; num_nodes]),
            source_leaf: UnsafeCell::new(vec![0u32; num_nodes]),
            vert_next: UnsafeCell::new(vec![0u32; num_nodes]),
            frozen_excess: UnsafeCell::new(vec![0i32; num_nodes]),
        }
    }

    #[inline]
    pub(crate) fn lease(&mut self) -> TileLease<'_> {
        let raw = GlobalNodeRaw {
            width: self.width,
            height: self.height,
            num_nodes: self.num_nodes,
            owner: self.owner.get_mut().as_mut_ptr(),
            source_leaf: self.source_leaf.get_mut().as_mut_ptr(),
            vert_next: self.vert_next.get_mut().as_mut_ptr(),
            frozen_excess: self.frozen_excess.get_mut().as_mut_ptr(),
            _marker: PhantomData,
        };
        TileLease {
            rect: TileRect {
                x0: 0,
                x1: self.width,
                y0: 0,
                y1: self.height,
            },
            raw,
        }
    }

    pub(crate) fn into_decoded_vecs(self) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<i32>) {
        let mut owner = self.owner.into_inner();
        for o in &mut owner {
            *o = o.wrapping_sub(1);
        }
        (
            owner,
            self.source_leaf.into_inner(),
            self.vert_next.into_inner(),
            self.frozen_excess.into_inner(),
        )
    }
}

pub(crate) struct TileLease<'a> {
    rect: TileRect,
    raw: GlobalNodeRaw<'a>,
}

unsafe impl Send for TileLease<'_> {}

impl<'a> TileLease<'a> {
    #[inline]
    pub(crate) const fn rect(&self) -> TileRect {
        self.rect
    }

    #[inline]
    pub(crate) fn split_x(self, cut_x: u32) -> (Self, Self) {
        assert!(self.rect.x0 < cut_x && cut_x < self.rect.x1);
        let left = Self {
            rect: TileRect {
                x0: self.rect.x0,
                x1: cut_x,
                y0: self.rect.y0,
                y1: self.rect.y1,
            },
            raw: self.raw,
        };
        let right = Self {
            rect: TileRect {
                x0: cut_x,
                x1: self.rect.x1,
                y0: self.rect.y0,
                y1: self.rect.y1,
            },
            raw: self.raw,
        };
        (left, right)
    }

    #[inline]
    pub(crate) fn split_y(self, cut_y: u32) -> (Self, Self) {
        assert!(self.rect.y0 < cut_y && cut_y < self.rect.y1);
        let top = Self {
            rect: TileRect {
                x0: self.rect.x0,
                x1: self.rect.x1,
                y0: self.rect.y0,
                y1: cut_y,
            },
            raw: self.raw,
        };
        let bot = Self {
            rect: TileRect {
                x0: self.rect.x0,
                x1: self.rect.x1,
                y0: cut_y,
                y1: self.rect.y1,
            },
            raw: self.raw,
        };
        (top, bot)
    }

    #[inline]
    pub(crate) fn reunify(first: Self, second: Self) -> Self {
        assert_eq!(first.raw.owner, second.raw.owner);
        assert_eq!(first.raw.source_leaf, second.raw.source_leaf);
        assert_eq!(first.raw.vert_next, second.raw.vert_next);
        assert_eq!(first.raw.frozen_excess, second.raw.frozen_excess);
        assert_eq!(first.raw.width, second.raw.width);
        assert_eq!(first.raw.height, second.raw.height);
        assert_eq!(first.raw.num_nodes, second.raw.num_nodes);
        let a = first.rect;
        let b = second.rect;
        let adj_y = a.x0 == b.x0 && a.x1 == b.x1 && (a.y1 == b.y0 || b.y1 == a.y0);
        let adj_x = a.y0 == b.y0 && a.y1 == b.y1 && (a.x1 == b.x0 || b.x1 == a.x0);
        assert!(adj_x || adj_y, "TileLease::reunify requires adjacent rects");
        Self {
            rect: TileRect {
                x0: a.x0.min(b.x0),
                x1: a.x1.max(b.x1),
                y0: a.y0.min(b.y0),
                y1: a.y1.max(b.y1),
            },
            raw: first.raw,
        }
    }
}

#[derive(Clone, Copy)]
struct GlobalNodeRaw<'a> {
    width: u32,
    height: u32,
    num_nodes: usize,
    owner: *mut u32,
    source_leaf: *mut u32,
    vert_next: *mut u32,
    frozen_excess: *mut i32,
    _marker: PhantomData<&'a GlobalNodeArena>,
}

unsafe impl Send for GlobalNodeRaw<'_> {}
unsafe impl Sync for GlobalNodeRaw<'_> {}

impl GlobalNodeRaw<'_> {
    #[inline]
    fn debug_assert_in_rect(self, rect: TileRect, u: u32) {
        debug_assert!((u as usize) < self.num_nodes);
        let gy = u / self.width;
        let gx = u % self.width;
        debug_assert!(gx >= rect.x0 && gx < rect.x1);
        debug_assert!(gy >= rect.y0 && gy < rect.y1);
        debug_assert!(gy < self.height);
    }

    #[inline]
    fn remap_rows_range(
        self,
        y0: usize,
        ry0: usize,
        ry1: usize,
        x0: usize,
        x1: usize,
        r_off: u32,
    ) {
        let gw = self.width as usize;
        for ry in ry0..ry1 {
            let row_base = (y0 + ry) * gw;
            for gx in x0..x1 {
                let idx = row_base + gx;
                unsafe {
                    let o_ptr = self.owner.add(idx);
                    let o = *o_ptr;
                    if o != 0 {
                        *o_ptr = o + r_off;
                        let sl_ptr = self.source_leaf.add(idx);
                        debug_assert_ne!(*sl_ptr, NONE_U32);
                        *sl_ptr += r_off;
                    }
                }
            }
        }
    }

    #[inline]
    fn remap_rows_range_map(
        self,
        y0: usize,
        ry0: usize,
        ry1: usize,
        x0: usize,
        x1: usize,
        map: &[u32],
    ) {
        let gw = self.width as usize;
        for ry in ry0..ry1 {
            let row_base = (y0 + ry) * gw;
            for gx in x0..x1 {
                let idx = row_base + gx;
                unsafe {
                    let o_ptr = self.owner.add(idx);
                    let o = *o_ptr;
                    if o != 0 {
                        let new_o = map[(o - 1) as usize];
                        debug_assert_ne!(new_o, NONE_U32);
                        *o_ptr = new_o + 1;
                        let sl_ptr = self.source_leaf.add(idx);
                        let sl = *sl_ptr;
                        debug_assert_ne!(sl, NONE_U32);
                        let new_sl = map[sl as usize];
                        debug_assert_ne!(new_sl, NONE_U32);
                        *sl_ptr = new_sl;
                    }
                }
            }
        }
    }
}

pub(crate) trait NodeBacking {
    fn owner(&self, arena: &TileArena, u: u32) -> u32;
    fn set_owner(&mut self, arena: &mut TileArena, u: u32, val: u32);
    fn source_leaf(&self, arena: &TileArena, u: u32) -> u32;
    fn set_source_leaf(&mut self, arena: &mut TileArena, u: u32, val: u32);
    fn vert_next(&self, arena: &TileArena, u: u32) -> u32;
    fn set_vert_next(&mut self, arena: &mut TileArena, u: u32, val: u32);
    fn frozen_excess(&self, arena: &TileArena, u: u32) -> i32;
    fn set_frozen_excess(&mut self, arena: &mut TileArena, u: u32, val: i32);
    fn divmod_global_xy(&self, grid: &ImplicitGrid, arena: &TileArena, u: u32) -> (u32, u32);
    #[allow(clippy::too_many_arguments)]
    fn step_xy<const IS_TORUS: bool>(
        &self,
        rect: TileRect,
        gw: u32,
        gh: u32,
        allow_wrap_x: bool,
        allow_wrap_y: bool,
        u: u32,
        gx: u32,
        gy: u32,
        dir: u8,
    ) -> TileStep;
}

pub(crate) struct LocalNodeBacking;

impl NodeBacking for LocalNodeBacking {
    #[inline]
    fn owner(&self, arena: &TileArena, u: u32) -> u32 {
        arena.owner[u as usize]
    }

    #[inline]
    fn set_owner(&mut self, arena: &mut TileArena, u: u32, val: u32) {
        arena.owner[u as usize] = val;
    }

    #[inline]
    fn source_leaf(&self, arena: &TileArena, u: u32) -> u32 {
        arena.source_leaf[u as usize]
    }

    #[inline]
    fn set_source_leaf(&mut self, arena: &mut TileArena, u: u32, val: u32) {
        arena.source_leaf[u as usize] = val;
    }

    #[inline]
    fn vert_next(&self, arena: &TileArena, u: u32) -> u32 {
        arena.vert_next[u as usize]
    }

    #[inline]
    fn set_vert_next(&mut self, arena: &mut TileArena, u: u32, val: u32) {
        arena.vert_next[u as usize] = val;
    }

    #[inline]
    fn frozen_excess(&self, arena: &TileArena, u: u32) -> i32 {
        arena.frozen_excess[u as usize]
    }

    #[inline]
    fn set_frozen_excess(&mut self, arena: &mut TileArena, u: u32, val: i32) {
        arena.frozen_excess[u as usize] = val;
    }

    #[inline]
    fn divmod_global_xy(&self, _grid: &ImplicitGrid, arena: &TileArena, u: u32) -> (u32, u32) {
        let (ly, lx) = arena.tw_div.divmod(u);
        (arena.rect.y0 + ly, arena.rect.x0 + lx)
    }

    #[inline]
    fn step_xy<const IS_TORUS: bool>(
        &self,
        rect: TileRect,
        gw: u32,
        gh: u32,
        allow_wrap_x: bool,
        allow_wrap_y: bool,
        u: u32,
        gx: u32,
        gy: u32,
        dir: u8,
    ) -> TileStep {
        tile_step_xy::<IS_TORUS>(
            rect,
            gw,
            gh,
            allow_wrap_x,
            allow_wrap_y,
            u,
            gx - rect.x0,
            gy - rect.y0,
            dir,
        )
    }
}

pub(crate) struct SharedGlobalBacking<'a> {
    raw: GlobalNodeRaw<'a>,
    rect: TileRect,
    _borrow: PhantomData<&'a mut ()>,
}

impl<'a> SharedGlobalBacking<'a> {
    #[inline]
    pub(crate) fn new(lease: &'a mut TileLease<'_>) -> Self {
        Self {
            raw: lease.raw,
            rect: lease.rect,
            _borrow: PhantomData,
        }
    }
}

impl NodeBacking for SharedGlobalBacking<'_> {
    #[inline]
    fn owner(&self, _arena: &TileArena, u: u32) -> u32 {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe { *self.raw.owner.add(u as usize) }.wrapping_sub(1)
    }

    #[inline]
    fn set_owner(&mut self, _arena: &mut TileArena, u: u32, val: u32) {
        self.raw.debug_assert_in_rect(self.rect, u);
        debug_assert!(val == NONE_U32 || val < u32::MAX - 1);
        unsafe {
            *self.raw.owner.add(u as usize) = val.wrapping_add(1);
        }
    }

    #[inline]
    fn source_leaf(&self, _arena: &TileArena, u: u32) -> u32 {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe { *self.raw.source_leaf.add(u as usize) }
    }

    #[inline]
    fn set_source_leaf(&mut self, _arena: &mut TileArena, u: u32, val: u32) {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe {
            *self.raw.source_leaf.add(u as usize) = val;
        }
    }

    #[inline]
    fn vert_next(&self, _arena: &TileArena, u: u32) -> u32 {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe { *self.raw.vert_next.add(u as usize) }
    }

    #[inline]
    fn set_vert_next(&mut self, _arena: &mut TileArena, u: u32, val: u32) {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe {
            *self.raw.vert_next.add(u as usize) = val;
        }
    }

    #[inline]
    fn frozen_excess(&self, _arena: &TileArena, u: u32) -> i32 {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe { *self.raw.frozen_excess.add(u as usize) }
    }

    #[inline]
    fn set_frozen_excess(&mut self, _arena: &mut TileArena, u: u32, val: i32) {
        self.raw.debug_assert_in_rect(self.rect, u);
        unsafe {
            *self.raw.frozen_excess.add(u as usize) = val;
        }
    }

    #[inline]
    fn divmod_global_xy(&self, grid: &ImplicitGrid, _arena: &TileArena, u: u32) -> (u32, u32) {
        grid.divmod_width(u)
    }

    #[inline]
    fn step_xy<const IS_TORUS: bool>(
        &self,
        rect: TileRect,
        gw: u32,
        gh: u32,
        allow_wrap_x: bool,
        allow_wrap_y: bool,
        u: u32,
        gx: u32,
        gy: u32,
        dir: u8,
    ) -> TileStep {
        global_tile_step_xy::<IS_TORUS>(rect, gw, gh, allow_wrap_x, allow_wrap_y, u, gx, gy, dir)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TileRect {
    pub(crate) x0: u32,
    pub(crate) x1: u32,
    pub(crate) y0: u32,
    pub(crate) y1: u32,
}

impl TileRect {
    #[inline]
    const fn width(self) -> u32 {
        self.x1 - self.x0
    }

    #[inline]
    const fn height(self) -> u32 {
        self.y1 - self.y0
    }

    #[inline]
    const fn num_nodes(self) -> u32 {
        self.width() * self.height()
    }
}

const NO_TREE_SLOT: u32 = 0;
const PAUSED_TAG: u32 = 0x8000_0000;
pub(crate) const SINGLETON_TREE_TAG: u32 = u32::MAX - 1;
pub(crate) const BLOSSOM_TAG: u32 = 0x8000_0000;

const SEAM_LEFT: u8 = 1 << 0;
const SEAM_RIGHT: u8 = 1 << 1;
const SEAM_TOP: u8 = 1 << 2;
const SEAM_BOTTOM: u8 = 1 << 3;
const SEAM_ALL: u8 = 0xFF;

#[inline]
const fn seam_bit_for_dir(dir: u8) -> u8 {
    match dir {
        DIR_LEFT => SEAM_LEFT,
        DIR_RIGHT => SEAM_RIGHT,
        DIR_UP => SEAM_TOP,
        DIR_DOWN => SEAM_BOTTOM,
        _ => SEAM_ALL,
    }
}

#[inline]
const fn opened_seams(
    child: TileRect,
    merged: TileRect,
    gw: u32,
    gh: u32,
    is_torus: bool,
) -> u8 {
    let mut opened = 0u8;
    let wrap_x_now = is_torus && merged.x0 == 0 && merged.x1 == gw;
    let wrap_y_now = is_torus && merged.y0 == 0 && merged.y1 == gh;
    if child.x0 > merged.x0 || (child.x0 == 0 && wrap_x_now) {
        opened |= SEAM_LEFT;
    }
    if child.x1 < merged.x1 || (child.x1 == gw && wrap_x_now) {
        opened |= SEAM_RIGHT;
    }
    if child.y0 > merged.y0 || (child.y0 == 0 && wrap_y_now) {
        opened |= SEAM_TOP;
    }
    if child.y1 < merged.y1 || (child.y1 == gh && wrap_y_now) {
        opened |= SEAM_BOTTOM;
    }
    opened
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EncodedRegion(pub(crate) u32);

impl EncodedRegion {
    #[allow(dead_code)]
    pub(crate) const NONE: Self = Self(0);

    #[inline(always)]
    pub(crate) const fn encode(r: u32) -> Self {
        debug_assert!(r == NONE_U32 || r < u32::MAX - 1);
        Self(r.wrapping_add(1))
    }

    #[inline(always)]
    pub(crate) const fn decode(self) -> u32 {
        self.0.wrapping_sub(1)
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) const fn is_none(self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(crate) enum LeafKind {
    Empty,
    Leaf(u32),
    BlossomMeta(u32),
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LeafWord(pub(crate) u32);

impl LeafWord {
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) const fn decode(self) -> LeafKind {
        if self.0 == NONE_U32 {
            LeafKind::Empty
        } else if (self.0 & BLOSSOM_TAG) != 0 {
            LeafKind::BlossomMeta(self.0 & !BLOSSOM_TAG)
        } else {
            LeafKind::Leaf(self.0)
        }
    }

    #[inline(always)]
    pub(crate) const fn is_blossom(self) -> bool {
        self.0 != NONE_U32 && (self.0 & BLOSSOM_TAG) != 0
    }

    #[inline(always)]
    pub(crate) const fn blossom_meta_index(self) -> usize {
        debug_assert!(self.is_blossom());
        (self.0 & !BLOSSOM_TAG) as usize
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(dead_code)]
pub(crate) enum TreeSlotKind {
    None,
    Singleton,
    Paused(usize),
    Slot(usize),
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TreeSlotWord(pub(crate) u32);

impl TreeSlotWord {
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) const fn decode(self) -> TreeSlotKind {
        if self.0 == NO_TREE_SLOT || self.0 == NONE_U32 {
            TreeSlotKind::None
        } else if self.0 == SINGLETON_TREE_TAG {
            TreeSlotKind::Singleton
        } else if self.0 >= PAUSED_TAG {
            TreeSlotKind::Paused((self.0 & !PAUSED_TAG) as usize)
        } else {
            TreeSlotKind::Slot((self.0 - 1) as usize)
        }
    }

    #[inline(always)]
    pub(crate) const fn is_real(self) -> bool {
        self.0 != NO_TREE_SLOT && self.0 < PAUSED_TAG
    }

    #[inline(always)]
    pub(crate) const fn real_index(self) -> usize {
        debug_assert!(self.is_real());
        (self.0 - 1) as usize
    }

    #[inline(always)]
    pub(crate) const fn is_paused(self) -> bool {
        self.0 >= PAUSED_TAG && self.0 < SINGLETON_TREE_TAG
    }

    #[inline(always)]
    pub(crate) const fn is_none(self) -> bool {
        self.0 == NO_TREE_SLOT || self.0 == NONE_U32
    }
}

#[inline]
pub(crate) const fn encode_opt_region(r: u32) -> u32 {
    EncodedRegion::encode(r).0
}

#[inline]
pub(crate) const fn decode_opt_region(enc: u32) -> u32 {
    EncodedRegion(enc).decode()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CompactBlossomMeta {
    pub(crate) start: u32,
    pub(crate) len: u32,
    pub(crate) match_my_leaf: u32,
}

const ZERO_PAGE_BLOCK: usize = 1024;

#[inline]
fn is_likely_dense_u32(src: &[u32]) -> bool {
    let n = src.len();
    if n < ZERO_PAGE_BLOCK * 4 {
        return false;
    }
    let step = n / 16;
    let mut non_zero = 0usize;
    for i in 0..16 {
        if src[i * step] != 0 {
            non_zero += 1;
        }
    }
    non_zero >= 8
}

#[inline]
fn is_likely_dense_i32(src: &[i32]) -> bool {
    let n = src.len();
    if n < ZERO_PAGE_BLOCK * 4 {
        return false;
    }
    let step = n / 16;
    let mut non_zero = 0usize;
    for i in 0..16 {
        if src[i * step] != 0 {
            non_zero += 1;
        }
    }
    non_zero >= 8
}

#[inline]
fn copy_zero_blocks_u32(dst: &mut [u32], src: &[u32], r_off: u32) {
    debug_assert_eq!(dst.len(), src.len());
    if r_off == 0 && is_likely_dense_u32(src) {
        dst.copy_from_slice(src);
        return;
    }
    for (d_blk, s_blk) in dst
        .chunks_mut(ZERO_PAGE_BLOCK)
        .zip(src.chunks(ZERO_PAGE_BLOCK))
    {
        let mut or_acc = 0u32;
        for &x in s_blk {
            or_acc |= x;
        }
        if or_acc == 0 {
            continue;
        }
        if r_off == 0 {
            d_blk.copy_from_slice(s_blk);
        } else {
            for (d, &s) in d_blk.iter_mut().zip(s_blk) {
                let add = if s != 0 { r_off } else { 0 };
                *d = s.wrapping_add(add);
            }
        }
    }
}

#[inline]
fn copy_zero_blocks_i32(dst: &mut [i32], src: &[i32]) {
    debug_assert_eq!(dst.len(), src.len());
    if is_likely_dense_i32(src) {
        dst.copy_from_slice(src);
        return;
    }
    for (d_blk, s_blk) in dst
        .chunks_mut(ZERO_PAGE_BLOCK)
        .zip(src.chunks(ZERO_PAGE_BLOCK))
    {
        let mut or_acc = 0i32;
        for &x in s_blk {
            or_acc |= x;
        }
        if or_acc == 0 {
            continue;
        }
        d_blk.copy_from_slice(s_blk);
    }
}

#[inline]
fn compact_zero_blocks_opt_reg(
    out_chunk: &mut [u32],
    src: &[u32],
    state: &[u8],
    map: &[u32],
    s0: usize,
    s1: usize,
) {
    let mut buf = [0u32; ZERO_PAGE_BLOCK];
    let mut out_base = 0usize;
    let mut bpos = 0usize;
    let mut or_acc = 0u32;
    for r in s0..s1 {
        if state[r] != STATE_DEAD {
            let enc = src[r];
            let val = if enc != 0 {
                let mapped = map[(enc - 1) as usize];
                debug_assert_ne!(mapped, NONE_U32);
                mapped + 1
            } else {
                0
            };
            or_acc |= val;
            buf[bpos] = val;
            bpos += 1;
            if bpos == ZERO_PAGE_BLOCK {
                if or_acc != 0 {
                    out_chunk[out_base..out_base + ZERO_PAGE_BLOCK].copy_from_slice(&buf);
                }
                out_base += ZERO_PAGE_BLOCK;
                bpos = 0;
                or_acc = 0;
            }
        }
    }
    if bpos > 0 && or_acc != 0 {
        out_chunk[out_base..out_base + bpos].copy_from_slice(&buf[..bpos]);
    }
    debug_assert_eq!(out_base + bpos, out_chunk.len());
}

#[inline]
fn compact_zero_blocks_i32(
    out_chunk: &mut [i32],
    src: &[i32],
    state: &[u8],
    s0: usize,
    s1: usize,
) {
    let mut buf = [0i32; ZERO_PAGE_BLOCK];
    let mut out_base = 0usize;
    let mut bpos = 0usize;
    let mut or_acc = 0i32;
    for r in s0..s1 {
        if state[r] != STATE_DEAD {
            let val = src[r];
            or_acc |= val;
            buf[bpos] = val;
            bpos += 1;
            if bpos == ZERO_PAGE_BLOCK {
                if or_acc != 0 {
                    out_chunk[out_base..out_base + ZERO_PAGE_BLOCK].copy_from_slice(&buf);
                }
                out_base += ZERO_PAGE_BLOCK;
                bpos = 0;
                or_acc = 0;
            }
        }
    }
    if bpos > 0 && or_acc != 0 {
        out_chunk[out_base..out_base + bpos].copy_from_slice(&buf[..bpos]);
    }
    debug_assert_eq!(out_base + bpos, out_chunk.len());
}

fn grow_demand_zero_u32(v: &mut Vec<u32>, min_len: usize) {
    if min_len <= v.len() {
        return;
    }
    let old_len = v.len();
    let new_len = if old_len >= 16_384 {
        old_len
            .saturating_add((old_len / 8).max(4096))
            .max(min_len)
    } else {
        old_len.saturating_mul(2).max(min_len).max(64)
    };
    let mut new_v = vec![0u32; new_len];
    copy_zero_blocks_u32(&mut new_v[..old_len], v, 0);
    *v = new_v;
}

fn grow_demand_zero_i32(v: &mut Vec<i32>, min_len: usize) {
    if min_len <= v.len() {
        return;
    }
    let old_len = v.len();
    let new_len = if old_len >= 16_384 {
        old_len
            .saturating_add((old_len / 8).max(4096))
            .max(min_len)
    } else {
        old_len.saturating_mul(2).max(min_len).max(64)
    };
    let mut new_v = vec![0i32; new_len];
    copy_zero_blocks_i32(&mut new_v[..old_len], v);
    *v = new_v;
}

#[inline]
const fn is_real_tree_slot(slot: u32) -> bool {
    TreeSlotWord(slot).is_real()
}

#[inline]
const fn real_tree_slot_index(slot: u32) -> usize {
    TreeSlotWord(slot).real_index()
}

#[inline]
const fn is_paused_tree_slot(slot: u32) -> bool {
    TreeSlotWord(slot).is_paused()
}

#[inline]
const fn is_no_tree_slot(slot: u32) -> bool {
    TreeSlotWord(slot).is_none()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeNodeSlot {
    tree_id: u32,
    parent_my_leaf: u32,
    parent_peer_leaf: u32,
    tree_next: u32,
    tree_prev: u32,
    in_tree_list: u32,
    shrink_gen: u32,
    lca_stamp: u32,
}

const _: () = assert!(std::mem::size_of::<TreeNodeSlot>() == 32);

impl TreeNodeSlot {
    #[inline]
    const fn empty() -> Self {
        Self {
            tree_id: NONE_U32,
            parent_my_leaf: NONE_U32,
            parent_peer_leaf: NONE_U32,
            tree_next: NONE_U32,
            tree_prev: NONE_U32,
            in_tree_list: NONE_U32,
            shrink_gen: 0,
            lca_stamp: 0,
        }
    }
}

const PAUSED_MEMBER_PLUS_BIT: u32 = 1u32 << 31;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PausedTreeMember {
    region_packed: u32,
    tree_parent: u32,
    parent_my_leaf: u32,
    parent_peer_leaf: u32,
}

const _: () = assert!(std::mem::size_of::<PausedTreeMember>() == 16);

impl PausedTreeMember {
    #[inline]
    fn new(
        region: u32,
        was_plus: bool,
        tree_parent: u32,
        parent_my_leaf: u32,
        parent_peer_leaf: u32,
    ) -> Self {
        debug_assert_eq!(region & PAUSED_MEMBER_PLUS_BIT, 0);
        Self {
            region_packed: region | if was_plus { PAUSED_MEMBER_PLUS_BIT } else { 0 },
            tree_parent,
            parent_my_leaf,
            parent_peer_leaf,
        }
    }

    #[inline]
    const fn region(self) -> u32 {
        self.region_packed & !PAUSED_MEMBER_PLUS_BIT
    }

    #[inline]
    const fn was_plus(self) -> bool {
        (self.region_packed & PAUSED_MEMBER_PLUS_BIT) != 0
    }

    #[inline]
    fn set_region(&mut self, region: u32) {
        debug_assert_eq!(region & PAUSED_MEMBER_PLUS_BIT, 0);
        let plus = self.region_packed & PAUSED_MEMBER_PLUS_BIT;
        self.region_packed = region | plus;
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PausedTree {
    root: u32,
    intact: bool,
    blocking_seam_mask: u8,
    members: Vec<PausedTreeMember>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TileStep {
    Interior(u32),
    SeamBarrier,
    NoEdge,
}

#[inline]
const fn opposite_dir(dir: u8) -> u8 {
    match dir {
        DIR_LEFT => DIR_RIGHT,
        DIR_RIGHT => DIR_LEFT,
        DIR_UP => DIR_DOWN,
        _ => DIR_UP,
    }
}

#[inline]
const fn checked_event_time<const UNIT_WEIGHT: bool>(time: i32, dt: i32) -> Result<i32, WarpError> {
    if UNIT_WEIGHT {
        Ok(time + dt)
    } else {
        match time.checked_add(dt) {
            Some(t) => Ok(t),
            None => Err(WarpError::WeightOverflow),
        }
    }
}

#[inline]
pub(crate) const fn pack_edge_event(u: u32, dir: u8) -> u32 {
    debug_assert!(u < MAX_EDGE_EVENT_NODES && dir <= DIR_BOUNDARY);
    (u << 3) | (dir as u32)
}

#[inline]
pub(crate) const fn unpack_edge_event(packed: u32) -> (u32, u8) {
    (packed >> 3, (packed & 7) as u8)
}

#[inline]
const fn pack_shrink_event(r: u32, gen: u32) -> u64 {
    ((r as u64) << 32) | (gen as u64)
}

#[inline]
const fn unpack_shrink_event(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
}

#[allow(clippy::too_many_arguments)]
#[inline]
const fn tile_step_xy<const IS_TORUS: bool>(
    rect: TileRect,
    global_w: u32,
    global_h: u32,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    u_local: u32,
    lx: u32,
    ly: u32,
    dir: u8,
) -> TileStep {
    let tw = rect.width();
    let th = rect.height();
    match dir {
        DIR_LEFT => {
            if lx > 0 {
                TileStep::Interior(u_local - 1)
            } else if rect.x0 > 0 {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_x {
                TileStep::Interior(u_local + tw - 1)
            } else {
                TileStep::SeamBarrier
            }
        }
        DIR_RIGHT => {
            if lx + 1 < tw {
                TileStep::Interior(u_local + 1)
            } else if rect.x1 < global_w {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_x {
                TileStep::Interior(u_local + 1 - tw)
            } else {
                TileStep::SeamBarrier
            }
        }
        DIR_UP => {
            if ly > 0 {
                TileStep::Interior(u_local - tw)
            } else if rect.y0 > 0 {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_y {
                TileStep::Interior(u_local + (th - 1) * tw)
            } else {
                TileStep::SeamBarrier
            }
        }
        _ => {
            if ly + 1 < th {
                TileStep::Interior(u_local + tw)
            } else if rect.y1 < global_h {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_y {
                TileStep::Interior(lx)
            } else {
                TileStep::SeamBarrier
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
const fn global_tile_step_xy<const IS_TORUS: bool>(
    rect: TileRect,
    global_w: u32,
    global_h: u32,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    u_global: u32,
    gx: u32,
    gy: u32,
    dir: u8,
) -> TileStep {
    match dir {
        DIR_LEFT => {
            if gx > rect.x0 {
                TileStep::Interior(u_global - 1)
            } else if rect.x0 > 0 {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_x {
                TileStep::Interior(u_global + global_w - 1)
            } else {
                TileStep::SeamBarrier
            }
        }
        DIR_RIGHT => {
            if gx + 1 < rect.x1 {
                TileStep::Interior(u_global + 1)
            } else if rect.x1 < global_w {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_x {
                TileStep::Interior(u_global + 1 - global_w)
            } else {
                TileStep::SeamBarrier
            }
        }
        DIR_UP => {
            if gy > rect.y0 {
                TileStep::Interior(u_global - global_w)
            } else if rect.y0 > 0 {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_y {
                TileStep::Interior(u_global + (global_h - 1) * global_w)
            } else {
                TileStep::SeamBarrier
            }
        }
        _ => {
            if gy + 1 < rect.y1 {
                TileStep::Interior(u_global + global_w)
            } else if rect.y1 < global_h {
                TileStep::SeamBarrier
            } else if !IS_TORUS {
                TileStep::NoEdge
            } else if allow_wrap_y {
                TileStep::Interior(gx)
            } else {
                TileStep::SeamBarrier
            }
        }
    }
}

#[inline]
const fn is_global_perimeter_xy(global_w: u32, global_h: u32, gx: u32, gy: u32) -> bool {
    gx == 0 || gx + 1 == global_w || gy == 0 || gy + 1 == global_h
}

#[inline]
fn global_dir_weight_2x_xy<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    gx: u32,
    gy: u32,
    dir: u8,
    edge_weights: Option<&GridEdgeWeights>,
) -> i32 {
    if UNIT_WEIGHT || dir == DIR_BOUNDARY {
        return 2;
    }
    grid.dir_weight_2x_xy::<IS_TORUS, false>(gx, gy, dir, edge_weights)
}

#[inline]
fn global_seam_cap_2x_xy<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    gx: u32,
    gy: u32,
    dir: u8,
    edge_weights: Option<&GridEdgeWeights>,
) -> i32 {
    if UNIT_WEIGHT {
        return 1;
    }
    let w_2x = global_dir_weight_2x_xy::<IS_TORUS, false>(grid, gx, gy, dir, edge_weights);
    (w_2x >> 1) & !1
}

#[inline]
pub(crate) fn seam_cap_2x<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    rect: TileRect,
    u_local: u32,
    dir: u8,
    edge_weights: Option<&GridEdgeWeights>,
) -> i32 {
    if UNIT_WEIGHT {
        return 1;
    }
    let tw = rect.width();
    let lx = u_local % tw;
    let ly = u_local / tw;
    global_seam_cap_2x_xy::<IS_TORUS, false>(grid, rect.x0 + lx, rect.y0 + ly, dir, edge_weights)
}

pub(crate) struct TileArena {
    pub(crate) rect: TileRect,
    pub(crate) tw_div: MagicDiv,
    pub(crate) num_nodes: usize,
    pub(crate) num_defects: u32,
    pub(crate) owned_count: u32,
    pub(crate) owner: Vec<u32>,
    pub(crate) source_leaf: Vec<u32>,
    pub(crate) vert_next: Vec<u32>,
    pub(crate) frozen_excess: Vec<i32>,
    pub(crate) leaf_node: Vec<u32>,
    pub(crate) parent_blossom: Vec<u32>,
    pub(crate) uf_parent: Vec<u32>,
    pub(crate) uf_offset: Vec<i32>,
    pub(crate) state: Vec<u8>,
    pub(crate) radius_offset: Vec<i32>,
    pub(crate) radius_offset_wide: Vec<i64>,
    pub(crate) owned_head: Vec<u32>,
    pub(crate) match_region: Vec<u32>,
    pub(crate) tree_slot: Vec<u32>,
    pub(crate) tree_slots: Vec<TreeNodeSlot>,
    pub(crate) free_tree_slots: Vec<u32>,
    pub(crate) shrink_gen_counter: u32,
    pub(crate) lca_epoch: u32,
    pub(crate) compact_blossom_meta: Vec<CompactBlossomMeta>,
    pub(crate) blossom_children_pool: Vec<u32>,
    pub(crate) blossom_edges_pool: Vec<(u32, u32)>,
    pub(crate) free_blossom_ids: Vec<u32>,
    pub(crate) live_blossoms: usize,
    pub(crate) live_pool_entries: usize,
    pub(crate) unreclaimed_dead_blossoms: u32,
    pub(crate) unreclaimed_dead_pool_entries: usize,
    pub(crate) gc_runs: u32,
    pub(crate) tree_root_region: Vec<u32>,
    pub(crate) tree_head: Vec<u32>,
    pub(crate) active_tree_ids: Vec<u32>,
    pub(crate) paused_trees: Vec<PausedTree>,
    pub(crate) dfs_stack: Vec<u32>,
    pub(crate) uf_stack: Vec<(u32, i32)>,
    pub(crate) path_a: Vec<u32>,
    pub(crate) path_b: Vec<u32>,
    pub(crate) new_children: Vec<u32>,
    pub(crate) new_edges: Vec<(u32, u32)>,
    pub(crate) requeue_regions: Vec<u32>,
    pub(crate) rebase_stack: Vec<(u32, u32)>,
    pub(crate) peak_tree_slots: u32,
    pub(crate) edge_queue: CircularBucketQueue<u32>,
    pub(crate) shrink_queue: CircularBucketQueue<u64>,
    pub(crate) seam_queue: CircularBucketQueue<u32>,
    pub(crate) stats: SolveStats,
}

impl TileArena {
    #[cfg(test)]
    pub(crate) fn new(rect: TileRect, bucket_radix: usize, defect_cap: usize) -> Self {
        Self::new_for_mode(rect, bucket_radix, defect_cap, false)
    }

    pub(crate) fn new_for_mode(
        rect: TileRect,
        bucket_radix: usize,
        defect_cap: usize,
        unit_weight: bool,
    ) -> Self {
        let num_nodes = rect.num_nodes() as usize;
        let reg_cap = defect_cap.saturating_add(defect_cap / 8);
        let q_radix = bucket_radix.max(256);
        let edge_radix = if unit_weight { 4 } else { q_radix };
        Self {
            rect,
            tw_div: MagicDiv::new(rect.width()),
            num_nodes,
            num_defects: 0,
            owned_count: 0,
            owner: vec![NONE_U32; num_nodes],
            source_leaf: vec![NONE_U32; num_nodes],
            vert_next: vec![NONE_U32; num_nodes],
            frozen_excess: vec![0; num_nodes],
            leaf_node: Vec::with_capacity(reg_cap),
            parent_blossom: vec![0u32; reg_cap],
            uf_parent: vec![0u32; reg_cap],
            uf_offset: vec![0i32; reg_cap],
            state: Vec::with_capacity(reg_cap),
            radius_offset: Vec::with_capacity(reg_cap),
            radius_offset_wide: Vec::new(),
            owned_head: Vec::with_capacity(reg_cap),
            match_region: Vec::with_capacity(reg_cap),
            tree_slot: vec![NO_TREE_SLOT; reg_cap],
            tree_slots: Vec::new(),
            free_tree_slots: Vec::new(),
            shrink_gen_counter: 0,
            lca_epoch: 0,
            compact_blossom_meta: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            free_blossom_ids: Vec::new(),
            live_blossoms: 0,
            live_pool_entries: 0,
            unreclaimed_dead_blossoms: 0,
            unreclaimed_dead_pool_entries: 0,
            gc_runs: 0,
            tree_root_region: Vec::new(),
            tree_head: Vec::new(),
            active_tree_ids: Vec::new(),
            paused_trees: Vec::new(),
            dfs_stack: Vec::new(),
            uf_stack: Vec::new(),
            path_a: Vec::new(),
            path_b: Vec::new(),
            new_children: Vec::new(),
            new_edges: Vec::new(),
            requeue_regions: Vec::new(),
            rebase_stack: Vec::new(),
            peak_tree_slots: 0,
            edge_queue: CircularBucketQueue::new(edge_radix),
            shrink_queue: CircularBucketQueue::new(q_radix),
            seam_queue: CircularBucketQueue::new(edge_radix),
            stats: SolveStats::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_shared(rect: TileRect, bucket_radix: usize, defect_cap: usize) -> Self {
        Self::new_shared_for_mode(rect, bucket_radix, defect_cap, true)
    }

    pub(crate) fn new_shared_for_mode(
        rect: TileRect,
        bucket_radix: usize,
        defect_cap: usize,
        unit_weight: bool,
    ) -> Self {
        let num_nodes = rect.num_nodes() as usize;
        let reg_cap = defect_cap.saturating_add(defect_cap / 8);
        let q_radix = bucket_radix.max(256);
        let edge_radix = if unit_weight { 4 } else { q_radix };
        Self {
            rect,
            tw_div: MagicDiv::new(rect.width()),
            num_nodes,
            num_defects: 0,
            owned_count: 0,
            owner: Vec::new(),
            source_leaf: Vec::new(),
            vert_next: Vec::new(),
            frozen_excess: Vec::new(),
            leaf_node: Vec::with_capacity(reg_cap),
            parent_blossom: vec![0u32; reg_cap],
            uf_parent: vec![0u32; reg_cap],
            uf_offset: vec![0i32; reg_cap],
            state: Vec::with_capacity(reg_cap),
            radius_offset: Vec::with_capacity(reg_cap),
            radius_offset_wide: Vec::new(),
            owned_head: Vec::with_capacity(reg_cap),
            match_region: Vec::with_capacity(reg_cap),
            tree_slot: vec![NO_TREE_SLOT; reg_cap],
            tree_slots: Vec::new(),
            free_tree_slots: Vec::new(),
            shrink_gen_counter: 0,
            lca_epoch: 0,
            compact_blossom_meta: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            free_blossom_ids: Vec::new(),
            live_blossoms: 0,
            live_pool_entries: 0,
            unreclaimed_dead_blossoms: 0,
            unreclaimed_dead_pool_entries: 0,
            gc_runs: 0,
            tree_root_region: Vec::new(),
            tree_head: Vec::new(),
            active_tree_ids: Vec::new(),
            paused_trees: Vec::new(),
            dfs_stack: Vec::new(),
            uf_stack: Vec::new(),
            path_a: Vec::new(),
            path_b: Vec::new(),
            new_children: Vec::new(),
            new_edges: Vec::new(),
            requeue_regions: Vec::new(),
            rebase_stack: Vec::new(),
            peak_tree_slots: 0,
            edge_queue: CircularBucketQueue::new(edge_radix),
            shrink_queue: CircularBucketQueue::new(q_radix),
            seam_queue: CircularBucketQueue::new(edge_radix),
            stats: SolveStats::default(),
        }
    }

    #[inline]
    pub(crate) fn is_blossom(&self, r: u32) -> bool {
        LeafWord(self.leaf_node[r as usize]).is_blossom()
    }

    #[inline]
    pub(crate) fn blossom_span_of(&self, r: u32) -> (u32, u32) {
        let meta = self.compact_blossom_meta[LeafWord(self.leaf_node[r as usize]).blossom_meta_index()];
        (meta.start, meta.len)
    }

    #[inline]
    pub(crate) fn match_my_leaf_of(&self, r: u32) -> u32 {
        let w = LeafWord(self.leaf_node[r as usize]);
        if !w.is_blossom() {
            r
        } else {
            self.compact_blossom_meta[w.blossom_meta_index()].match_my_leaf
        }
    }

    #[inline]
    pub(crate) fn set_match_my_leaf(&mut self, r: u32, leaf: u32) {
        let w = LeafWord(self.leaf_node[r as usize]);
        if !w.is_blossom() {
            debug_assert!(leaf == r || leaf == NONE_U32);
        } else {
            self.compact_blossom_meta[w.blossom_meta_index()].match_my_leaf = leaf;
        }
    }

    #[inline]
    pub(crate) fn match_peer_leaf_of(&self, r: u32) -> u32 {
        let m = self.match_region[r as usize];
        if m == NONE_U32 || m == BOUNDARY_SENTINEL {
            NONE_U32
        } else {
            self.match_my_leaf_of(m)
        }
    }

    #[inline]
    pub(crate) fn defect_region_at(&self, v: u32) -> u32 {
        let own = self.owner[v as usize];
        if own != NONE_U32 && self.leaf_node[own as usize] == v {
            own
        } else {
            NONE_U32
        }
    }

    #[inline]
    pub(crate) fn parent_blossom_of(&self, r: u32) -> u32 {
        decode_opt_region(self.parent_blossom[r as usize])
    }

    #[inline]
    pub(crate) fn set_parent_blossom(&mut self, r: u32, p: u32) {
        let enc = encode_opt_region(p);
        let slot = &mut self.parent_blossom[r as usize];
        if *slot != enc {
            *slot = enc;
        }
    }

    #[inline]
    pub(crate) fn set_uf_parent(&mut self, r: u32, p: u32) {
        let enc = encode_opt_region(p);
        let slot = &mut self.uf_parent[r as usize];
        if *slot != enc {
            *slot = enc;
        }
    }

    #[inline]
    pub(crate) fn set_uf_offset(&mut self, r: u32, off: i32) {
        let slot = &mut self.uf_offset[r as usize];
        if *slot != off {
            *slot = off;
        }
    }

    #[inline]
    pub(crate) fn set_tree_slot(&mut self, r: u32, val: u32) {
        let slot = &mut self.tree_slot[r as usize];
        if *slot != val {
            *slot = val;
        }
    }

    #[inline]
    pub(crate) fn ensure_tree_slot_len(&mut self) {
        let n = self.state.len();
        if self.tree_slot.len() < n {
            if self.tree_slot.is_empty() {
                let target = self.state.capacity().max(n);
                self.tree_slot = vec![NO_TREE_SLOT; target];
            } else {
                grow_demand_zero_u32(&mut self.tree_slot, n);
            }
        }
    }

    #[inline]
    fn ensure_tree_slot(&mut self, r: u32) -> usize {
        let ri = r as usize;
        let cur = self.tree_slot[ri];
        if is_real_tree_slot(cur) {
            return real_tree_slot_index(cur);
        }
        if is_paused_tree_slot(cur) {
            let pidx = (cur & !PAUSED_TAG) as usize;
            if pidx < self.paused_trees.len() {
                self.paused_trees[pidx].intact = false;
                self.paused_trees[pidx].blocking_seam_mask = SEAM_ALL;
            }
        }
        let idx = if let Some(free_idx) = self.free_tree_slots.pop() {
            self.tree_slots[free_idx as usize] = TreeNodeSlot::empty();
            free_idx
        } else {
            ensure_bounded_push_cap(&mut self.tree_slots, 1);
            let new_idx = self.tree_slots.len() as u32;
            self.tree_slots.push(TreeNodeSlot::empty());
            self.peak_tree_slots = self.peak_tree_slots.max(self.tree_slots.len() as u32);
            new_idx
        };
        debug_assert!(idx + 1 < PAUSED_TAG);
        self.tree_slot[ri] = idx + 1;
        idx as usize
    }

    #[inline]
    fn is_singleton_tree(&self, r: u32) -> bool {
        self.tree_slot[r as usize] == SINGLETON_TREE_TAG
    }

    #[inline]
    fn same_active_tree(&self, r1: u32, r2: u32) -> bool {
        debug_assert_ne!(r1, r2);
        let s1 = self.tree_slot[r1 as usize];
        let s2 = self.tree_slot[r2 as usize];
        is_real_tree_slot(s1)
            && is_real_tree_slot(s2)
            && self.tree_slots[real_tree_slot_index(s1)].tree_id
                == self.tree_slots[real_tree_slot_index(s2)].tree_id
    }

    #[inline]
    fn ensure_real_tree_for_plus(&mut self, r: u32) -> u32 {
        let slot = self.tree_slot[r as usize];
        if slot == SINGLETON_TREE_TAG {
            debug_assert_eq!(self.state[r as usize], STATE_PLUS);
            debug_assert_eq!(self.match_region[r as usize], NONE_U32);
            debug_assert_eq!(self.parent_blossom[r as usize], 0);
            let tid = self.register_tree(r);
            self.tree_slot[r as usize] = NO_TREE_SLOT;
            self.add_to_tree_list(tid, r);
            tid
        } else {
            self.tree_slots[real_tree_slot_index(slot)].tree_id
        }
    }

    #[inline]
    fn release_tree_slot(&mut self, r: u32, new_tag: u32) {
        let ri = r as usize;
        let cur = self.tree_slot[ri];
        if is_real_tree_slot(cur) {
            self.free_tree_slots.push(cur - 1);
        }
        if cur != new_tag {
            self.tree_slot[ri] = new_tag;
        }
    }

    #[inline]
    fn tree_id_of(&self, r: u32) -> u32 {
        let slot = self.tree_slot[r as usize];
        self.tree_slots[real_tree_slot_index(slot)].tree_id
    }

    #[inline]
    fn parent_my_leaf_of(&self, r: u32) -> u32 {
        let slot = self.tree_slot[r as usize];
        self.tree_slots[real_tree_slot_index(slot)].parent_my_leaf
    }

    #[inline]
    fn parent_peer_leaf_of(&self, r: u32) -> u32 {
        let slot = self.tree_slot[r as usize];
        self.tree_slots[real_tree_slot_index(slot)].parent_peer_leaf
    }

    #[inline]
    fn next_shrink_gen(&mut self) -> u32 {
        self.shrink_gen_counter = self.shrink_gen_counter.wrapping_add(1);
        if self.shrink_gen_counter == 0 {
            self.shrink_gen_counter = 1;
        }
        self.shrink_gen_counter
    }

    #[inline]
    pub(crate) fn push_region(
        &mut self,
        leaf: u32,
        init_state: u8,
        init_radius_offset: i32,
        init_owned_head: u32,
        init_tree_id: u32,
    ) -> u32 {
        let id = self.state.len() as u32;
        let need = (id as usize) + 1;
        ensure_bounded_push_cap(&mut self.leaf_node, 1);
        ensure_bounded_push_cap(&mut self.state, 1);
        ensure_bounded_push_cap(&mut self.radius_offset, 1);
        ensure_bounded_push_cap(&mut self.owned_head, 1);
        ensure_bounded_push_cap(&mut self.match_region, 1);
        self.leaf_node.push(leaf);
        self.state.push(init_state);
        self.radius_offset.push(init_radius_offset);
        if !self.radius_offset_wide.is_empty() {
            ensure_bounded_push_cap(&mut self.radius_offset_wide, 1);
            self.radius_offset_wide.push(i64::from(init_radius_offset));
        }
        self.owned_head.push(init_owned_head);
        self.match_region.push(NONE_U32);
        if need > self.parent_blossom.len() {
            grow_demand_zero_u32(&mut self.parent_blossom, need);
        }
        if need > self.uf_parent.len() {
            grow_demand_zero_u32(&mut self.uf_parent, need);
        }
        if need > self.uf_offset.len() {
            grow_demand_zero_i32(&mut self.uf_offset, need);
        }
        if !self.tree_slot.is_empty() && need > self.tree_slot.len() {
            grow_demand_zero_u32(&mut self.tree_slot, need);
        } else if self.tree_slot.is_empty() && init_tree_id != NONE_U32 {
            self.ensure_tree_slot_len();
        }
        debug_assert_eq!(self.parent_blossom[id as usize], 0);
        debug_assert_eq!(self.uf_parent[id as usize], 0);
        debug_assert_eq!(self.uf_offset[id as usize], 0);
        if !self.tree_slot.is_empty() {
            debug_assert_eq!(self.tree_slot[id as usize], NO_TREE_SLOT);
        }
        if init_tree_id != NONE_U32 {
            let slot = self.ensure_tree_slot(id);
            self.tree_slots[slot].tree_id = init_tree_id;
        }
        id
    }

    #[inline]
    fn alloc_blossom_region(
        &mut self,
        leaf: u32,
        init_state: u8,
        init_radius_offset: i32,
        init_tree_id: u32,
    ) -> u32 {
        if let Some(id) = self.free_blossom_ids.pop() {
            self.ensure_tree_slot_len();
            let i = id as usize;
            debug_assert_eq!(self.state[i], STATE_DEAD);
            debug_assert_eq!(self.owned_head[i], NONE_U32);
            debug_assert!(is_no_tree_slot(self.tree_slot[i]));
            self.leaf_node[i] = leaf;
            self.set_parent_blossom(id, NONE_U32);
            self.set_uf_parent(id, NONE_U32);
            self.set_uf_offset(id, 0);
            self.state[i] = init_state;
            self.radius_offset[i] = init_radius_offset;
            if !self.radius_offset_wide.is_empty() {
                self.radius_offset_wide[i] = i64::from(init_radius_offset);
            }
            self.owned_head[i] = NONE_U32;
            self.match_region[i] = NONE_U32;
            self.set_tree_slot(id, NO_TREE_SLOT);
            if init_tree_id != NONE_U32 {
                let slot = self.ensure_tree_slot(id);
                self.tree_slots[slot].tree_id = init_tree_id;
            }
            id
        } else {
            self.push_region(leaf, init_state, init_radius_offset, NONE_U32, init_tree_id)
        }
    }

    #[inline]
    pub(crate) fn reserve_trees(&mut self, extra: usize) {
        if extra > 0 {
            self.tree_root_region.reserve_exact(extra);
            self.tree_head.reserve_exact(extra);
            self.active_tree_ids.reserve_exact(extra);
        }
    }

    #[inline]
    pub(crate) fn register_tree(&mut self, root: u32) -> u32 {
        let tid = self.tree_root_region.len() as u32;
        self.tree_root_region.push(root);
        self.tree_head.push(NONE_U32);
        self.active_tree_ids.push(tid);
        tid
    }

    pub(crate) fn release_ephemeral_buffers(&mut self) {
        self.peak_tree_slots = self.peak_tree_slots.max(self.tree_slots.len() as u32);
        self.tree_slots = Vec::new();
        self.free_tree_slots = Vec::new();
        self.free_blossom_ids = Vec::new();
        self.tree_root_region = Vec::new();
        self.tree_head = Vec::new();
        self.active_tree_ids = Vec::new();
        self.dfs_stack = Vec::new();
        self.uf_stack = Vec::new();
        self.path_a = Vec::new();
        self.path_b = Vec::new();
        self.new_children = Vec::new();
        self.new_edges = Vec::new();
        self.requeue_regions = Vec::new();
        self.rebase_stack = Vec::new();
        if self.edge_queue.needs_release() {
            self.edge_queue.clear_and_release();
        }
        if self.shrink_queue.needs_release() {
            self.shrink_queue.clear_and_release();
        }
        if self.seam_queue.needs_release() {
            self.seam_queue.clear_and_release();
        }
    }

    pub(crate) fn release_solver_only_buffers(&mut self, keep_owned_head: bool) {
        self.release_ephemeral_buffers();
        self.uf_parent = Vec::new();
        self.uf_offset = Vec::new();
        self.tree_slot = Vec::new();
        self.paused_trees = Vec::new();
        if !keep_owned_head {
            self.owned_head = Vec::new();
        }
    }

    #[inline]
    fn should_gc_dead_blossoms(&self) -> bool {
        let reg_threshold = (self.state.len() / 8).max(2_048);
        let pool_floor = reg_threshold.saturating_mul(4).max(16_384);
        let pool_trigger = self.unreclaimed_dead_pool_entries >= pool_floor
            && self.unreclaimed_dead_pool_entries.saturating_mul(2)
                >= self.blossom_children_pool.len();
        (self.unreclaimed_dead_blossoms as usize) >= reg_threshold || pool_trigger
    }

    fn count_dead_regions(&self) -> usize {
        self.state.iter().filter(|&&s| s == STATE_DEAD).count()
    }

    fn repair_dead_uf_parents<const UNIT_WEIGHT: bool>(&mut self) -> Result<(), WarpError> {
        let n_reg = self.state.len();
        for r in 0..n_reg {
            if self.state[r] != STATE_DEAD {
                let p_enc = self.uf_parent[r];
                if p_enc != 0 {
                    let p = (p_enc - 1) as usize;
                    if self.state[p] == STATE_DEAD || self.uf_parent[p] != 0 {
                        let _ = self.find_top_and_offset_mode::<UNIT_WEIGHT>(r as u32)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn gc_dead_blossoms_mode<const UNIT_WEIGHT: bool>(
        &mut self,
    ) -> Result<(), WarpError> {
        let n_reg = self.state.len();
        if n_reg == 0 {
            self.unreclaimed_dead_blossoms = 0;
            self.unreclaimed_dead_pool_entries = 0;
            return Ok(());
        }

        self.ensure_tree_slot_len();

        let mut write_tid = 0usize;
        for read_tid in 0..self.active_tree_ids.len() {
            let tid = self.active_tree_ids[read_tid];
            let ti = tid as usize;
            if self.tree_head[ti] == NONE_U32 {
                continue;
            }
            let mut prev_reg = NONE_U32;
            let mut prev_slot = NONE_U32;
            let mut cur = self.tree_head[ti];
            while cur != NONE_U32 {
                let ci = cur as usize;
                let slot = self.tree_slot[ci];
                if !is_real_tree_slot(slot)
                    || self.tree_slots[real_tree_slot_index(slot)].in_tree_list != tid
                {
                    if prev_slot == NONE_U32 {
                        self.tree_head[ti] = NONE_U32;
                    } else {
                        self.tree_slots[prev_slot as usize].tree_next = NONE_U32;
                    }
                    break;
                }
                let si = real_tree_slot_index(slot);
                let next = self.tree_slots[si].tree_next;
                if self.state[ci] == STATE_DEAD {
                    if prev_slot == NONE_U32 {
                        self.tree_head[ti] = next;
                    } else {
                        self.tree_slots[prev_slot as usize].tree_next = next;
                    }
                    if next != NONE_U32 {
                        let n_slot = self.tree_slot[next as usize];
                        if is_real_tree_slot(n_slot)
                            && self.tree_slots[real_tree_slot_index(n_slot)].in_tree_list == tid
                        {
                            self.tree_slots[real_tree_slot_index(n_slot)].tree_prev = prev_reg;
                        }
                    }
                    self.release_tree_slot(cur, NO_TREE_SLOT);
                } else {
                    prev_reg = cur;
                    prev_slot = si as u32;
                }
                cur = next;
            }
            if self.tree_head[ti] != NONE_U32 {
                self.active_tree_ids[write_tid] = tid;
                write_tid += 1;
            }
        }
        self.active_tree_ids.truncate(write_tid);

        for (pidx, pt) in self.paused_trees.iter_mut().enumerate() {
            if pt.root == NONE_U32 {
                continue;
            }
            let ri = pt.root as usize;
            let root_invalid = self.state[ri] == STATE_DEAD
                || self.match_region[ri] != NONE_U32
                || self.parent_blossom[ri] != 0;
            let expected_tag = PAUSED_TAG | (pidx as u32);
            if root_invalid {
                if ri < self.tree_slot.len() && self.tree_slot[ri] == expected_tag {
                    self.tree_slot[ri] = NO_TREE_SLOT;
                }
                for m in pt.members.drain(..) {
                    let mi = m.region() as usize;
                    if mi < self.tree_slot.len() && self.tree_slot[mi] == expected_tag {
                        self.tree_slot[mi] = NO_TREE_SLOT;
                    }
                }
                pt.root = NONE_U32;
                pt.intact = false;
                pt.blocking_seam_mask = SEAM_ALL;
            } else if !pt.members.is_empty() {
                let members_ok = pt.intact
                    && pt.members.iter().all(|m| {
                        let mi = m.region() as usize;
                        self.state[mi] == STATE_FROZEN
                            && self.parent_blossom[mi] == 0
                            && (m.tree_parent == NONE_U32
                                || self.state[m.tree_parent as usize] != STATE_DEAD)
                    });
                if !members_ok {
                    pt.intact = false;
                    pt.blocking_seam_mask = SEAM_ALL;
                    for m in pt.members.drain(..) {
                        let mi = m.region() as usize;
                        if mi < self.tree_slot.len() && self.tree_slot[mi] == expected_tag {
                            self.tree_slot[mi] = NO_TREE_SLOT;
                        }
                    }
                }
            } else if pt.blocking_seam_mask != SEAM_ALL
                && (ri >= self.tree_slot.len() || self.tree_slot[ri] != expected_tag)
            {
                pt.blocking_seam_mask = SEAM_ALL;
            }
        }

        self.repair_dead_uf_parents::<UNIT_WEIGHT>()?;

        let live_blossoms = self.live_blossoms;
        let live_pool_len = self.live_pool_entries;
        let pool_headroom = (live_pool_len / 8).max(1024);
        let span_headroom = (live_blossoms / 8).max(256);
        let mut live_spans: Vec<(u32, u32)> = Vec::with_capacity(live_blossoms);

        self.free_blossom_ids.clear();
        for r in 0..n_reg {
            if self.state[r] == STATE_DEAD {
                debug_assert_eq!(self.owned_head[r], NONE_U32);
                if is_real_tree_slot(self.tree_slot[r]) {
                    self.unlink_from_tree_list(r as u32);
                    self.release_tree_slot(r as u32, NO_TREE_SLOT);
                } else {
                    self.set_tree_slot(r as u32, NO_TREE_SLOT);
                }
                self.leaf_node[r] = NONE_U32;
                self.set_parent_blossom(r as u32, NONE_U32);
                self.set_uf_parent(r as u32, NONE_U32);
                self.set_uf_offset(r as u32, 0);
                self.radius_offset[r] = 0;
                if !self.radius_offset_wide.is_empty() {
                    self.radius_offset_wide[r] = 0;
                }
                self.match_region[r] = NONE_U32;
                self.free_blossom_ids.push(r as u32);
            } else if self.is_blossom(r as u32) {
                let old_meta = self.compact_blossom_meta[(self.leaf_node[r] & !BLOSSOM_TAG) as usize];
                live_spans.push((old_meta.start, r as u32));
            }
        }
        debug_assert_eq!(live_spans.len(), live_blossoms);
        self.free_blossom_ids.reverse();

        live_spans.sort_unstable_by_key(|&(start, _)| start);
        let mut new_meta = Vec::with_capacity(live_blossoms + span_headroom);
        let mut write_pos = 0usize;
        for (old_start, r) in live_spans {
            let ri = r as usize;
            let old_meta = self.compact_blossom_meta[(self.leaf_node[ri] & !BLOSSOM_TAG) as usize];
            let src = old_start as usize;
            let l = old_meta.len as usize;
            debug_assert!(src >= write_pos);
            if src != write_pos {
                self.blossom_children_pool
                    .copy_within(src..src + l, write_pos);
                self.blossom_edges_pool
                    .copy_within(src..src + l, write_pos);
            }
            let new_meta_idx = new_meta.len() as u32;
            new_meta.push(CompactBlossomMeta {
                start: write_pos as u32,
                len: old_meta.len,
                match_my_leaf: old_meta.match_my_leaf,
            });
            self.leaf_node[ri] = BLOSSOM_TAG | new_meta_idx;
            write_pos += l;
        }
        debug_assert_eq!(write_pos, live_pool_len);
        debug_assert_eq!(new_meta.len(), live_blossoms);

        self.blossom_children_pool.truncate(live_pool_len);
        self.blossom_edges_pool.truncate(live_pool_len);
        let target_pool_cap = live_pool_len + pool_headroom;
        if self.blossom_children_pool.capacity()
            > target_pool_cap.saturating_add(target_pool_cap / 4)
        {
            self.blossom_children_pool.shrink_to(target_pool_cap);
        }
        if self.blossom_edges_pool.capacity() > target_pool_cap.saturating_add(target_pool_cap / 4)
        {
            self.blossom_edges_pool.shrink_to(target_pool_cap);
        }
        self.compact_blossom_meta = new_meta;

        self.unreclaimed_dead_blossoms = 0;
        self.unreclaimed_dead_pool_entries = 0;
        self.gc_runs += 1;
        Ok(())
    }

    #[inline]
    pub(crate) fn radius_offset_of(&self, r: usize) -> i64 {
        if self.radius_offset_wide.is_empty() {
            i64::from(self.radius_offset[r])
        } else {
            self.radius_offset_wide[r]
        }
    }

    #[inline]
    fn materialize_radius_wide(&mut self) {
        if self.radius_offset_wide.is_empty() {
            self.radius_offset_wide = self.radius_offset.iter().map(|&v| i64::from(v)).collect();
        }
    }

    #[inline]
    fn set_radius_offset_i64(&mut self, r: usize, val: i64) {
        if !self.radius_offset_wide.is_empty() {
            if r >= self.radius_offset_wide.len() {
                self.radius_offset_wide.resize(self.radius_offset.len(), 0);
            }
            self.radius_offset_wide[r] = val;
            if let Ok(v32) = i32::try_from(val) {
                self.radius_offset[r] = v32;
            }
        } else if let Ok(v32) = i32::try_from(val) {
            self.radius_offset[r] = v32;
        } else {
            self.materialize_radius_wide();
            if r >= self.radius_offset_wide.len() {
                self.radius_offset_wide.resize(self.radius_offset.len(), 0);
            }
            self.radius_offset_wide[r] = val;
        }
    }

    #[inline]
    fn current_radius_i64(&self, r: u32, time: i32) -> Result<i64, WarpError> {
        let ri = r as usize;
        let off = self.radius_offset_of(ri);
        let t = i64::from(time);
        match self.state[ri] {
            STATE_PLUS => off.checked_add(t).ok_or(WarpError::WeightOverflow),
            STATE_MINUS => off.checked_sub(t).ok_or(WarpError::WeightOverflow),
            _ => Ok(off),
        }
    }

    pub(crate) fn finalize_radius_offsets(&mut self) -> Result<(), WarpError> {
        if !self.radius_offset_wide.is_empty() {
            for r in 0..self.state.len() {
                if self.state[r] == STATE_DEAD {
                    self.radius_offset[r] = 0;
                } else {
                    self.radius_offset[r] = i32::try_from(self.radius_offset_wide[r])
                        .map_err(|_| WarpError::WeightOverflow)?;
                }
            }
            self.radius_offset_wide.clear();
            self.radius_offset_wide.shrink_to_fit();
        }
        Ok(())
    }

    #[inline]
    fn current_radius(&self, r: u32, time: i32) -> i32 {
        let ri = r as usize;
        match self.state[ri] {
            STATE_PLUS => self.radius_offset[ri] + time,
            STATE_MINUS => self.radius_offset[ri] - time,
            _ => self.radius_offset[ri],
        }
    }

    #[inline]
    fn current_radius_mode<const UNIT_WEIGHT: bool>(
        &self,
        r: u32,
        time: i32,
    ) -> Result<i32, WarpError> {
        if UNIT_WEIGHT {
            return Ok(self.current_radius(r, time));
        }
        let rad = self.current_radius_i64(r, time)?;
        i32::try_from(rad).map_err(|_| WarpError::WeightOverflow)
    }

    #[cfg(test)]
    #[inline]
    fn find_top_and_offset(&mut self, r: u32) -> (u32, i32) {
        match self.find_top_and_offset_mode::<true>(r) {
            Ok(v) => v,
            Err(_) => unreachable!(),
        }
    }

    #[inline]
    fn find_top_and_offset_mode<const UNIT_WEIGHT: bool>(
        &mut self,
        r: u32,
    ) -> Result<(u32, i32), WarpError> {
        let ri = r as usize;
        let p_enc = self.uf_parent[ri];
        if p_enc == 0 {
            return Ok((r, 0));
        }
        let p = p_enc - 1;
        if self.state[p as usize] != STATE_DEAD && self.uf_parent[p as usize] == 0 {
            return Ok((p, self.uf_offset[ri]));
        }
        self.find_top_and_offset_slow_mode::<UNIT_WEIGHT>(r)
    }

    fn find_top_and_offset_slow_mode<const UNIT_WEIGHT: bool>(
        &mut self,
        start_r: u32,
    ) -> Result<(u32, i32), WarpError> {
        self.uf_stack.clear();
        let mut cur = start_r;
        let (top, mut acc) = loop {
            let ci = cur as usize;
            let p_enc = self.uf_parent[ci];
            if p_enc == 0 {
                break (cur, 0i32);
            }
            let p = p_enc - 1;
            if self.state[p as usize] != STATE_DEAD {
                self.uf_stack.push((cur, self.uf_offset[ci]));
                cur = p;
            } else {
                let pb_enc = self.parent_blossom[ci];
                if pb_enc == 0 {
                    self.uf_parent[ci] = 0;
                    if self.uf_offset[ci] != 0 {
                        self.uf_offset[ci] = 0;
                    }
                    break (cur, 0i32);
                }
                let pb = pb_enc - 1;
                let r_cur = if UNIT_WEIGHT {
                    self.radius_offset[ci]
                } else {
                    i32::try_from(self.radius_offset_of(ci))
                        .map_err(|_| WarpError::WeightOverflow)?
                };
                self.uf_parent[ci] = pb_enc;
                self.uf_offset[ci] = r_cur;
                self.uf_stack.push((cur, r_cur));
                cur = pb;
            }
        };
        let top_enc = top + 1;
        while let Some((node, edge_off)) = self.uf_stack.pop() {
            acc = if UNIT_WEIGHT {
                acc + edge_off
            } else {
                acc.checked_add(edge_off).ok_or(WarpError::WeightOverflow)?
            };
            let ni = node as usize;
            self.uf_parent[ni] = top_enc;
            self.uf_offset[ni] = acc;
        }
        Ok((top, acc))
    }

    #[inline]
    pub(crate) fn vertex_top_and_excess_with<S: NodeBacking>(
        &mut self,
        backing: &S,
        v: u32,
        time: i32,
    ) -> (u32, i32) {
        let own = backing.owner(self, v);
        if own == NONE_U32 {
            return (NONE_U32, 0);
        }
        let (top, off) = match self.find_top_and_offset_mode::<true>(own) {
            Ok(pair) => pair,
            Err(_) => unreachable!(),
        };
        let ex = backing.frozen_excess(self, v) + off + self.current_radius(top, time);
        (top, ex)
    }

    #[inline]
    fn vertex_top_and_excess_mode<const UNIT_WEIGHT: bool, S: NodeBacking>(
        &mut self,
        backing: &S,
        v: u32,
        time: i32,
    ) -> Result<(u32, i32), WarpError> {
        if UNIT_WEIGHT {
            return Ok(self.vertex_top_and_excess_with(backing, v, time));
        }
        let own = backing.owner(self, v);
        if own == NONE_U32 {
            return Ok((NONE_U32, 0));
        }
        let (top, off) = self.find_top_and_offset_mode::<false>(own)?;
        let cur_r = self.current_radius_i64(top, time)?;
        let ex_i64 = i64::from(backing.frozen_excess(self, v))
            .checked_add(i64::from(off))
            .and_then(|s| s.checked_add(cur_r))
            .ok_or(WarpError::WeightOverflow)?;
        let ex = i32::try_from(ex_i64).map_err(|_| WarpError::WeightOverflow)?;
        Ok((top, ex))
    }

    #[inline]
    fn set_region_state_mode<const UNIT_WEIGHT: bool>(
        &mut self,
        r: u32,
        new_state: u8,
        time: i32,
    ) -> Result<(), WarpError> {
        if UNIT_WEIGHT {
            self.set_region_state(r, new_state, time);
            return Ok(());
        }
        let ri = r as usize;
        let cur_r = self.current_radius_i64(r, time)?;
        let t = i64::from(time);
        let next_off = match new_state {
            STATE_PLUS => cur_r.checked_sub(t).ok_or(WarpError::WeightOverflow)?,
            STATE_MINUS => cur_r.checked_add(t).ok_or(WarpError::WeightOverflow)?,
            _ => cur_r,
        };
        self.state[ri] = new_state;
        self.set_radius_offset_i64(ri, next_off);
        let slot = self.tree_slot[ri];
        if is_real_tree_slot(slot) {
            let gen = self.next_shrink_gen();
            self.tree_slots[real_tree_slot_index(slot)].shrink_gen = gen;
        }
        Ok(())
    }

    #[inline]
    fn set_region_state(&mut self, r: u32, new_state: u8, time: i32) {
        let ri = r as usize;
        let cur_r = self.current_radius(r, time);
        self.state[ri] = new_state;
        self.radius_offset[ri] = match new_state {
            STATE_PLUS => cur_r - time,
            STATE_MINUS => cur_r + time,
            _ => cur_r,
        };
        let slot = self.tree_slot[ri];
        if is_real_tree_slot(slot) {
            let gen = self.next_shrink_gen();
            self.tree_slots[real_tree_slot_index(slot)].shrink_gen = gen;
        }
    }

    #[inline]
    fn unlink_from_tree_list(&mut self, r: u32) {
        let ri = r as usize;
        let slot = self.tree_slot[ri];
        if !is_real_tree_slot(slot) {
            return;
        }
        let si = real_tree_slot_index(slot);
        let old_tid = self.tree_slots[si].in_tree_list;
        if old_tid == NONE_U32 {
            return;
        }
        let prev = self.tree_slots[si].tree_prev;
        let next = self.tree_slots[si].tree_next;
        if prev == NONE_U32 {
            let ti = old_tid as usize;
            if self.tree_head[ti] == r {
                self.tree_head[ti] = next;
            }
        } else {
            let p_slot = self.tree_slot[prev as usize];
            if is_real_tree_slot(p_slot)
                && self.tree_slots[real_tree_slot_index(p_slot)].in_tree_list == old_tid
            {
                self.tree_slots[real_tree_slot_index(p_slot)].tree_next = next;
            }
        }
        if next != NONE_U32 {
            let n_slot = self.tree_slot[next as usize];
            if is_real_tree_slot(n_slot)
                && self.tree_slots[real_tree_slot_index(n_slot)].in_tree_list == old_tid
            {
                self.tree_slots[real_tree_slot_index(n_slot)].tree_prev = prev;
            }
        }
        self.tree_slots[si].tree_prev = NONE_U32;
        self.tree_slots[si].tree_next = NONE_U32;
        self.tree_slots[si].in_tree_list = NONE_U32;
    }

    #[inline]
    pub(crate) fn add_to_tree_list(&mut self, tid: u32, r: u32) {
        self.ensure_tree_slot_len();
        let slot = self.ensure_tree_slot(r);
        self.tree_slots[slot].tree_id = tid;
        let cur_tid = self.tree_slots[slot].in_tree_list;
        if cur_tid == tid {
            return;
        }
        if cur_tid != NONE_U32 {
            self.unlink_from_tree_list(r);
        }
        let ti = tid as usize;
        let old_head = self.tree_head[ti];
        self.tree_slots[slot].tree_prev = NONE_U32;
        self.tree_slots[slot].tree_next = old_head;
        self.tree_slots[slot].in_tree_list = tid;
        if old_head != NONE_U32 {
            let oh_slot = self.tree_slot[old_head as usize];
            if is_real_tree_slot(oh_slot)
                && self.tree_slots[real_tree_slot_index(oh_slot)].in_tree_list == tid
            {
                self.tree_slots[real_tree_slot_index(oh_slot)].tree_prev = r;
            }
        }
        self.tree_head[ti] = r;
    }

    #[inline]
    fn direct_child_containing(&self, blossom: u32, leaf: u32) -> u32 {
        let mut cur = leaf;
        loop {
            let p_enc = self.parent_blossom[cur as usize];
            debug_assert!(p_enc != 0);
            let p = p_enc - 1;
            if p == blossom {
                return cur;
            }
            cur = p;
        }
    }

    #[inline]
    fn tree_parent_top_mode<const UNIT_WEIGHT: bool>(&mut self, r: u32) -> Result<u32, WarpError> {
        let slot = self.tree_slot[r as usize];
        if !is_real_tree_slot(slot) {
            return Ok(NONE_U32);
        }
        let peer_leaf = self.tree_slots[real_tree_slot_index(slot)].parent_peer_leaf;
        if peer_leaf == NONE_U32 {
            return Ok(NONE_U32);
        }
        Ok(self.find_top_and_offset_mode::<UNIT_WEIGHT>(peer_leaf)?.0)
    }

    #[inline]
    fn next_lca_epoch_pair(&mut self) -> (u32, u32) {
        if self.lca_epoch >= u32::MAX - 2 {
            for slot in &mut self.tree_slots {
                slot.lca_stamp = 0;
            }
            self.lca_epoch = 0;
        }
        let epoch_a = self.lca_epoch + 1;
        let epoch_b = self.lca_epoch + 2;
        self.lca_epoch = epoch_b;
        (epoch_a, epoch_b)
    }
}

pub fn choose_tile_grid(width: u32, height: u32, config: &SolverConfig) -> (u32, u32) {
    choose_tile_grid_for_mode(width, height, config, true)
}

fn choose_tile_grid_for_mode(
    width: u32,
    height: u32,
    config: &SolverConfig,
    unit_weight: bool,
) -> (u32, u32) {
    if let Some((req_tx, req_ty)) = config.tile_grid {
        let max_tx = (width / 4).clamp(1, u16::MAX as u32);
        let max_ty = (height / 4).clamp(1, u16::MAX as u32);
        return (req_tx.clamp(1, max_tx), req_ty.clamp(1, max_ty));
    }
    if config.parallel_threads <= 1 || width < 8 || height < 8 {
        return (1, 1);
    }
    let threads = (config.parallel_threads as u32).min(64);
    let min_dim = width.min(height);
    let cap_tiles = if unit_weight {
        if min_dim < 768 {
            threads.min(4)
        } else if min_dim < 2048 {
            threads.min(8)
        } else {
            threads
        }
    } else if min_dim < 256 {
        threads.min(2)
    } else if min_dim < 1536 {
        threads.min(4)
    } else if min_dim < 3072 {
        threads.min(8)
    } else {
        threads
    };
    let max_tx = (width / 4).max(1);
    let max_ty = (height / 4).max(1);
    let w_u64 = u64::from(width);
    let h_u64 = u64::from(height);
    let prefer_x = width >= height;

    let is_better = |tx: u32, ty: u32, bx: u32, by: u32| -> bool {
        let tiles = tx * ty;
        let b_tiles = bx * by;
        if tiles != b_tiles {
            return tiles > b_tiles;
        }
        let cost = u64::from(tx) * h_u64 + u64::from(ty) * w_u64;
        let b_cost = u64::from(bx) * h_u64 + u64::from(by) * w_u64;
        if cost != b_cost {
            return cost < b_cost;
        }
        if prefer_x {
            tx > bx
        } else {
            ty > by
        }
    };

    let mut best_any = (1u32, 1u32);
    let mut best_2d: Option<(u32, u32)> = None;
    let tx_lim = cap_tiles.min(max_tx);
    for tx in 1..=tx_lim {
        let ty = (cap_tiles / tx).min(max_ty);
        if ty == 0 {
            continue;
        }
        if is_better(tx, ty, best_any.0, best_any.1) {
            best_any = (tx, ty);
        }
        if tx >= 2 && ty >= 2 {
            best_2d = match best_2d {
                None => Some((tx, ty)),
                Some((bx, by)) if is_better(tx, ty, bx, by) => Some((tx, ty)),
                other => other,
            };
        }
    }

    if cap_tiles >= 4 && (best_any.0 == 1 || best_any.1 == 1) {
        if let Some((x2, y2)) = best_2d {
            let tiles_any = best_any.0 * best_any.1;
            let tiles_2d = x2 * y2;
            let cost_any = u64::from(best_any.0) * h_u64 + u64::from(best_any.1) * w_u64;
            let cost_2d = u64::from(x2) * h_u64 + u64::from(y2) * w_u64;
            if tiles_2d + 1 >= tiles_any && cost_2d < cost_any {
                return (x2, y2);
            }
        }
    }
    best_any
}

pub fn should_use_parallel(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    _defect_count: usize,
) -> bool {
    let (tx, ty) = choose_tile_grid(grid.width(), grid.height(), config);
    tx * ty > 1
}

pub fn solve_parallel(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, Option<DualCertificate>), WarpError> {
    let (sol, cert, _) = solve_parallel_inner(
        grid,
        weight_mode,
        config,
        defects,
        edge_weights,
        build_certificate,
        false,
        thread_pool,
    )?;
    Ok((sol, cert))
}

#[allow(clippy::too_many_arguments)]
pub fn solve_parallel_with_executor(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    executor: ParallelExecutor,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, Option<DualCertificate>), WarpError> {
    let (sol, cert, _) = solve_parallel_inner_with_executor(
        grid,
        weight_mode,
        config,
        defects,
        edge_weights,
        build_certificate,
        false,
        executor,
        thread_pool,
    )?;
    Ok((sol, cert))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_parallel_inner(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    build_warm_snapshot: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError> {
    solve_parallel_inner_with_executor(
        grid,
        weight_mode,
        config,
        defects,
        edge_weights,
        build_certificate,
        build_warm_snapshot,
        ParallelExecutor::SpinPool,
        thread_pool,
    )
}

pub(crate) fn build_coord_to_tile_lut(cuts: &[u32]) -> Vec<u16> {
    let n_tiles = cuts.len().saturating_sub(1);
    assert!(n_tiles <= (u16::MAX as usize) + 1);
    let total = *cuts.last().unwrap_or(&0) as usize;
    let mut lut = vec![0u16; total];
    for t in 0..n_tiles {
        let lo = cuts[t] as usize;
        let hi = cuts[t + 1] as usize;
        let tile_id = u16::try_from(t).expect("tile index fits in u16");
        lut[lo..hi].fill(tile_id);
    }
    lut
}

#[allow(clippy::too_many_arguments)]
fn solve_parallel_inner_with_executor(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    build_warm_snapshot: bool,
    executor: ParallelExecutor,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError> {
    if grid.num_nodes() > MAX_EDGE_EVENT_NODES {
        return Err(WarpError::InvalidDimensions);
    }
    grid.validate_edge_weights(weight_mode, edge_weights)?;
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    let run = || match (grid.topology(), unit_weight) {
        (Topology::TorusGrid2D { .. }, true) => solve_parallel_typed::<true, false, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::Free,
                ..
            },
            true,
        ) => solve_parallel_typed::<false, false, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            },
            true,
        ) => solve_parallel_typed::<false, true, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
        (Topology::TorusGrid2D { .. }, false) => solve_parallel_typed::<true, false, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::Free,
                ..
            },
            false,
        ) => solve_parallel_typed::<false, false, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            },
            false,
        ) => solve_parallel_typed::<false, true, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
            executor,
        ),
    };

    if executor == ParallelExecutor::Rayon {
        if let Some(pool) = thread_pool {
            return pool.install(run);
        }
    }
    run()
}

enum TileDefectTree {
    Leaf(Vec<u32>),
    Split {
        first: Box<TileDefectTree>,
        second: Box<TileDefectTree>,
    },
}

#[allow(clippy::too_many_arguments)]
fn build_tile_defect_tree(
    x_cuts: &[u32],
    y_cuts: &[u32],
    tx_total: usize,
    tile_defects: &mut [Vec<u32>],
    ix0: usize,
    ix1: usize,
    iy0: usize,
    iy1: usize,
) -> TileDefectTree {
    let nx = ix1 - ix0;
    let ny = iy1 - iy0;
    if nx == 1 && ny == 1 {
        return TileDefectTree::Leaf(std::mem::take(&mut tile_defects[iy0 * tx_total + ix0]));
    }
    let rect_w = x_cuts[ix1] - x_cuts[ix0];
    let rect_h = y_cuts[iy1] - y_cuts[iy0];
    let split_y = ny > 1 && (nx == 1 || rect_h >= rect_w);
    if split_y {
        let im = iy0 + ny / 2;
        let first = build_tile_defect_tree(x_cuts, y_cuts, tx_total, tile_defects, ix0, ix1, iy0, im);
        let second = build_tile_defect_tree(x_cuts, y_cuts, tx_total, tile_defects, ix0, ix1, im, iy1);
        TileDefectTree::Split {
            first: Box::new(first),
            second: Box::new(second),
        }
    } else {
        let im = ix0 + nx / 2;
        let first = build_tile_defect_tree(x_cuts, y_cuts, tx_total, tile_defects, ix0, im, iy0, iy1);
        let second = build_tile_defect_tree(x_cuts, y_cuts, tx_total, tile_defects, im, ix1, iy0, iy1);
        TileDefectTree::Split {
            first: Box::new(first),
            second: Box::new(second),
        }
    }
}

fn solve_parallel_typed<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    build_warm_snapshot: bool,
    executor: ParallelExecutor,
) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError> {
    let start_instant = Instant::now();
    let w = grid.width();
    let h = grid.height();
    let n_nodes = grid.num_nodes();

    if !OPEN_BOUNDARY && (defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    if defects.is_empty() {
        let stats = SolveStats {
            num_nodes: n_nodes,
            num_defects: 0,
            elapsed_ns: start_instant.elapsed().as_nanos() as u64,
            ..SolveStats::default()
        };
        let sol = MatchingSolution {
            total_weight: 0,
            dual_objective_2x: 0,
            pairs: Vec::new(),
            homology_winding: if IS_TORUS { Some([false, false]) } else { None },
            stats,
        };
        let cert = if build_certificate {
            Some(DualCertificate {
                node_duals_2x: vec![0; n_nodes as usize],
                blossom_duals: Vec::new(),
                primal_weight: 0,
                dual_objective_2x: 0,
            })
        } else {
            None
        };
        let snap = if build_warm_snapshot {
            Some(WarmArenaSnapshot::empty(
                w,
                h,
                if UNIT_WEIGHT { None } else { edge_weights },
            ))
        } else {
            None
        };
        return Ok((sol, cert, snap));
    }

    let (tx, ty) = choose_tile_grid_for_mode(w, h, config, UNIT_WEIGHT);
    let tx_usize = tx as usize;
    let ty_usize = ty as usize;
    let mut x_cuts = Vec::with_capacity(tx_usize + 1);
    for i in 0..=tx {
        x_cuts.push(((u64::from(i) * u64::from(w)) / u64::from(tx)) as u32);
    }
    let mut y_cuts = Vec::with_capacity(ty_usize + 1);
    for j in 0..=ty {
        y_cuts.push(((u64::from(j) * u64::from(h)) / u64::from(ty)) as u32);
    }

    let num_tiles = tx_usize * ty_usize;
    let avg_per_tile = defects.len().div_ceil(num_tiles);
    let tile_cap = avg_per_tile.saturating_add((avg_per_tile / 64).max(64));
    let mut tile_defects: Vec<Vec<u32>> = (0..num_tiles)
        .map(|_| Vec::with_capacity(tile_cap))
        .collect();

    let x_to_tile = build_coord_to_tile_lut(&x_cuts);
    let y_to_tile = build_coord_to_tile_lut(&y_cuts);

    for &d in defects {
        if d.0 >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        let (gy, gx) = grid.divmod_width(d.0);
        let ix = x_to_tile[gx as usize] as usize;
        let iy = y_to_tile[gy as usize] as usize;
        tile_defects[iy * tx_usize + ix].push(d.0);
    }

    let defect_tree = build_tile_defect_tree(
        &x_cuts,
        &y_cuts,
        tx_usize,
        &mut tile_defects,
        0,
        tx_usize,
        0,
        ty_usize,
    );
    drop(tile_defects);

    let mut global_nodes = GlobalNodeArena::new(w, h);
    let max_workers = config.parallel_threads.saturating_sub(1);
    let (mut root_arena, root_lease) =
        solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            edge_weights,
            &x_cuts,
            &y_cuts,
            defect_tree,
            0,
            tx_usize,
            0,
            ty_usize,
            global_nodes.lease(),
            executor,
            max_workers,
        )?;
    let _ = root_lease;

    debug_assert_eq!(root_arena.rect, TileRect { x0: 0, x1: w, y0: 0, y1: h });
    debug_assert!(root_arena.paused_trees.is_empty());
    root_arena.finalize_radius_offsets()?;

    if !build_warm_snapshot {
        drop(global_nodes);
        root_arena.release_solver_only_buffers(false);
        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<IS_TORUS, UNIT_WEIGHT>(grid, &root_arena, edge_weights)?;
        let dual_objective_2x = compute_dual_objective_2x_tiled(&root_arena);
        let mut stats = root_arena.stats;
        stats.num_nodes = n_nodes;
        stats.num_defects = defects.len() as u32;
        stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;

        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x,
            pairs,
            homology_winding,
            stats,
        };

        let cert = if build_certificate {
            root_arena.match_region = Vec::new();
            root_arena.blossom_edges_pool = Vec::new();
            Some(build_dual_certificate_tiled(
                &root_arena,
                n_nodes as usize,
                total_weight,
                dual_objective_2x,
            ))
        } else {
            None
        };
        return Ok((sol, cert, None));
    }

    root_arena.release_solver_only_buffers(true);
    let (pairs, total_weight, homology_winding) =
        extract_matching_tiled::<IS_TORUS, UNIT_WEIGHT>(grid, &root_arena, edge_weights)?;
    let dual_objective_2x = compute_dual_objective_2x_tiled(&root_arena);
    let mut stats = root_arena.stats;
    stats.num_nodes = n_nodes;
    stats.num_defects = defects.len() as u32;
    stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;

    let sol = MatchingSolution {
        total_weight,
        dual_objective_2x,
        pairs,
        homology_winding,
        stats,
    };

    let cert = if build_certificate {
        Some(build_dual_certificate_tiled(
            &root_arena,
            n_nodes as usize,
            total_weight,
            dual_objective_2x,
        ))
    } else {
        None
    };

    let (owner, source_leaf, vert_next, frozen_excess) = global_nodes.into_decoded_vecs();
    root_arena.owner = owner;
    root_arena.source_leaf = source_leaf;
    root_arena.vert_next = vert_next;
    root_arena.frozen_excess = frozen_excess;
    let snap = Some(WarmArenaSnapshot::from_tile_arena(
        root_arena,
        if UNIT_WEIGHT { None } else { edge_weights },
    ));

    Ok((sol, cert, snap))
}

#[allow(clippy::too_many_arguments)]
fn solve_subtree_shared_owned<
    'a,
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    edge_weights: Option<&GridEdgeWeights>,
    x_cuts: &[u32],
    y_cuts: &[u32],
    defect_tree: TileDefectTree,
    ix0: usize,
    ix1: usize,
    iy0: usize,
    iy1: usize,
    lease: TileLease<'a>,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Result<(TileArena, TileLease<'a>), WarpError> {
    let nx = ix1 - ix0;
    let ny = iy1 - iy0;

    match defect_tree {
        TileDefectTree::Leaf(global_defects) => {
            debug_assert_eq!(nx, 1);
            debug_assert_eq!(ny, 1);
            let rect = TileRect {
                x0: x_cuts[ix0],
                x1: x_cuts[ix1],
                y0: y_cuts[iy0],
                y1: y_cuts[iy1],
            };
            debug_assert_eq!(lease.rect(), rect);
            let mut lease = lease;
            let arena = solve_leaf_tile_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                config,
                edge_weights,
                rect,
                global_defects,
                &mut lease,
            )?;
            Ok((arena, lease))
        }
        TileDefectTree::Split { first, second } => {
            let rect_w = x_cuts[ix1] - x_cuts[ix0];
            let rect_h = y_cuts[iy1] - y_cuts[iy0];
            let split_y = ny > 1 && (nx == 1 || rect_h >= rect_w);

            let (first_res, second_res) = if split_y {
                let im = iy0 + ny / 2;
                let (lease_first, lease_second) = lease.split_y(y_cuts[im]);
                exec_join(
                    executor,
                    max_workers,
                    || {
                        solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                            grid,
                            config,
                            edge_weights,
                            x_cuts,
                            y_cuts,
                            *first,
                            ix0,
                            ix1,
                            iy0,
                            im,
                            lease_first,
                            executor,
                            max_workers,
                        )
                    },
                    || {
                        solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                            grid,
                            config,
                            edge_weights,
                            x_cuts,
                            y_cuts,
                            *second,
                            ix0,
                            ix1,
                            im,
                            iy1,
                            lease_second,
                            executor,
                            max_workers,
                        )
                    },
                )
            } else {
                let im = ix0 + nx / 2;
                let (lease_first, lease_second) = lease.split_x(x_cuts[im]);
                exec_join(
                    executor,
                    max_workers,
                    || {
                        solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                            grid,
                            config,
                            edge_weights,
                            x_cuts,
                            y_cuts,
                            *first,
                            ix0,
                            im,
                            iy0,
                            iy1,
                            lease_first,
                            executor,
                            max_workers,
                        )
                    },
                    || {
                        solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                            grid,
                            config,
                            edge_weights,
                            x_cuts,
                            y_cuts,
                            *second,
                            im,
                            ix1,
                            iy0,
                            iy1,
                            lease_second,
                            executor,
                            max_workers,
                        )
                    },
                )
            };

            let (first_arena, first_lease) = first_res?;
            let (second_arena, second_lease) = second_res?;
            let (mut merged, mut merged_lease) = merge_shared_tiles_mode::<UNIT_WEIGHT>(
                first_arena,
                second_arena,
                first_lease,
                second_lease,
                IS_TORUS,
                executor,
                max_workers,
            )?;

            let mut backing = SharedGlobalBacking::new(&mut merged_lease);
            resume_merged_arena_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                edge_weights,
                &mut merged,
                &mut backing,
            )?;

            Ok((merged, merged_lease))
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn solve_subtree_shared<
    'a,
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    edge_weights: Option<&GridEdgeWeights>,
    x_cuts: &[u32],
    y_cuts: &[u32],
    tx_total: usize,
    tile_defects: &[Vec<u32>],
    ix0: usize,
    ix1: usize,
    iy0: usize,
    iy1: usize,
    lease: TileLease<'a>,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Result<(TileArena, TileLease<'a>), WarpError> {
    let mut cloned = tile_defects.to_vec();
    let tree = build_tile_defect_tree(x_cuts, y_cuts, tx_total, &mut cloned, ix0, ix1, iy0, iy1);
    drop(cloned);
    solve_subtree_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        config,
        edge_weights,
        x_cuts,
        y_cuts,
        tree,
        ix0,
        ix1,
        iy0,
        iy1,
        lease,
        executor,
        max_workers,
    )
}

#[cfg(test)]
fn solve_leaf_tile_shared<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    edge_weights: Option<&GridEdgeWeights>,
    rect: TileRect,
    global_defects: &[u32],
    lease: &mut TileLease<'_>,
) -> Result<TileArena, WarpError> {
    solve_leaf_tile_shared_owned::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        config,
        edge_weights,
        rect,
        global_defects.to_vec(),
        lease,
    )
}

fn solve_leaf_tile_shared_owned<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    edge_weights: Option<&GridEdgeWeights>,
    rect: TileRect,
    global_defects: Vec<u32>,
    lease: &mut TileLease<'_>,
) -> Result<TileArena, WarpError> {
    let mut arena = TileArena::new_shared_for_mode(
        rect,
        config.bucket_queue_radix,
        global_defects.len(),
        UNIT_WEIGHT,
    );
    if global_defects.is_empty() {
        return Ok(arena);
    }

    let mut backing = SharedGlobalBacking::new(lease);

    for (idx, &d_global) in global_defects.iter().enumerate() {
        if backing.owner(&arena, d_global) != NONE_U32 {
            return Err(WarpError::DuplicateDefect);
        }
        let r = idx as u32;
        arena.push_region(d_global, STATE_PLUS, 0, d_global, NONE_U32);
        backing.set_owner(&mut arena, d_global, r);
        backing.set_source_leaf(&mut arena, d_global, r);
        backing.set_vert_next(&mut arena, d_global, NONE_U32);
        debug_assert_eq!(backing.frozen_excess(&arena, d_global), 0);
        arena.num_defects = r + 1;
        arena.owned_count += 1;
    }
    drop(global_defects);

    if UNIT_WEIGHT && config.enable_dist1_prematch {
        arena.stats.dist1_prematched_pairs =
            prematch_distance_1_shared(grid, &mut arena, &backing);
    }

    let n_def = arena.num_defects;
    arena.ensure_tree_slot_len();
    let mut unmatched_trees = 0u32;
    for r in 0..n_def {
        if arena.match_region[r as usize] == NONE_U32 {
            arena.tree_slot[r as usize] = SINGLETON_TREE_TAG;
            unmatched_trees += 1;
        }
    }

    if unmatched_trees == 0 {
        arena.release_ephemeral_buffers();
        arena.tree_slot = Vec::new();
        return Ok(arena);
    }

    let allow_wrap_x = IS_TORUS && rect.x0 == 0 && rect.x1 == grid.width();
    let allow_wrap_y = IS_TORUS && rect.y0 == 0 && rect.y1 == grid.height();

    let start_time = 0i32;
    for r in 0..n_def {
        if arena.state[r as usize] == STATE_PLUS {
            let u = arena.leaf_node[r as usize];
            schedule_outgoing_vertex_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                edge_weights,
                &mut arena,
                &backing,
                allow_wrap_x,
                allow_wrap_y,
                u,
                start_time,
            )?;
        }
    }

    run_blossom_loop_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
        grid,
        edge_weights,
        &mut arena,
        &mut backing,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )?;
    arena.release_ephemeral_buffers();
    arena.tree_slot = Vec::new();

    Ok(arena)
}

fn prematch_distance_1_shared(
    grid: &ImplicitGrid,
    arena: &mut TileArena,
    backing: &SharedGlobalBacking<'_>,
) -> u32 {
    let n_def = arena.num_defects;
    let rect = arena.rect;
    let gw = grid.width();
    prematch_two_pass(
        arena,
        0,
        n_def,
        |a, r| a.match_region[r as usize] == NONE_U32,
        |a, r| {
            let u = a.leaf_node[r as usize];
            let (gy, gx) = grid.divmod_width(u);
            let mut out = [NONE_U32; 4];
            if gx > rect.x0 {
                out[0] = backing.owner(a, u - 1);
            }
            if gx + 1 < rect.x1 {
                out[1] = backing.owner(a, u + 1);
            }
            if gy > rect.y0 {
                out[2] = backing.owner(a, u - gw);
            }
            if gy + 1 < rect.y1 {
                out[3] = backing.owner(a, u + gw);
            }
            out
        },
        pair_dist1_tiled,
    )
}

#[inline]
pub(crate) fn pair_dist1_tiled(arena: &mut TileArena, r1: u32, r2: u32) {
    let i1 = r1 as usize;
    let i2 = r2 as usize;
    arena.state[i1] = STATE_FROZEN;
    arena.state[i2] = STATE_FROZEN;
    arena.radius_offset[i1] = 1;
    arena.radius_offset[i2] = 1;
    arena.match_region[i1] = r2;
    arena.match_region[i2] = r1;
}

#[inline]
const fn remap_reg(v: u32, off: u32) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        v + off
    }
}

#[inline]
const fn remap_match_reg(v: u32, off: u32) -> u32 {
    if v == NONE_U32 || v == BOUNDARY_SENTINEL {
        v
    } else {
        v + off
    }
}

#[inline]
fn remap_opt_map(v: u32, map: &[u32]) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        map[v as usize]
    }
}

#[inline]
fn remap_match_map(v: u32, map: &[u32]) -> u32 {
    if v == NONE_U32 || v == BOUNDARY_SENTINEL {
        v
    } else {
        map[v as usize]
    }
}

#[inline]
fn shrink_vec_if_oversized<T>(v: &mut Vec<T>, target_cap: usize) {
    let min_cap = target_cap.max(v.len());
    let slack_limit = min_cap.saturating_add((min_cap / 4).max(65_536));
    if v.capacity() > slack_limit {
        v.shrink_to(min_cap);
    }
}

fn remap_paused_trees_with_map(paused: &mut [PausedTree], map: &[u32]) {
    for pt in paused.iter_mut() {
        if pt.root == NONE_U32 {
            continue;
        }
        let new_root = map[pt.root as usize];
        if new_root == NONE_U32 {
            pt.root = NONE_U32;
            pt.intact = false;
            pt.blocking_seam_mask = SEAM_ALL;
            pt.members.clear();
            continue;
        }
        pt.root = new_root;
        if pt.intact && !pt.members.is_empty() {
            let mut ok = true;
            for m in &mut pt.members {
                let old_r = m.region();
                let nr = map[old_r as usize];
                let np = remap_opt_map(m.tree_parent, map);
                let nml = remap_opt_map(m.parent_my_leaf, map);
                let npl = remap_opt_map(m.parent_peer_leaf, map);
                if nr == NONE_U32
                    || (m.tree_parent != NONE_U32 && np == NONE_U32)
                    || (m.parent_my_leaf != NONE_U32 && nml == NONE_U32)
                    || (m.parent_peer_leaf != NONE_U32 && npl == NONE_U32)
                {
                    ok = false;
                    break;
                }
                m.set_region(nr);
                m.tree_parent = np;
                m.parent_my_leaf = nml;
                m.parent_peer_leaf = npl;
            }
            if !ok {
                pt.intact = false;
                pt.blocking_seam_mask = SEAM_ALL;
                pt.members.clear();
            }
        } else if !pt.members.is_empty() {
            pt.intact = false;
            pt.blocking_seam_mask = SEAM_ALL;
            pt.members.clear();
        }
    }
}

fn remap_paused_trees_add(paused: &mut [PausedTree], r_off: u32) {
    if r_off == 0 {
        return;
    }
    for pt in paused.iter_mut() {
        if pt.root == NONE_U32 {
            continue;
        }
        pt.root += r_off;
        if pt.intact && !pt.members.is_empty() {
            for m in &mut pt.members {
                m.set_region(m.region() + r_off);
                m.tree_parent = remap_reg(m.tree_parent, r_off);
                m.parent_my_leaf = remap_reg(m.parent_my_leaf, r_off);
                m.parent_peer_leaf = remap_reg(m.parent_peer_leaf, r_off);
            }
        } else if !pt.members.is_empty() {
            pt.intact = false;
            pt.blocking_seam_mask = SEAM_ALL;
            pt.members.clear();
        }
    }
}

#[inline]
const fn remap_leaf_shared(v: u32, span_off: u32) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else if (v & BLOSSOM_TAG) != 0 {
        BLOSSOM_TAG | ((v & !BLOSSOM_TAG) + span_off)
    } else {
        v
    }
}

fn write_slice_copy_exec<T: Copy + Send + Sync>(
    dst: &mut [MaybeUninit<T>],
    src: &[T],
    executor: ParallelExecutor,
    max_workers: usize,
) {
    assert_eq!(dst.len(), src.len());
    let n = dst.len();
    if n >= 32_768 && max_workers > 0 {
        match executor {
            ParallelExecutor::SpinPool => {
                SpinPool::global().for_each_mut(max_workers, dst, 16_384, |base, d_chunk| {
                    let s_chunk = &src[base..base + d_chunk.len()];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            s_chunk.as_ptr(),
                            d_chunk.as_mut_ptr().cast::<T>(),
                            d_chunk.len(),
                        );
                    }
                });
            }
            ParallelExecutor::Rayon => {
                dst.par_chunks_mut(16_384)
                    .zip(src.par_chunks(16_384))
                    .for_each(|(d_chunk, s_chunk)| unsafe {
                        std::ptr::copy_nonoverlapping(
                            s_chunk.as_ptr(),
                            d_chunk.as_mut_ptr().cast::<T>(),
                            d_chunk.len(),
                        );
                    });
            }
        }
    } else {
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<T>(), n);
        }
    }
}

fn write_slice_map_exec<T, U, F>(
    dst: &mut [MaybeUninit<U>],
    src: &[T],
    executor: ParallelExecutor,
    max_workers: usize,
    f: F,
) where
    T: Copy + Sync,
    U: Copy + Send,
    F: Fn(T) -> U + Sync,
{
    assert_eq!(dst.len(), src.len());
    let n = dst.len();
    if n >= 32_768 && max_workers > 0 {
        match executor {
            ParallelExecutor::SpinPool => {
                SpinPool::global().for_each_mut(max_workers, dst, 16_384, |base, d_chunk| {
                    let s_chunk = &src[base..base + d_chunk.len()];
                    for (d, &s) in d_chunk.iter_mut().zip(s_chunk) {
                        d.write(f(s));
                    }
                });
            }
            ParallelExecutor::Rayon => {
                dst.par_chunks_mut(16_384)
                    .zip(src.par_chunks(16_384))
                    .for_each(|(d_chunk, s_chunk)| {
                        for (d, &s) in d_chunk.iter_mut().zip(s_chunk) {
                            d.write(f(s));
                        }
                    });
            }
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            d.write(f(s));
        }
    }
}

fn remap_owned_heads_inplace_rec(
    raw: GlobalNodeRaw<'_>,
    rect: TileRect,
    heads: &[u32],
    r_off: u32,
    executor: ParallelExecutor,
    max_workers: usize,
) -> u32 {
    if heads.len() <= 8_192 || max_workers == 0 {
        let mut visited = 0u32;
        for &head in heads {
            let mut v = head;
            while v != NONE_U32 {
                raw.debug_assert_in_rect(rect, v);
                unsafe {
                    let o_ptr = raw.owner.add(v as usize);
                    debug_assert_ne!(*o_ptr, 0);
                    *o_ptr += r_off;
                    let sl_ptr = raw.source_leaf.add(v as usize);
                    debug_assert_ne!(*sl_ptr, NONE_U32);
                    *sl_ptr += r_off;
                    v = *raw.vert_next.add(v as usize);
                }
                visited += 1;
            }
        }
        return visited;
    }
    let mid = heads.len() / 2;
    let (left, right) = heads.split_at(mid);
    let (va, vb) = exec_join(
        executor,
        max_workers,
        || remap_owned_heads_inplace_rec(raw, rect, left, r_off, executor, max_workers),
        || remap_owned_heads_inplace_rec(raw, rect, right, r_off, executor, max_workers),
    );
    va + vb
}

fn remap_owned_heads_with_map_rec(
    raw: GlobalNodeRaw<'_>,
    rect: TileRect,
    heads: &[u32],
    map: &[u32],
    executor: ParallelExecutor,
    max_workers: usize,
) -> u32 {
    if heads.len() <= 8_192 || max_workers == 0 {
        let mut visited = 0u32;
        for &head in heads {
            let mut v = head;
            while v != NONE_U32 {
                raw.debug_assert_in_rect(rect, v);
                unsafe {
                    let o_ptr = raw.owner.add(v as usize);
                    let o = *o_ptr;
                    debug_assert_ne!(o, 0);
                    let new_o = map[(o - 1) as usize];
                    debug_assert_ne!(new_o, NONE_U32);
                    *o_ptr = new_o + 1;
                    let sl_ptr = raw.source_leaf.add(v as usize);
                    let sl = *sl_ptr;
                    debug_assert_ne!(sl, NONE_U32);
                    let new_sl = map[sl as usize];
                    debug_assert_ne!(new_sl, NONE_U32);
                    *sl_ptr = new_sl;
                    v = *raw.vert_next.add(v as usize);
                }
                visited += 1;
            }
        }
        return visited;
    }
    let mid = heads.len() / 2;
    let (left, right) = heads.split_at(mid);
    let (va, vb) = exec_join(
        executor,
        max_workers,
        || remap_owned_heads_with_map_rec(raw, rect, left, map, executor, max_workers),
        || remap_owned_heads_with_map_rec(raw, rect, right, map, executor, max_workers),
    );
    va + vb
}

#[cfg(debug_assertions)]
fn debug_verify_sparse_ownership(raw: GlobalNodeRaw<'_>, arena: &TileArena) {
    let mut seen = std::collections::HashSet::with_capacity(arena.owned_count as usize);
    let n_reg = arena.state.len();
    for (r, &head) in arena.owned_head.iter().enumerate() {
        let mut v = head;
        while v != NONE_U32 {
            raw.debug_assert_in_rect(arena.rect, v);
            assert!(
                seen.insert(v),
                "sparse ownership cycle or duplicate vertex {v} in region {r}"
            );
            unsafe {
                let o = *raw.owner.add(v as usize);
                assert_eq!(
                    o,
                    (r as u32) + 1,
                    "sparse ownership owner mismatch at vertex {v}: expected {}, got {o}",
                    (r as u32) + 1
                );
                let sl = *raw.source_leaf.add(v as usize);
                assert!(
                    (sl as usize) < n_reg,
                    "sparse ownership invalid source_leaf {sl} at vertex {v}"
                );
                v = *raw.vert_next.add(v as usize);
            }
        }
    }
    assert_eq!(
        seen.len(),
        arena.owned_count as usize,
        "sparse ownership count mismatch"
    );
}

fn remap_global_nodes_inplace(
    lease: &mut TileLease<'_>,
    second: &TileArena,
    r_off: u32,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    let raw = lease.raw;
    if r_off == 0 || second.owned_count == 0 {
        return;
    }
    let rect = second.rect;
    debug_assert_eq!(lease.rect, rect);
    let total_rect_nodes = u64::from(rect.num_nodes());
    if u64::from(second.owned_count) * 4 < total_rect_nodes {
        #[cfg(debug_assertions)]
        debug_verify_sparse_ownership(raw, second);
        let visited = remap_owned_heads_inplace_rec(
            raw,
            rect,
            &second.owned_head,
            r_off,
            executor,
            max_workers,
        );
        debug_assert_eq!(visited, second.owned_count);
    } else {
        let x0 = rect.x0 as usize;
        let x1 = rect.x1 as usize;
        let y0 = rect.y0 as usize;
        let th = rect.height() as usize;
        if total_rect_nodes >= 32_768 && max_workers > 0 {
            let row_chunk = (32_768 / (x1 - x0).max(1)).clamp(1, 32);
            match executor {
                ParallelExecutor::SpinPool => {
                    SpinPool::global().for_each_index(max_workers, th, row_chunk, |ry0, ry1| {
                        raw.remap_rows_range(y0, ry0, ry1, x0, x1, r_off);
                    });
                }
                ParallelExecutor::Rayon => {
                    (0..th).into_par_iter().for_each(|ry| {
                        raw.remap_rows_range(y0, ry, ry + 1, x0, x1, r_off);
                    });
                }
            }
        } else {
            raw.remap_rows_range(y0, 0, th, x0, x1, r_off);
        }
    }
}

fn remap_global_nodes_with_map(
    lease: &mut TileLease<'_>,
    arena: &TileArena,
    map: &[u32],
    executor: ParallelExecutor,
    max_workers: usize,
) {
    let raw = lease.raw;
    if arena.owned_count == 0 {
        return;
    }
    let rect = arena.rect;
    debug_assert_eq!(lease.rect, rect);
    let total_rect_nodes = u64::from(rect.num_nodes());
    if u64::from(arena.owned_count) * 4 < total_rect_nodes {
        #[cfg(debug_assertions)]
        debug_verify_sparse_ownership(raw, arena);
        let visited = remap_owned_heads_with_map_rec(
            raw,
            rect,
            &arena.owned_head,
            map,
            executor,
            max_workers,
        );
        debug_assert_eq!(visited, arena.owned_count);
    } else {
        let x0 = rect.x0 as usize;
        let x1 = rect.x1 as usize;
        let y0 = rect.y0 as usize;
        let th = rect.height() as usize;
        if total_rect_nodes >= 32_768 && max_workers > 0 {
            let row_chunk = (32_768 / (x1 - x0).max(1)).clamp(1, 32);
            match executor {
                ParallelExecutor::SpinPool => {
                    SpinPool::global().for_each_index(max_workers, th, row_chunk, |ry0, ry1| {
                        raw.remap_rows_range_map(y0, ry0, ry1, x0, x1, map);
                    });
                }
                ParallelExecutor::Rayon => {
                    (0..th).into_par_iter().for_each(|ry| {
                        raw.remap_rows_range_map(y0, ry, ry + 1, x0, x1, map);
                    });
                }
            }
        } else {
            raw.remap_rows_range_map(y0, 0, th, x0, x1, map);
        }
    }
}

const COMPACT_CHUNK: usize = 16_384;

struct LiveChunkOffsets {
    reg: Vec<usize>,
    blossom: Vec<usize>,
    pool: Vec<usize>,
}

#[cfg(test)]
fn compute_live_chunk_offsets(state: &[u8]) -> (Vec<usize>, usize) {
    let n = state.len();
    let num_chunks = n.div_ceil(COMPACT_CHUNK);
    let mut offsets = Vec::with_capacity(num_chunks + 1);
    offsets.push(0);
    let mut total = 0usize;
    for chunk in state.chunks(COMPACT_CHUNK) {
        let mut live = 0usize;
        for &st in chunk {
            live += usize::from(st != STATE_DEAD);
        }
        total += live;
        offsets.push(total);
    }
    (offsets, total)
}

fn compute_live_chunk_offsets_full(
    state: &[u8],
    leaf_node: &[u32],
    compact_blossom_meta: &[CompactBlossomMeta],
    has_blossoms: bool,
    executor: ParallelExecutor,
    max_workers: usize,
) -> (LiveChunkOffsets, usize, usize, usize) {
    let n = state.len();
    let num_chunks = n.div_ceil(COMPACT_CHUNK);
    if num_chunks == 0 {
        return (
            LiveChunkOffsets {
                reg: vec![0],
                blossom: vec![0],
                pool: vec![0],
            },
            0,
            0,
            0,
        );
    }
    let mut counts = vec![(0usize, 0usize, 0usize); num_chunks];
    let count_chunk = |ci: usize| -> (usize, usize, usize) {
        let s0 = ci * COMPACT_CHUNK;
        let s1 = (s0 + COMPACT_CHUNK).min(n);
        if !has_blossoms {
            let mut c_reg = 0usize;
            for &st in &state[s0..s1] {
                c_reg += usize::from(st != STATE_DEAD);
            }
            (c_reg, 0, 0)
        } else {
            let mut c_reg = 0usize;
            let mut c_blos = 0usize;
            let mut c_pool = 0usize;
            for r in s0..s1 {
                if state[r] != STATE_DEAD {
                    c_reg += 1;
                    let ln = leaf_node[r];
                    if (ln & BLOSSOM_TAG) != 0 {
                        c_blos += 1;
                        c_pool += compact_blossom_meta[(ln & !BLOSSOM_TAG) as usize].len as usize;
                    }
                }
            }
            (c_reg, c_blos, c_pool)
        }
    };
    if n >= 32_768 && max_workers > 0 {
        match executor {
            ParallelExecutor::SpinPool => {
                SpinPool::global().for_each_mut(max_workers, &mut counts, 1, |base, chunk| {
                    for (off, slot) in chunk.iter_mut().enumerate() {
                        *slot = count_chunk(base + off);
                    }
                });
            }
            ParallelExecutor::Rayon => {
                counts
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(ci, slot)| *slot = count_chunk(ci));
            }
        }
    } else {
        for (ci, slot) in counts.iter_mut().enumerate() {
            *slot = count_chunk(ci);
        }
    }
    let mut reg = Vec::with_capacity(num_chunks + 1);
    let mut blossom = Vec::with_capacity(num_chunks + 1);
    let mut pool = Vec::with_capacity(num_chunks + 1);
    reg.push(0);
    blossom.push(0);
    pool.push(0);
    let mut tot_reg = 0usize;
    let mut tot_blos = 0usize;
    let mut tot_pool = 0usize;
    for (cr, cb, cp) in counts {
        tot_reg += cr;
        tot_blos += cb;
        tot_pool += cp;
        reg.push(tot_reg);
        blossom.push(tot_blos);
        pool.push(tot_pool);
    }
    (
        LiveChunkOffsets { reg, blossom, pool },
        tot_reg,
        tot_blos,
        tot_pool,
    )
}

fn par_map_chunks_rec<F>(
    executor: ParallelExecutor,
    max_workers: usize,
    c0: usize,
    c1: usize,
    map_slice: &mut [MaybeUninit<u32>],
    f: &F,
) where
    F: Fn(usize, &mut [MaybeUninit<u32>]) + Sync,
{
    let n_chunks = c1 - c0;
    if n_chunks == 0 || map_slice.is_empty() {
        return;
    }
    if n_chunks == 1 || max_workers == 0 {
        let mut rem = map_slice;
        for ci in c0..c1 {
            let take = COMPACT_CHUNK.min(rem.len());
            let (head, tail) = rem.split_at_mut(take);
            f(ci, head);
            rem = tail;
        }
        return;
    }
    let mid = c0 + n_chunks / 2;
    let split_pos = (mid - c0) * COMPACT_CHUNK;
    let (left_map, right_map) = map_slice.split_at_mut(split_pos);
    exec_join(
        executor,
        max_workers,
        || par_map_chunks_rec(executor, max_workers, c0, mid, left_map, f),
        || par_map_chunks_rec(executor, max_workers, mid, c1, right_map, f),
    );
}

fn build_compact_map_exec(
    state: &[u8],
    chunk_offsets: &[usize],
    base_id: u32,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Vec<u32> {
    let n = state.len();
    let mut map = Vec::with_capacity(n);
    let spare = &mut map.spare_capacity_mut()[..n];
    if n >= 32_768 && max_workers > 0 {
        let num_chunks = chunk_offsets.len() - 1;
        par_map_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            spare,
            &|ci, m_chunk| {
                let base = ci * COMPACT_CHUNK;
                let st_chunk = &state[base..base + m_chunk.len()];
                let mut next_id = base_id + (chunk_offsets[ci] as u32);
                for (m, &st) in m_chunk.iter_mut().zip(st_chunk) {
                    if st != STATE_DEAD {
                        m.write(next_id);
                        next_id += 1;
                    } else {
                        m.write(NONE_U32);
                    }
                }
                assert_eq!(next_id, base_id + (chunk_offsets[ci + 1] as u32));
            },
        );
    } else {
        let mut next_id = base_id;
        for (m, &st) in spare.iter_mut().zip(state) {
            if st != STATE_DEAD {
                m.write(next_id);
                next_id += 1;
            } else {
                m.write(NONE_U32);
            }
        }
    }
    unsafe {
        map.set_len(n);
    }
    map
}

fn par_compact_chunks_rec<T, F>(
    executor: ParallelExecutor,
    max_workers: usize,
    c0: usize,
    c1: usize,
    chunk_offsets: &[usize],
    out_slice: &mut [T],
    f: &F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let n_chunks = c1 - c0;
    if n_chunks == 0 || out_slice.is_empty() {
        return;
    }
    if n_chunks == 1 || max_workers == 0 {
        let base = chunk_offsets[c0];
        for ci in c0..c1 {
            let rel0 = chunk_offsets[ci] - base;
            let rel1 = chunk_offsets[ci + 1] - base;
            if rel0 < rel1 {
                f(ci, &mut out_slice[rel0..rel1]);
            }
        }
        return;
    }
    let mid = c0 + n_chunks / 2;
    let split_pos = chunk_offsets[mid] - chunk_offsets[c0];
    if split_pos == 0 {
        par_compact_chunks_rec(executor, max_workers, mid, c1, chunk_offsets, out_slice, f);
        return;
    }
    if split_pos == out_slice.len() {
        par_compact_chunks_rec(executor, max_workers, c0, mid, chunk_offsets, out_slice, f);
        return;
    }
    let (left_out, right_out) = out_slice.split_at_mut(split_pos);
    exec_join(
        executor,
        max_workers,
        || par_compact_chunks_rec(executor, max_workers, c0, mid, chunk_offsets, left_out, f),
        || par_compact_chunks_rec(executor, max_workers, mid, c1, chunk_offsets, right_out, f),
    );
}

#[allow(clippy::too_many_arguments)]
fn write_compact_blossom_children_exec(
    dst: &mut [MaybeUninit<u32>],
    old_cp: &[u32],
    state: &[u8],
    leaf_node: &[u32],
    old_meta: &[CompactBlossomMeta],
    pool_chunks: &[usize],
    map: &[u32],
    live_pool: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    assert_eq!(dst.len(), live_pool);
    if live_pool == 0 {
        return;
    }
    let n_reg = state.len();
    if (n_reg >= 32_768 || live_pool >= 16_384) && max_workers > 0 {
        let num_chunks = pool_chunks.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            pool_chunks,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n_reg);
                let mut pos = 0usize;
                for r in s0..s1 {
                    if state[r] != STATE_DEAD {
                        let ln = leaf_node[r];
                        if (ln & BLOSSOM_TAG) != 0 {
                            let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                            let s = meta.start as usize;
                            let l = meta.len as usize;
                            for &c in &old_cp[s..s + l] {
                                let nc = map[c as usize];
                                debug_assert_ne!(nc, NONE_U32);
                                out_chunk[pos].write(nc);
                                pos += 1;
                            }
                        }
                    }
                }
                assert_eq!(pos, out_chunk.len());
            },
        );
    } else {
        let mut pos = 0usize;
        for r in 0..n_reg {
            if state[r] != STATE_DEAD {
                let ln = leaf_node[r];
                if (ln & BLOSSOM_TAG) != 0 {
                    let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                    let s = meta.start as usize;
                    let l = meta.len as usize;
                    for &c in &old_cp[s..s + l] {
                        let nc = map[c as usize];
                        debug_assert_ne!(nc, NONE_U32);
                        dst[pos].write(nc);
                        pos += 1;
                    }
                }
            }
        }
        assert_eq!(pos, live_pool);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_compact_blossom_edges_exec(
    dst: &mut [MaybeUninit<(u32, u32)>],
    old_ep: &[(u32, u32)],
    state: &[u8],
    leaf_node: &[u32],
    old_meta: &[CompactBlossomMeta],
    pool_chunks: &[usize],
    map: &[u32],
    live_pool: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    assert_eq!(dst.len(), live_pool);
    if live_pool == 0 {
        return;
    }
    let n_reg = state.len();
    if (n_reg >= 32_768 || live_pool >= 16_384) && max_workers > 0 {
        let num_chunks = pool_chunks.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            pool_chunks,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n_reg);
                let mut pos = 0usize;
                for r in s0..s1 {
                    if state[r] != STATE_DEAD {
                        let ln = leaf_node[r];
                        if (ln & BLOSSOM_TAG) != 0 {
                            let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                            let s = meta.start as usize;
                            let l = meta.len as usize;
                            for &(ea, eb) in &old_ep[s..s + l] {
                                let nea = map[ea as usize];
                                let neb = map[eb as usize];
                                debug_assert_ne!(nea, NONE_U32);
                                debug_assert_ne!(neb, NONE_U32);
                                out_chunk[pos].write((nea, neb));
                                pos += 1;
                            }
                        }
                    }
                }
                assert_eq!(pos, out_chunk.len());
            },
        );
    } else {
        let mut pos = 0usize;
        for r in 0..n_reg {
            if state[r] != STATE_DEAD {
                let ln = leaf_node[r];
                if (ln & BLOSSOM_TAG) != 0 {
                    let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                    let s = meta.start as usize;
                    let l = meta.len as usize;
                    for &(ea, eb) in &old_ep[s..s + l] {
                        let nea = map[ea as usize];
                        let neb = map[eb as usize];
                        debug_assert_ne!(nea, NONE_U32);
                        debug_assert_ne!(neb, NONE_U32);
                        dst[pos].write((nea, neb));
                        pos += 1;
                    }
                }
            }
        }
        assert_eq!(pos, live_pool);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_compact_blossom_meta_exec(
    dst: &mut [MaybeUninit<CompactBlossomMeta>],
    old_meta: &[CompactBlossomMeta],
    state: &[u8],
    leaf_node: &[u32],
    blossom_chunks: &[usize],
    pool_chunks: &[usize],
    map: &[u32],
    pool_base: u32,
    live_blossoms: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    assert_eq!(dst.len(), live_blossoms);
    if live_blossoms == 0 {
        return;
    }
    let n_reg = state.len();
    if (n_reg >= 32_768 || live_blossoms >= 8_192) && max_workers > 0 {
        let num_chunks = blossom_chunks.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            blossom_chunks,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n_reg);
                let mut pos = 0usize;
                let mut next_pool = pool_base + (pool_chunks[ci] as u32);
                for r in s0..s1 {
                    if state[r] != STATE_DEAD {
                        let ln = leaf_node[r];
                        if (ln & BLOSSOM_TAG) != 0 {
                            let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                            let new_start = if meta.len > 0 { next_pool } else { 0 };
                            next_pool += meta.len;
                            let mapped_mml = remap_opt_map(meta.match_my_leaf, map);
                            debug_assert!(
                                meta.match_my_leaf == NONE_U32 || mapped_mml != NONE_U32
                            );
                            out_chunk[pos].write(CompactBlossomMeta {
                                start: new_start,
                                len: meta.len,
                                match_my_leaf: mapped_mml,
                            });
                            pos += 1;
                        }
                    }
                }
                assert_eq!(pos, out_chunk.len());
                debug_assert_eq!(next_pool, pool_base + (pool_chunks[ci + 1] as u32));
            },
        );
    } else {
        let mut pos = 0usize;
        let mut next_pool = pool_base;
        for r in 0..n_reg {
            if state[r] != STATE_DEAD {
                let ln = leaf_node[r];
                if (ln & BLOSSOM_TAG) != 0 {
                    let meta = old_meta[(ln & !BLOSSOM_TAG) as usize];
                    let new_start = if meta.len > 0 { next_pool } else { 0 };
                    next_pool += meta.len;
                    let mapped_mml = remap_opt_map(meta.match_my_leaf, map);
                    debug_assert!(meta.match_my_leaf == NONE_U32 || mapped_mml != NONE_U32);
                    dst[pos].write(CompactBlossomMeta {
                        start: new_start,
                        len: meta.len,
                        match_my_leaf: mapped_mml,
                    });
                    pos += 1;
                }
            }
        }
        assert_eq!(pos, live_blossoms);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_compact_leaf_node_exec(
    dst: &mut [MaybeUninit<u32>],
    old_ln: &[u32],
    state: &[u8],
    reg_chunks: &[usize],
    blossom_chunks: &[usize],
    meta_base: u32,
    live_regs: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    assert_eq!(dst.len(), live_regs);
    if live_regs == 0 {
        return;
    }
    let n_reg = state.len();
    if n_reg >= 32_768 && max_workers > 0 {
        let num_chunks = reg_chunks.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            reg_chunks,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n_reg);
                let mut pos = 0usize;
                let mut next_meta = meta_base + (blossom_chunks[ci] as u32);
                for r in s0..s1 {
                    if state[r] != STATE_DEAD {
                        let ln = old_ln[r];
                        let out_ln = if (ln & BLOSSOM_TAG) == 0 {
                            ln
                        } else {
                            let idx = next_meta;
                            next_meta += 1;
                            BLOSSOM_TAG | idx
                        };
                        out_chunk[pos].write(out_ln);
                        pos += 1;
                    }
                }
                assert_eq!(pos, out_chunk.len());
                debug_assert_eq!(next_meta, meta_base + (blossom_chunks[ci + 1] as u32));
            },
        );
    } else {
        let mut pos = 0usize;
        let mut next_meta = meta_base;
        for r in 0..n_reg {
            if state[r] != STATE_DEAD {
                let ln = old_ln[r];
                let out_ln = if (ln & BLOSSOM_TAG) == 0 {
                    ln
                } else {
                    let idx = next_meta;
                    next_meta += 1;
                    BLOSSOM_TAG | idx
                };
                dst[pos].write(out_ln);
                pos += 1;
            }
        }
        assert_eq!(pos, live_regs);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_compact_map_exec<T, U, F>(
    dst: &mut [MaybeUninit<U>],
    src: &[T],
    state: &[u8],
    chunk_offsets: &[usize],
    live_len: usize,
    executor: ParallelExecutor,
    max_workers: usize,
    f: F,
) where
    T: Copy + Sync,
    U: Copy + Send,
    F: Fn(T) -> U + Sync,
{
    assert_eq!(dst.len(), live_len);
    let n = src.len();
    if n >= 32_768 && max_workers > 0 {
        let num_chunks = chunk_offsets.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            chunk_offsets,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n);
                let mut pos = 0usize;
                for r in s0..s1 {
                    if state[r] != STATE_DEAD {
                        out_chunk[pos].write(f(src[r]));
                        pos += 1;
                    }
                }
                assert_eq!(pos, out_chunk.len());
            },
        );
    } else {
        let mut pos = 0usize;
        for (&st, &v) in state.iter().zip(src) {
            if st != STATE_DEAD {
                dst[pos].write(f(v));
                pos += 1;
            }
        }
        assert_eq!(pos, live_len);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_compact_copy_exec<T: Copy + Send + Sync>(
    dst: &mut [MaybeUninit<T>],
    src: &[T],
    state: &[u8],
    chunk_offsets: &[usize],
    live_len: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    write_compact_map_exec(
        dst,
        src,
        state,
        chunk_offsets,
        live_len,
        executor,
        max_workers,
        |v| v,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn extend_compact_map_exec<F>(
    dst: &mut Vec<u32>,
    src: Vec<u32>,
    sec_state: &[u8],
    chunk_offsets: &[usize],
    live_len: usize,
    headroom: usize,
    executor: ParallelExecutor,
    max_workers: usize,
    f: F,
) where
    F: Fn(u32) -> u32 + Sync,
{
    let old_len = dst.len();
    dst.reserve_exact(live_len + headroom);
    let spare = &mut dst.spare_capacity_mut()[..live_len];
    write_compact_map_exec(
        spare,
        &src,
        sec_state,
        chunk_offsets,
        live_len,
        executor,
        max_workers,
        f,
    );
    unsafe {
        dst.set_len(old_len + live_len);
    }
    drop(src);
}

#[allow(clippy::too_many_arguments)]
fn merge_dense_copy_field_exec<T: Copy + Send + Sync>(
    first_vec: Vec<T>,
    first_dead: usize,
    first_state: &[u8],
    first_chunks: &[usize],
    first_live: usize,
    second_vec: Vec<T>,
    second_dead: usize,
    sec_state: &[u8],
    sec_chunks: &[usize],
    second_live: usize,
    headroom: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Vec<T> {
    let new_len = first_live + second_live;
    let target_cap = new_len + headroom;
    let mut dst = if first_dead == 0 {
        let mut v = first_vec;
        v.reserve_exact(second_live + headroom);
        v
    } else {
        let mut v = Vec::with_capacity(target_cap);
        let spare = &mut v.spare_capacity_mut()[..first_live];
        write_compact_copy_exec(
            spare,
            &first_vec,
            first_state,
            first_chunks,
            first_live,
            executor,
            max_workers,
        );
        unsafe {
            v.set_len(first_live);
        }
        drop(first_vec);
        v
    };
    if second_live > 0 {
        let spare = &mut dst.spare_capacity_mut()[..second_live];
        if second_dead == 0 {
            write_slice_copy_exec(spare, &second_vec, executor, max_workers);
        } else {
            write_compact_copy_exec(
                spare,
                &second_vec,
                sec_state,
                sec_chunks,
                second_live,
                executor,
                max_workers,
            );
        }
        unsafe {
            dst.set_len(new_len);
        }
    }
    drop(second_vec);
    shrink_vec_if_oversized(&mut dst, target_cap);
    dst
}

#[allow(clippy::too_many_arguments)]
fn sparse_copy_demand_zero_opt_reg(
    dst: &mut [u32],
    src: &[u32],
    n: usize,
    dead: usize,
    state: &[u8],
    chunks: &[usize],
    map_opt: Option<&[u32]>,
    r_off: u32,
    executor: ParallelExecutor,
    max_workers: usize,
) {
    if n == 0 || dst.is_empty() {
        return;
    }
    if dead == 0 {
        let src_active = &src[..n];
        debug_assert_eq!(dst.len(), n);
        if n >= 32_768 && max_workers > 0 {
            match executor {
                ParallelExecutor::SpinPool => {
                    SpinPool::global().for_each_mut(max_workers, dst, 16_384, |base, d_chunk| {
                        let s_chunk = &src_active[base..base + d_chunk.len()];
                        copy_zero_blocks_u32(d_chunk, s_chunk, r_off);
                    });
                }
                ParallelExecutor::Rayon => {
                    dst.par_chunks_mut(16_384)
                        .zip(src_active.par_chunks(16_384))
                        .for_each(|(d_chunk, s_chunk)| {
                            copy_zero_blocks_u32(d_chunk, s_chunk, r_off);
                        });
                }
            }
        } else {
            copy_zero_blocks_u32(dst, src_active, r_off);
        }
    } else {
        let map = map_opt.expect("compact map for dead regions");
        if n >= 32_768 && max_workers > 0 {
            let num_chunks = chunks.len() - 1;
            par_compact_chunks_rec(
                executor,
                max_workers,
                0,
                num_chunks,
                chunks,
                dst,
                &|ci, out_chunk| {
                    let s0 = ci * COMPACT_CHUNK;
                    let s1 = (s0 + COMPACT_CHUNK).min(n);
                    compact_zero_blocks_opt_reg(out_chunk, src, state, map, s0, s1);
                },
            );
        } else {
            compact_zero_blocks_opt_reg(dst, src, state, map, 0, n);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sparse_copy_demand_zero_i32(
    dst: &mut [i32],
    src: &[i32],
    n: usize,
    dead: usize,
    state: &[u8],
    chunks: &[usize],
    executor: ParallelExecutor,
    max_workers: usize,
) {
    if n == 0 || dst.is_empty() {
        return;
    }
    if dead == 0 {
        let src_active = &src[..n];
        debug_assert_eq!(dst.len(), n);
        if n >= 32_768 && max_workers > 0 {
            match executor {
                ParallelExecutor::SpinPool => {
                    SpinPool::global().for_each_mut(max_workers, dst, 16_384, |base, d_chunk| {
                        let s_chunk = &src_active[base..base + d_chunk.len()];
                        copy_zero_blocks_i32(d_chunk, s_chunk);
                    });
                }
                ParallelExecutor::Rayon => {
                    dst.par_chunks_mut(16_384)
                        .zip(src_active.par_chunks(16_384))
                        .for_each(|(d_chunk, s_chunk)| {
                            copy_zero_blocks_i32(d_chunk, s_chunk);
                        });
                }
            }
        } else {
            copy_zero_blocks_i32(dst, src_active);
        }
    } else if n >= 32_768 && max_workers > 0 {
        let num_chunks = chunks.len() - 1;
        par_compact_chunks_rec(
            executor,
            max_workers,
            0,
            num_chunks,
            chunks,
            dst,
            &|ci, out_chunk| {
                let s0 = ci * COMPACT_CHUNK;
                let s1 = (s0 + COMPACT_CHUNK).min(n);
                compact_zero_blocks_i32(out_chunk, src, state, s0, s1);
            },
        );
    } else {
        compact_zero_blocks_i32(dst, src, state, 0, n);
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_demand_zero_opt_reg_exec(
    first_vec: Vec<u32>,
    first_n: usize,
    first_dead: usize,
    first_state: &[u8],
    first_chunks: &[usize],
    first_map: Option<&[u32]>,
    first_live: usize,
    second_vec: Vec<u32>,
    second_n: usize,
    second_dead: usize,
    sec_state: &[u8],
    sec_chunks: &[usize],
    sec_map: Option<&[u32]>,
    second_live: usize,
    r_off: u32,
    target_cap: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Vec<u32> {
    if first_dead == 0 && second_live == 0 {
        let v = first_vec;
        let slack_limit = target_cap.saturating_add((target_cap / 4).max(65_536));
        if v.len() >= target_cap && v.capacity() <= slack_limit {
            drop(second_vec);
            return v;
        }
        let mut merged = vec![0u32; target_cap];
        sparse_copy_demand_zero_opt_reg(
            &mut merged[..first_live],
            &v,
            first_n,
            0,
            first_state,
            first_chunks,
            None,
            0,
            executor,
            max_workers,
        );
        drop(v);
        drop(second_vec);
        return merged;
    }
    let mut merged = vec![0u32; target_cap];
    sparse_copy_demand_zero_opt_reg(
        &mut merged[..first_live],
        &first_vec,
        first_n,
        first_dead,
        first_state,
        first_chunks,
        first_map,
        0,
        executor,
        max_workers,
    );
    drop(first_vec);
    if second_live > 0 {
        sparse_copy_demand_zero_opt_reg(
            &mut merged[first_live..first_live + second_live],
            &second_vec,
            second_n,
            second_dead,
            sec_state,
            sec_chunks,
            sec_map,
            r_off,
            executor,
            max_workers,
        );
    }
    drop(second_vec);
    merged
}

#[allow(clippy::too_many_arguments)]
fn merge_demand_zero_i32_exec(
    first_vec: Vec<i32>,
    first_n: usize,
    first_dead: usize,
    first_state: &[u8],
    first_chunks: &[usize],
    first_live: usize,
    second_vec: Vec<i32>,
    second_n: usize,
    second_dead: usize,
    sec_state: &[u8],
    sec_chunks: &[usize],
    second_live: usize,
    target_cap: usize,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Vec<i32> {
    if first_dead == 0 && second_live == 0 {
        let v = first_vec;
        let slack_limit = target_cap.saturating_add((target_cap / 4).max(65_536));
        if v.len() >= target_cap && v.capacity() <= slack_limit {
            drop(second_vec);
            return v;
        }
        let mut merged = vec![0i32; target_cap];
        sparse_copy_demand_zero_i32(
            &mut merged[..first_live],
            &v,
            first_n,
            0,
            first_state,
            first_chunks,
            executor,
            max_workers,
        );
        drop(v);
        drop(second_vec);
        return merged;
    }
    let mut merged = vec![0i32; target_cap];
    sparse_copy_demand_zero_i32(
        &mut merged[..first_live],
        &first_vec,
        first_n,
        first_dead,
        first_state,
        first_chunks,
        executor,
        max_workers,
    );
    drop(first_vec);
    if second_live > 0 {
        sparse_copy_demand_zero_i32(
            &mut merged[first_live..first_live + second_live],
            &second_vec,
            second_n,
            second_dead,
            sec_state,
            sec_chunks,
            executor,
            max_workers,
        );
    }
    drop(second_vec);
    merged
}

#[cfg(test)]
fn merge_shared_tiles<'a>(
    first: TileArena,
    second: TileArena,
    first_lease: TileLease<'a>,
    second_lease: TileLease<'a>,
    is_torus: bool,
    executor: ParallelExecutor,
    max_workers: usize,
) -> (TileArena, TileLease<'a>) {
    merge_shared_tiles_mode::<true>(
        first,
        second,
        first_lease,
        second_lease,
        is_torus,
        executor,
        max_workers,
    )
    .expect("merge shared tiles")
}

pub(crate) fn merge_shared_tiles_mode<'a, const UNIT_WEIGHT: bool>(
    mut first: TileArena,
    mut second: TileArena,
    mut first_lease: TileLease<'a>,
    mut second_lease: TileLease<'a>,
    is_torus: bool,
    executor: ParallelExecutor,
    max_workers: usize,
) -> Result<(TileArena, TileLease<'a>), WarpError> {
    let merged_rect = TileRect {
        x0: first.rect.x0.min(second.rect.x0),
        x1: first.rect.x1.max(second.rect.x1),
        y0: first.rect.y0.min(second.rect.y0),
        y1: first.rect.y1.max(second.rect.y1),
    };
    debug_assert_eq!(first_lease.rect(), first.rect);
    debug_assert_eq!(second_lease.rect(), second.rect);
    debug_assert!(
        (first.rect.x0 == second.rect.x0
            && first.rect.x1 == second.rect.x1
            && (first.rect.y1 == second.rect.y0 || second.rect.y1 == first.rect.y0))
            || (first.rect.y0 == second.rect.y0
                && first.rect.y1 == second.rect.y1
                && (first.rect.x1 == second.rect.x0 || second.rect.x1 == first.rect.x0))
    );

    first.release_ephemeral_buffers();
    second.release_ephemeral_buffers();
    first.tree_slot = Vec::new();
    second.tree_slot = Vec::new();

    let fast_no_dead = |a: &TileArena| -> Option<(LiveChunkOffsets, usize, usize, usize)> {
        let n = a.state.len();
        if n == (a.num_defects as usize) + a.live_blossoms {
            debug_assert_eq!(a.count_dead_regions(), 0);
            let num_chunks = n.div_ceil(COMPACT_CHUNK);
            let mut reg = Vec::with_capacity(num_chunks + 1);
            for ci in 0..num_chunks {
                reg.push(ci * COMPACT_CHUNK);
            }
            reg.push(n);
            Some((
                LiveChunkOffsets {
                    reg,
                    blossom: Vec::new(),
                    pool: Vec::new(),
                },
                n,
                a.live_blossoms,
                a.live_pool_entries,
            ))
        } else {
            None
        }
    };

    let (first_res, second_res) = exec_join(
        executor,
        max_workers,
        || -> Result<_, WarpError> {
            if let Some(fast) = fast_no_dead(&first) {
                return Ok(fast);
            }
            if first.unreclaimed_dead_blossoms > 0 {
                first.repair_dead_uf_parents::<UNIT_WEIGHT>()?;
                first.uf_stack = Vec::new();
            }
            Ok(compute_live_chunk_offsets_full(
                &first.state,
                &first.leaf_node,
                &first.compact_blossom_meta,
                first.live_blossoms > 0,
                executor,
                max_workers,
            ))
        },
        || -> Result<_, WarpError> {
            if let Some(fast) = fast_no_dead(&second) {
                return Ok(fast);
            }
            if second.unreclaimed_dead_blossoms > 0 {
                second.repair_dead_uf_parents::<UNIT_WEIGHT>()?;
                second.uf_stack = Vec::new();
            }
            Ok(compute_live_chunk_offsets_full(
                &second.state,
                &second.leaf_node,
                &second.compact_blossom_meta,
                second.live_blossoms > 0,
                executor,
                max_workers,
            ))
        },
    );
    let (mut first_chunks, mut first_live, mut first_live_blossoms, mut first_live_pool) =
        first_res?;
    let (mut second_chunks, mut second_live, mut sec_live_blossoms, mut sec_live_pool) =
        second_res?;

    debug_assert_eq!(first_live_blossoms, first.live_blossoms);
    debug_assert_eq!(first_live_pool, first.live_pool_entries);
    debug_assert_eq!(sec_live_blossoms, second.live_blossoms);
    debug_assert_eq!(sec_live_pool, second.live_pool_entries);

    let mut first_n = first.state.len();
    let mut second_n = second.state.len();
    let mut first_dead = first_n - first_live;
    let mut second_dead = second_n - second_live;

    if second_live > first_live || (second_live == first_live && first_dead > 0 && second_dead == 0)
    {
        std::mem::swap(&mut first, &mut second);
        std::mem::swap(&mut first_lease, &mut second_lease);
        std::mem::swap(&mut first_n, &mut second_n);
        std::mem::swap(&mut first_dead, &mut second_dead);
        std::mem::swap(&mut first_live, &mut second_live);
        std::mem::swap(&mut first_live_blossoms, &mut sec_live_blossoms);
        std::mem::swap(&mut first_live_pool, &mut sec_live_pool);
        std::mem::swap(&mut first_chunks, &mut second_chunks);
    }

    let opened_first = opened_seams(
        first.rect,
        merged_rect,
        first_lease.raw.width,
        first_lease.raw.height,
        is_torus,
    );
    let opened_second = opened_seams(
        second.rect,
        merged_rect,
        second_lease.raw.width,
        second_lease.raw.height,
        is_torus,
    );

    let new_r_len = first_live + second_live;
    let total_live_blossoms = first_live_blossoms + sec_live_blossoms;
    let total_live_pool = first_live_pool + sec_live_pool;
    let paused_total = first
        .paused_trees
        .iter()
        .filter(|pt| pt.root != NONE_U32)
        .count()
        + second
            .paused_trees
            .iter()
            .filter(|pt| pt.root != NONE_U32)
            .count();
    let seam_headroom = if paused_total == 0 {
        0
    } else {
        paused_total
            .saturating_mul(4)
            .max((new_r_len / 256).min(131_072))
            .max(64)
    };
    let span_headroom = if paused_total == 0 {
        0
    } else {
        seam_headroom.min(total_live_blossoms.max(64).saturating_add(paused_total.saturating_mul(2)))
    };
    let pool_headroom = if paused_total == 0 {
        0
    } else {
        span_headroom.saturating_mul(6)
    };
    let target_reg_cap = new_r_len + seam_headroom;

    let r_off = first_live as u32;

    let (first_map_opt, second_map_opt) = if first_dead > 0 && second_live > 0 {
        let first_ref = &first;
        let second_ref = &second;
        let fc_ref = &first_chunks.reg;
        let sc_ref = &second_chunks.reg;
        exec_join(
            executor,
            max_workers,
            || {
                let fmap = build_compact_map_exec(
                    &first_ref.state,
                    fc_ref,
                    0,
                    executor,
                    max_workers,
                );
                remap_global_nodes_with_map(&mut first_lease, first_ref, &fmap, executor, max_workers);
                Some(fmap)
            },
            || {
                if second_dead == 0 {
                    remap_global_nodes_inplace(&mut second_lease, second_ref, r_off, executor, max_workers);
                    None
                } else {
                    let smap = build_compact_map_exec(
                        &second_ref.state,
                        sc_ref,
                        r_off,
                        executor,
                        max_workers,
                    );
                    remap_global_nodes_with_map(&mut second_lease, second_ref, &smap, executor, max_workers);
                    Some(smap)
                }
            },
        )
    } else if first_dead > 0 {
        let fmap =
            build_compact_map_exec(&first.state, &first_chunks.reg, 0, executor, max_workers);
        remap_global_nodes_with_map(&mut first_lease, &first, &fmap, executor, max_workers);
        (Some(fmap), None)
    } else if second_live > 0 {
        if second_dead == 0 {
            remap_global_nodes_inplace(&mut second_lease, &second, r_off, executor, max_workers);
            (None, None)
        } else {
            let smap = build_compact_map_exec(
                &second.state,
                &second_chunks.reg,
                r_off,
                executor,
                max_workers,
            );
            remap_global_nodes_with_map(&mut second_lease, &second, &smap, executor, max_workers);
            (None, Some(smap))
        }
    } else {
        (None, None)
    };
    let merged_lease = TileLease::reunify(first_lease, second_lease);

    first.rect = merged_rect;
    first.tw_div = MagicDiv::new(merged_rect.width());
    first.num_nodes = merged_rect.num_nodes() as usize;
    first.num_defects += second.num_defects;
    first.owned_count += second.owned_count;
    first.live_blossoms = total_live_blossoms;
    first.live_pool_entries = total_live_pool;

    let first_state = std::mem::take(&mut first.state);
    let sec_state = std::mem::take(&mut second.state);

    let pool_off = first_live_pool as u32;
    let meta_off = first_live_blossoms as u32;
    let target_pool_cap = total_live_pool + pool_headroom;
    let target_span_cap = total_live_blossoms + span_headroom;

    {
        let old_first_cp = std::mem::take(&mut first.blossom_children_pool);
        let mut merged_cp = if let Some(fmap) = first_map_opt.as_deref() {
            let mut v = Vec::with_capacity(target_pool_cap);
            if first_live_pool > 0 {
                let spare = &mut v.spare_capacity_mut()[..first_live_pool];
                write_compact_blossom_children_exec(
                    spare,
                    &old_first_cp,
                    &first_state,
                    &first.leaf_node,
                    &first.compact_blossom_meta,
                    &first_chunks.pool,
                    fmap,
                    first_live_pool,
                    executor,
                    max_workers,
                );
                unsafe {
                    v.set_len(first_live_pool);
                }
            }
            drop(old_first_cp);
            v
        } else {
            debug_assert_eq!(old_first_cp.len(), first_live_pool);
            let mut v = old_first_cp;
            v.reserve_exact(sec_live_pool + pool_headroom);
            v
        };
        let old_sec_cp = std::mem::take(&mut second.blossom_children_pool);
        if second_live > 0 && sec_live_pool > 0 {
            let spare = &mut merged_cp.spare_capacity_mut()[..sec_live_pool];
            if let Some(smap) = second_map_opt.as_deref() {
                write_compact_blossom_children_exec(
                    spare,
                    &old_sec_cp,
                    &sec_state,
                    &second.leaf_node,
                    &second.compact_blossom_meta,
                    &second_chunks.pool,
                    smap,
                    sec_live_pool,
                    executor,
                    max_workers,
                );
            } else {
                debug_assert_eq!(old_sec_cp.len(), sec_live_pool);
                write_slice_map_exec(spare, &old_sec_cp, executor, max_workers, |c| c + r_off);
            }
            unsafe {
                merged_cp.set_len(total_live_pool);
            }
        }
        drop(old_sec_cp);
        shrink_vec_if_oversized(&mut merged_cp, target_pool_cap);
        first.blossom_children_pool = merged_cp;
    }

    {
        let old_first_ep = std::mem::take(&mut first.blossom_edges_pool);
        let mut merged_ep = if let Some(fmap) = first_map_opt.as_deref() {
            let mut v = Vec::with_capacity(target_pool_cap);
            if first_live_pool > 0 {
                let spare = &mut v.spare_capacity_mut()[..first_live_pool];
                write_compact_blossom_edges_exec(
                    spare,
                    &old_first_ep,
                    &first_state,
                    &first.leaf_node,
                    &first.compact_blossom_meta,
                    &first_chunks.pool,
                    fmap,
                    first_live_pool,
                    executor,
                    max_workers,
                );
                unsafe {
                    v.set_len(first_live_pool);
                }
            }
            drop(old_first_ep);
            v
        } else {
            debug_assert_eq!(old_first_ep.len(), first_live_pool);
            let mut v = old_first_ep;
            v.reserve_exact(sec_live_pool + pool_headroom);
            v
        };
        let old_sec_ep = std::mem::take(&mut second.blossom_edges_pool);
        if second_live > 0 && sec_live_pool > 0 {
            let spare = &mut merged_ep.spare_capacity_mut()[..sec_live_pool];
            if let Some(smap) = second_map_opt.as_deref() {
                write_compact_blossom_edges_exec(
                    spare,
                    &old_sec_ep,
                    &sec_state,
                    &second.leaf_node,
                    &second.compact_blossom_meta,
                    &second_chunks.pool,
                    smap,
                    sec_live_pool,
                    executor,
                    max_workers,
                );
            } else {
                debug_assert_eq!(old_sec_ep.len(), sec_live_pool);
                write_slice_map_exec(spare, &old_sec_ep, executor, max_workers, |(u, v)| {
                    (u + r_off, v + r_off)
                });
            }
            unsafe {
                merged_ep.set_len(total_live_pool);
            }
        }
        drop(old_sec_ep);
        shrink_vec_if_oversized(&mut merged_ep, target_pool_cap);
        first.blossom_edges_pool = merged_ep;
    }

    {
        let old_first_meta = std::mem::take(&mut first.compact_blossom_meta);
        let mut merged_meta = if let Some(fmap) = first_map_opt.as_deref() {
            let mut v = Vec::with_capacity(target_span_cap);
            if first_live_blossoms > 0 {
                let spare = &mut v.spare_capacity_mut()[..first_live_blossoms];
                write_compact_blossom_meta_exec(
                    spare,
                    &old_first_meta,
                    &first_state,
                    &first.leaf_node,
                    &first_chunks.blossom,
                    &first_chunks.pool,
                    fmap,
                    0,
                    first_live_blossoms,
                    executor,
                    max_workers,
                );
                unsafe {
                    v.set_len(first_live_blossoms);
                }
            }
            drop(old_first_meta);
            v
        } else {
            debug_assert_eq!(old_first_meta.len(), first_live_blossoms);
            let mut v = old_first_meta;
            v.reserve_exact(sec_live_blossoms + span_headroom);
            v
        };
        let old_sec_meta = std::mem::take(&mut second.compact_blossom_meta);
        if second_live > 0 && sec_live_blossoms > 0 {
            let spare = &mut merged_meta.spare_capacity_mut()[..sec_live_blossoms];
            if let Some(smap) = second_map_opt.as_deref() {
                write_compact_blossom_meta_exec(
                    spare,
                    &old_sec_meta,
                    &sec_state,
                    &second.leaf_node,
                    &second_chunks.blossom,
                    &second_chunks.pool,
                    smap,
                    pool_off,
                    sec_live_blossoms,
                    executor,
                    max_workers,
                );
            } else {
                debug_assert_eq!(old_sec_meta.len(), sec_live_blossoms);
                write_slice_map_exec(spare, &old_sec_meta, executor, max_workers, |m| {
                    CompactBlossomMeta {
                        start: if m.len > 0 { m.start + pool_off } else { 0 },
                        len: m.len,
                        match_my_leaf: remap_reg(m.match_my_leaf, r_off),
                    }
                });
            }
            unsafe {
                merged_meta.set_len(total_live_blossoms);
            }
        }
        drop(old_sec_meta);
        shrink_vec_if_oversized(&mut merged_meta, target_span_cap);
        first.compact_blossom_meta = merged_meta;
    }

    {
        let old_first_ln = std::mem::take(&mut first.leaf_node);
        let mut merged_ln = if first_dead > 0 {
            let mut v = Vec::with_capacity(target_reg_cap);
            if first_live > 0 {
                let spare = &mut v.spare_capacity_mut()[..first_live];
                write_compact_leaf_node_exec(
                    spare,
                    &old_first_ln,
                    &first_state,
                    &first_chunks.reg,
                    &first_chunks.blossom,
                    0,
                    first_live,
                    executor,
                    max_workers,
                );
                unsafe {
                    v.set_len(first_live);
                }
            }
            drop(old_first_ln);
            v
        } else {
            let mut v = old_first_ln;
            v.reserve_exact(second_live + seam_headroom);
            v
        };
        let old_sec_ln = std::mem::take(&mut second.leaf_node);
        if second_live > 0 {
            let spare = &mut merged_ln.spare_capacity_mut()[..second_live];
            if second_dead > 0 {
                write_compact_leaf_node_exec(
                    spare,
                    &old_sec_ln,
                    &sec_state,
                    &second_chunks.reg,
                    &second_chunks.blossom,
                    meta_off,
                    second_live,
                    executor,
                    max_workers,
                );
            } else {
                write_slice_map_exec(spare, &old_sec_ln, executor, max_workers, |v| {
                    remap_leaf_shared(v, meta_off)
                });
            }
            unsafe {
                merged_ln.set_len(new_r_len);
            }
        }
        drop(old_sec_ln);
        shrink_vec_if_oversized(&mut merged_ln, target_reg_cap);
        first.leaf_node = merged_ln;
    }

    {
        let first_mr = std::mem::take(&mut first.match_region);
        let mut merged_mr = if let Some(fmap) = first_map_opt.as_deref() {
            let mut v = Vec::with_capacity(target_reg_cap);
            let spare = &mut v.spare_capacity_mut()[..first_live];
            write_compact_map_exec(
                spare,
                &first_mr,
                &first_state,
                &first_chunks.reg,
                first_live,
                executor,
                max_workers,
                |x| remap_match_map(x, fmap),
            );
            unsafe {
                v.set_len(first_live);
            }
            drop(first_mr);
            v
        } else {
            let mut v = first_mr;
            v.reserve_exact(second_live + seam_headroom);
            v
        };
        let sec_mr = std::mem::take(&mut second.match_region);
        if second_live > 0 {
            let spare = &mut merged_mr.spare_capacity_mut()[..second_live];
            if let Some(smap) = second_map_opt.as_deref() {
                write_compact_map_exec(
                    spare,
                    &sec_mr,
                    &sec_state,
                    &second_chunks.reg,
                    second_live,
                    executor,
                    max_workers,
                    |x| remap_match_map(x, smap),
                );
            } else {
                write_slice_map_exec(spare, &sec_mr, executor, max_workers, |x| {
                    remap_match_reg(x, r_off)
                });
            }
            unsafe {
                merged_mr.set_len(new_r_len);
            }
        }
        drop(sec_mr);
        shrink_vec_if_oversized(&mut merged_mr, target_reg_cap);
        first.match_region = merged_mr;
    }

    first.parent_blossom = merge_demand_zero_opt_reg_exec(
        std::mem::take(&mut first.parent_blossom),
        first_n,
        first_dead,
        &first_state,
        &first_chunks.reg,
        first_map_opt.as_deref(),
        first_live,
        std::mem::take(&mut second.parent_blossom),
        second_n,
        second_dead,
        &sec_state,
        &second_chunks.reg,
        second_map_opt.as_deref(),
        second_live,
        r_off,
        target_reg_cap,
        executor,
        max_workers,
    );

    first.uf_parent = merge_demand_zero_opt_reg_exec(
        std::mem::take(&mut first.uf_parent),
        first_n,
        first_dead,
        &first_state,
        &first_chunks.reg,
        first_map_opt.as_deref(),
        first_live,
        std::mem::take(&mut second.uf_parent),
        second_n,
        second_dead,
        &sec_state,
        &second_chunks.reg,
        second_map_opt.as_deref(),
        second_live,
        r_off,
        target_reg_cap,
        executor,
        max_workers,
    );

    if let Some(fmap) = first_map_opt.as_deref() {
        remap_paused_trees_with_map(&mut first.paused_trees, fmap);
    }
    if second_live > 0 {
        if let Some(smap) = second_map_opt.as_deref() {
            remap_paused_trees_with_map(&mut second.paused_trees, smap);
        } else {
            remap_paused_trees_add(&mut second.paused_trees, r_off);
        }
    }
    drop(first_map_opt);
    drop(second_map_opt);

    first.uf_offset = merge_demand_zero_i32_exec(
        std::mem::take(&mut first.uf_offset),
        first_n,
        first_dead,
        &first_state,
        &first_chunks.reg,
        first_live,
        std::mem::take(&mut second.uf_offset),
        second_n,
        second_dead,
        &sec_state,
        &second_chunks.reg,
        second_live,
        target_reg_cap,
        executor,
        max_workers,
    );

    let merge_wide_ro =
        !first.radius_offset_wide.is_empty() || !second.radius_offset_wide.is_empty();
    if merge_wide_ro {
        first.materialize_radius_wide();
        second.materialize_radius_wide();
    }
    first.radius_offset = merge_dense_copy_field_exec(
        std::mem::take(&mut first.radius_offset),
        first_dead,
        &first_state,
        &first_chunks.reg,
        first_live,
        std::mem::take(&mut second.radius_offset),
        second_dead,
        &sec_state,
        &second_chunks.reg,
        second_live,
        seam_headroom,
        executor,
        max_workers,
    );
    if merge_wide_ro {
        first.radius_offset_wide = merge_dense_copy_field_exec(
            std::mem::take(&mut first.radius_offset_wide),
            first_dead,
            &first_state,
            &first_chunks.reg,
            first_live,
            std::mem::take(&mut second.radius_offset_wide),
            second_dead,
            &sec_state,
            &second_chunks.reg,
            second_live,
            seam_headroom,
            executor,
            max_workers,
        );
    }

    first.owned_head = merge_dense_copy_field_exec(
        std::mem::take(&mut first.owned_head),
        first_dead,
        &first_state,
        &first_chunks.reg,
        first_live,
        std::mem::take(&mut second.owned_head),
        second_dead,
        &sec_state,
        &second_chunks.reg,
        second_live,
        seam_headroom,
        executor,
        max_workers,
    );

    {
        let mut merged_state = if first_dead == 0 {
            let mut v = first_state;
            v.reserve_exact(second_live + seam_headroom);
            v
        } else {
            let mut v = Vec::with_capacity(target_reg_cap);
            let spare = &mut v.spare_capacity_mut()[..first_live];
            write_compact_copy_exec(
                spare,
                &first_state,
                &first_state,
                &first_chunks.reg,
                first_live,
                executor,
                max_workers,
            );
            unsafe {
                v.set_len(first_live);
            }
            drop(first_state);
            v
        };
        if second_live > 0 {
            let spare = &mut merged_state.spare_capacity_mut()[..second_live];
            if second_dead == 0 {
                write_slice_copy_exec(spare, &sec_state, executor, max_workers);
            } else {
                write_compact_copy_exec(
                    spare,
                    &sec_state,
                    &sec_state,
                    &second_chunks.reg,
                    second_live,
                    executor,
                    max_workers,
                );
            }
            unsafe {
                merged_state.set_len(new_r_len);
            }
        }
        drop(sec_state);
        shrink_vec_if_oversized(&mut merged_state, target_reg_cap);
        first.state = merged_state;
    }
    drop(first_chunks);
    drop(second_chunks);

    merge_remapped_paused_trees(
        &mut first,
        opened_first,
        std::mem::take(&mut second.paused_trees),
        opened_second,
    );

    if !first.paused_trees.is_empty() {
        first.tree_slot = vec![NO_TREE_SLOT; target_reg_cap];
    }
    first.unreclaimed_dead_blossoms = 0;
    first.unreclaimed_dead_pool_entries = 0;
    first.shrink_gen_counter = first.shrink_gen_counter.max(second.shrink_gen_counter);
    first.lca_epoch = first.lca_epoch.max(second.lca_epoch);
    first.gc_runs += second.gc_runs;
    first.peak_tree_slots = first.peak_tree_slots.max(second.peak_tree_slots);

    first.stats.dist1_prematched_pairs += second.stats.dist1_prematched_pairs;
    first.stats.blossoms_created += second.stats.blossoms_created;
    first.stats.blossoms_expanded += second.stats.blossoms_expanded;
    first.stats.augmentations += second.stats.augmentations;
    first.stats.tile_merge_rounds = first
        .stats
        .tile_merge_rounds
        .max(second.stats.tile_merge_rounds)
        + 1;

    Ok((first, merged_lease))
}

#[inline]
const fn apply_opened_seam(mask: u8, opened: u8) -> u8 {
    if mask == SEAM_ALL || (mask & opened) != 0 {
        SEAM_ALL
    } else {
        mask
    }
}

fn merge_remapped_paused_trees(
    dst: &mut TileArena,
    opened_first: u8,
    second_paused: Vec<PausedTree>,
    opened_second: u8,
) {
    let first_paused = std::mem::take(&mut dst.paused_trees);
    let mut merged = Vec::with_capacity(first_paused.len() + second_paused.len());

    let mut push_list = |list: Vec<PausedTree>, opened: u8| {
        for mut pt in list {
            if pt.root == NONE_U32 {
                continue;
            }
            let ri = pt.root as usize;
            if dst.match_region[ri] == NONE_U32
                && dst.parent_blossom[ri] == 0
                && dst.state[ri] != STATE_DEAD
            {
                if !pt.members.is_empty() {
                    let valid = pt.intact
                        && pt.members.iter().all(|m| {
                            let mi = m.region() as usize;
                            dst.parent_blossom[mi] == 0 && dst.state[mi] == STATE_FROZEN
                        });
                    if valid {
                        pt.blocking_seam_mask = apply_opened_seam(pt.blocking_seam_mask, opened);
                        merged.push(pt);
                    } else {
                        merged.push(PausedTree {
                            root: pt.root,
                            intact: false,
                            blocking_seam_mask: SEAM_ALL,
                            members: Vec::new(),
                        });
                    }
                } else {
                    pt.intact = false;
                    pt.blocking_seam_mask = apply_opened_seam(pt.blocking_seam_mask, opened);
                    merged.push(pt);
                }
            }
        }
    };

    push_list(first_paused, opened_first);
    push_list(second_paused, opened_second);
    dst.paused_trees = merged;
}

pub(crate) fn resume_merged_arena_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &mut S,
) -> Result<(), WarpError> {
    if arena.paused_trees.is_empty() {
        return Ok(());
    }

    let to_resume = std::mem::take(&mut arena.paused_trees);
    let mut kept_paused: Vec<PausedTree> = Vec::new();
    let mut to_activate: Vec<PausedTree> = Vec::new();
    let has_slots = !arena.tree_slot.is_empty();

    for pt in to_resume {
        if pt.root == NONE_U32 {
            continue;
        }
        let ri = pt.root as usize;
        if arena.match_region[ri] != NONE_U32
            || arena.parent_blossom[ri] != 0
            || arena.state[ri] != STATE_FROZEN
            || (has_slots && !is_no_tree_slot(arena.tree_slot[ri]))
        {
            continue;
        }
        let members_intact = if pt.members.is_empty() {
            true
        } else {
            pt.intact
                && pt.members.iter().all(|m| {
                    let mi = m.region() as usize;
                    arena.parent_blossom[mi] == 0
                        && arena.state[mi] == STATE_FROZEN
                        && (!has_slots || is_no_tree_slot(arena.tree_slot[mi]))
                })
        };

        if pt.blocking_seam_mask != SEAM_ALL && members_intact {
            kept_paused.push(pt);
        } else {
            to_activate.push(pt);
        }
    }

    if to_activate.is_empty() {
        arena.paused_trees = kept_paused;
        return Ok(());
    }

    if UNIT_WEIGHT {
        if arena.edge_queue.is_empty() && arena.edge_queue.radix() != 4 {
            arena.edge_queue = CircularBucketQueue::new(4);
        }
        if arena.seam_queue.is_empty() && arena.seam_queue.radix() != 4 {
            arena.seam_queue = CircularBucketQueue::new(4);
        }
    }

    arena.ensure_tree_slot_len();
    for pt in kept_paused {
        let new_pidx = arena.paused_trees.len() as u32;
        let paused_tag = PAUSED_TAG | new_pidx;
        arena.set_tree_slot(pt.root, paused_tag);
        for m in &pt.members {
            arena.set_tree_slot(m.region(), paused_tag);
        }
        arena.paused_trees.push(pt);
    }

    let allow_wrap_x = IS_TORUS && arena.rect.x0 == 0 && arena.rect.x1 == grid.width();
    let allow_wrap_y = IS_TORUS && arena.rect.y0 == 0 && arena.rect.y1 == grid.height();

    let start_time = if UNIT_WEIGHT { 1 } else { 0 };
    arena.edge_queue.advance_to(start_time);
    arena.shrink_queue.advance_to(start_time);
    arena.seam_queue.advance_to(start_time);

    let multi_count = to_activate
        .iter()
        .filter(|pt| pt.intact && pt.members.len() > 1)
        .count();
    arena.reserve_trees(multi_count);
    let mut plus_regions: Vec<u32> = Vec::with_capacity(to_activate.len());
    let mut minus_regions: Vec<u32> = Vec::new();
    let mut unmatched_trees = 0u32;

    for pt in to_activate {
        let ri = pt.root as usize;
        if arena.match_region[ri] != NONE_U32
            || arena.parent_blossom[ri] != 0
            || arena.state[ri] != STATE_FROZEN
            || !is_no_tree_slot(arena.tree_slot[ri])
        {
            continue;
        }
        let can_restore_full = pt.intact
            && pt.members.len() > 1
            && pt.members.iter().all(|m| {
                let mi = m.region() as usize;
                arena.parent_blossom[mi] == 0
                    && arena.state[mi] == STATE_FROZEN
                    && is_no_tree_slot(arena.tree_slot[mi])
            });

        if can_restore_full {
            let tid = arena.register_tree(pt.root);
            for m in pt.members {
                let mr = m.region();
                let slot = arena.ensure_tree_slot(mr);
                arena.tree_slots[slot].tree_id = tid;
                arena.tree_slots[slot].parent_my_leaf = m.parent_my_leaf;
                arena.tree_slots[slot].parent_peer_leaf = m.parent_peer_leaf;
                arena.add_to_tree_list(tid, mr);
                if m.was_plus() {
                    arena.set_region_state_mode::<UNIT_WEIGHT>(mr, STATE_PLUS, start_time)?;
                    plus_regions.push(mr);
                } else {
                    arena.set_region_state_mode::<UNIT_WEIGHT>(mr, STATE_MINUS, start_time)?;
                    minus_regions.push(mr);
                }
            }
        } else {
            arena.tree_slot[ri] = SINGLETON_TREE_TAG;
            arena.set_region_state_mode::<UNIT_WEIGHT>(pt.root, STATE_PLUS, start_time)?;
            plus_regions.push(pt.root);
        }
        unmatched_trees += 1;
    }

    if unmatched_trees == 0 {
        return Ok(());
    }

    for r in minus_regions {
        schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, r, start_time)?;
    }

    for r in plus_regions {
        schedule_region_as_plus_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            start_time,
        )?;
    }

    run_blossom_loop_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
        grid,
        edge_weights,
        arena,
        backing,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )?;
    arena.release_ephemeral_buffers();
    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_blossom_loop<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    start_time: i32,
    unmatched_trees: u32,
) -> Result<(), WarpError> {
    if grid.num_nodes() > MAX_EDGE_EVENT_NODES {
        return Err(WarpError::InvalidDimensions);
    }
    let mut backing = LocalNodeBacking;
    run_blossom_loop_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
        grid,
        edge_weights,
        arena,
        &mut backing,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_blossom_loop_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &mut S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    start_time: i32,
    mut unmatched_trees: u32,
) -> Result<(), WarpError> {
    arena.ensure_tree_slot_len();
    let mut time = start_time;

    while unmatched_trees > 0 {
        let t_edge = arena.edge_queue.peek_next_time(time);
        let t_shrink = arena.shrink_queue.peek_next_time(time);
        let t_seam = arena.seam_queue.peek_next_time(time);
        let mut next_t: Option<i32> = None;
        for cand in [t_edge, t_shrink, t_seam].into_iter().flatten() {
            next_t = Some(next_t.map_or(cand, |cur| cur.min(cand)));
        }
        let Some(t) = next_t else {
            return Err(WarpError::CertificateInvalid);
        };
        time = t;
        arena.edge_queue.advance_to(time);
        arena.shrink_queue.advance_to(time);
        arena.seam_queue.advance_to(time);

        while unmatched_trees > 0 {
            if let Some(packed) = arena.shrink_queue.pop_at(time) {
                handle_shrink_event_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                    grid,
                    edge_weights,
                    arena,
                    backing,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                )?;
                if arena.should_gc_dead_blossoms() {
                    arena.gc_dead_blossoms_mode::<UNIT_WEIGHT>()?;
                }
            } else if let Some(packed) = arena.edge_queue.pop_at(time) {
                handle_edge_event_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                    grid,
                    edge_weights,
                    arena,
                    backing,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                    &mut unmatched_trees,
                )?;
            } else if let Some(packed) = arena.seam_queue.pop_at(time) {
                handle_seam_event_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                    grid,
                    edge_weights,
                    arena,
                    backing,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                    &mut unmatched_trees,
                )?;
            } else {
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn schedule_outgoing_vertex_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    u: u32,
    time: i32,
) -> Result<(), WarpError> {
    schedule_outgoing_vertex_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, LocalNodeBacking>(
        grid,
        edge_weights,
        arena,
        &LocalNodeBacking,
        allow_wrap_x,
        allow_wrap_y,
        u,
        time,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn schedule_outgoing_vertex_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    u: u32,
    time: i32,
) -> Result<(), WarpError> {
    let (ru, ex_u) = arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, u, time)?;
    debug_assert!(ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS);
    let rect = arena.rect;
    let gw = grid.width();
    let gh = grid.height();
    let (gy, gx) = backing.divmod_global_xy(grid, arena, u);

    for dir in 0..4u8 {
        match backing.step_xy::<IS_TORUS>(rect, gw, gh, allow_wrap_x, allow_wrap_y, u, gx, gy, dir)
        {
            TileStep::Interior(v) => {
                let (rv, ex_v) =
                    arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, v, time)?;
                if rv == ru {
                    continue;
                }
                let w_2x = global_dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                    grid,
                    gx,
                    gy,
                    dir,
                    edge_weights,
                );
                if rv == NONE_U32 {
                    let dt = w_2x - ex_u;
                    debug_assert!(dt >= 0);
                    let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
                    arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
                } else {
                    let sv = arena.state[rv as usize];
                    if sv == STATE_FROZEN {
                        let dt = w_2x - ex_u - ex_v;
                        debug_assert!(dt >= 0);
                        let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
                        arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
                    } else if sv == STATE_PLUS {
                        let slack = w_2x - ex_u - ex_v;
                        debug_assert!(slack >= 0 && (slack & 1) == 0);
                        let ev_t = checked_event_time::<UNIT_WEIGHT>(time, slack >> 1)?;
                        arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
                    }
                }
            }
            TileStep::SeamBarrier => {
                let cap = global_seam_cap_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                    grid,
                    gx,
                    gy,
                    dir,
                    edge_weights,
                );
                let dt = cap - ex_u;
                debug_assert!(dt >= 0);
                let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
                arena.seam_queue.push(ev_t, pack_edge_event(u, dir));
            }
            TileStep::NoEdge => {}
        }
    }

    if OPEN_BOUNDARY && is_global_perimeter_xy(gw, gh, gx, gy) {
        let w_2x = global_dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
            grid,
            gx,
            gy,
            DIR_BOUNDARY,
            edge_weights,
        );
        let dt = w_2x - ex_u;
        debug_assert!(dt >= 0);
        let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
        arena.edge_queue.push(ev_t, pack_edge_event(u, DIR_BOUNDARY));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn schedule_region_as_plus_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    root_r: u32,
    time: i32,
) -> Result<(), WarpError> {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            schedule_outgoing_vertex_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                v,
                time,
            )?;
            v = backing.vert_next(arena, v);
        }
        if arena.is_blossom(r) {
            let (start, len) = arena.blossom_span_of(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn notify_plus_neighbors_of_frozen_region_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    root_r: u32,
    time: i32,
) -> Result<(), WarpError> {
    let rect = arena.rect;
    let gw = grid.width();
    let gh = grid.height();
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let (_, ex_v) = arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, v, time)?;
            let (gy, gx) = backing.divmod_global_xy(grid, arena, v);
            for dir in 0..4u8 {
                if let TileStep::Interior(u) = backing.step_xy::<IS_TORUS>(
                    rect,
                    gw,
                    gh,
                    allow_wrap_x,
                    allow_wrap_y,
                    v,
                    gx,
                    gy,
                    dir,
                ) {
                    let (ru, ex_u) =
                        arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, u, time)?;
                    if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                        let opp = opposite_dir(dir);
                        let w_2x = global_dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                            grid,
                            gx,
                            gy,
                            dir,
                            edge_weights,
                        );
                        let dt = w_2x - ex_u - ex_v;
                        debug_assert!(dt >= 0);
                        let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
                        arena.edge_queue.push(ev_t, pack_edge_event(u, opp));
                    }
                }
            }
            v = backing.vert_next(arena, v);
        }
        if arena.is_blossom(r) {
            let (start, len) = arena.blossom_span_of(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
    Ok(())
}

#[inline]
fn schedule_shrink_event_with_backing<const UNIT_WEIGHT: bool, S: NodeBacking>(
    arena: &mut TileArena,
    backing: &S,
    r: u32,
    time: i32,
) -> Result<(), WarpError> {
    let ri = r as usize;
    debug_assert_eq!(arena.state[ri], STATE_MINUS);
    let head = arena.owned_head[ri];
    let cur_r = arena.current_radius_mode::<UNIT_WEIGHT>(r, time)?;
    let dt = if head != NONE_U32 && head != arena.leaf_node[ri] {
        if UNIT_WEIGHT {
            backing.frozen_excess(arena, head) + cur_r
        } else {
            backing
                .frozen_excess(arena, head)
                .checked_add(cur_r)
                .ok_or(WarpError::WeightOverflow)?
        }
    } else {
        cur_r
    };
    debug_assert!(dt >= 0);
    let slot = arena.tree_slot[ri];
    let gen = arena.tree_slots[real_tree_slot_index(slot)].shrink_gen;
    let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
    arena.shrink_queue.push(ev_t, pack_shrink_event(r, gen));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_shrink_event_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &mut S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u64,
    time: i32,
) -> Result<(), WarpError> {
    let (r, gen) = unpack_shrink_event(packed);
    let ri = r as usize;
    if ri >= arena.state.len() || arena.state[ri] != STATE_MINUS || arena.parent_blossom[ri] != 0 {
        return Ok(());
    }
    let slot = arena.tree_slot[ri];
    if !is_real_tree_slot(slot)
        || arena.tree_slots[real_tree_slot_index(slot)].shrink_gen != gen
    {
        return Ok(());
    }
    let si = real_tree_slot_index(slot);

    let head = arena.owned_head[ri];
    if head != NONE_U32 && head != arena.leaf_node[ri] {
        debug_assert_eq!(
            i64::from(backing.frozen_excess(arena, head))
                + arena.current_radius_i64(r, time).expect("valid radius"),
            0
        );
        let next_v = backing.vert_next(arena, head);
        arena.owned_head[ri] = next_v;
        backing.set_vert_next(arena, head, NONE_U32);
        backing.set_owner(arena, head, NONE_U32);
        backing.set_source_leaf(arena, head, NONE_U32);
        backing.set_frozen_excess(arena, head, 0);
        arena.owned_count = arena.owned_count.saturating_sub(1);

        let rect = arena.rect;
        let gw = grid.width();
        let gh = grid.height();
        let (gy, gx) = backing.divmod_global_xy(grid, arena, head);
        for dir in 0..4u8 {
            if let TileStep::Interior(u) = backing.step_xy::<IS_TORUS>(
                rect,
                gw,
                gh,
                allow_wrap_x,
                allow_wrap_y,
                head,
                gx,
                gy,
                dir,
            ) {
                let (ru, ex_u) =
                    arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, u, time)?;
                if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                    let opp = opposite_dir(dir);
                    let w_2x = global_dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                        grid,
                        gx,
                        gy,
                        dir,
                        edge_weights,
                    );
                    let dt = w_2x - ex_u;
                    debug_assert!(dt >= 0);
                    let ev_t = checked_event_time::<UNIT_WEIGHT>(time, dt)?;
                    arena.edge_queue.push(ev_t, pack_edge_event(u, opp));
                }
            }
        }

        let next_gen = arena.next_shrink_gen();
        arena.tree_slots[si].shrink_gen = next_gen;
        schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, r, time)?;
        return Ok(());
    }

    debug_assert_eq!(arena.current_radius_i64(r, time).expect("valid radius"), 0);
    if arena.is_blossom(r) {
        expand_blossom_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        )?;
        arena.stats.blossoms_expanded += 1;
    } else {
        let u_reg = arena.match_region[ri];
        let w_reg = arena.tree_parent_top_mode::<UNIT_WEIGHT>(r)?;
        let leaf_u = arena.match_peer_leaf_of(r);
        let leaf_w = arena.parent_peer_leaf_of(r);
        shrink_blossom_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            u_reg,
            w_reg,
            leaf_u,
            leaf_w,
            time,
        )?;
        arena.stats.blossoms_created += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_seam_event_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u32,
    time: i32,
    unmatched_trees: &mut u32,
) -> Result<(), WarpError> {
    let (u, dir) = unpack_edge_event(packed);
    let (ru, ex_u) = arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, u, time)?;
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return Ok(());
    }

    let (gy, gx) = backing.divmod_global_xy(grid, arena, u);
    let cap = global_seam_cap_2x_xy::<IS_TORUS, UNIT_WEIGHT>(grid, gx, gy, dir, edge_weights);
    if ex_u < cap {
        let ev_t = checked_event_time::<UNIT_WEIGHT>(time, cap - ex_u)?;
        arena.seam_queue.push(ev_t, packed);
        return Ok(());
    }
    debug_assert_eq!(ex_u, cap);

    let blocking_seam_mask = seam_bit_for_dir(dir);
    *unmatched_trees -= 1;
    let skip_notify = *unmatched_trees == 0;
    if arena.is_singleton_tree(ru) {
        pause_singleton_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            ru,
            blocking_seam_mask,
            skip_notify,
            time,
        )?;
    } else {
        let tid = arena.tree_id_of(ru);
        debug_assert!(arena.tree_root_region[tid as usize] != NONE_U32);
        pause_tree_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            tid,
            blocking_seam_mask,
            skip_notify,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_edge_event_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &mut S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u32,
    time: i32,
    unmatched_trees: &mut u32,
) -> Result<(), WarpError> {
    let (u, dir) = unpack_edge_event(packed);
    let (ru, ex_u) = arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, u, time)?;
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return Ok(());
    }

    let rect = arena.rect;
    let (gy, gx) = backing.divmod_global_xy(grid, arena, u);
    let w_2x = global_dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(grid, gx, gy, dir, edge_weights);

    if OPEN_BOUNDARY && dir == DIR_BOUNDARY {
        if ex_u < w_2x {
            let ev_t = checked_event_time::<UNIT_WEIGHT>(time, w_2x - ex_u)?;
            arena.edge_queue.push(ev_t, pack_edge_event(u, DIR_BOUNDARY));
            return Ok(());
        }
        debug_assert_eq!(ex_u, w_2x);
        let leaf_u = backing.source_leaf(arena, u);
        *unmatched_trees -= 1;
        let skip_notify = *unmatched_trees == 0;
        augment_to_boundary_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            ru,
            leaf_u,
            skip_notify,
            time,
        )?;
        arena.stats.augmentations += 1;
        return Ok(());
    }

    let TileStep::Interior(v) = backing.step_xy::<IS_TORUS>(
        rect,
        grid.width(),
        grid.height(),
        allow_wrap_x,
        allow_wrap_y,
        u,
        gx,
        gy,
        dir,
    ) else {
        return Ok(());
    };
    let (rv, ex_v) = arena.vertex_top_and_excess_mode::<UNIT_WEIGHT, S>(backing, v, time)?;
    if rv == ru {
        return Ok(());
    }

    if rv == NONE_U32 {
        if ex_u < w_2x {
            let ev_t = checked_event_time::<UNIT_WEIGHT>(time, w_2x - ex_u)?;
            arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
            return Ok(());
        }
        debug_assert_eq!(ex_u, w_2x);
        let cur_r = arena.current_radius_mode::<UNIT_WEIGHT>(ru, time)?;
        let src_u = backing.source_leaf(arena, u);
        backing.set_owner(arena, v, ru);
        backing.set_source_leaf(arena, v, src_u);
        backing.set_frozen_excess(arena, v, -cur_r);
        let old_head = arena.owned_head[ru as usize];
        backing.set_vert_next(arena, v, old_head);
        arena.owned_head[ru as usize] = v;
        arena.owned_count += 1;
        schedule_outgoing_vertex_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            v,
            time,
        )?;
        return Ok(());
    }

    let sv = arena.state[rv as usize];
    if sv == STATE_MINUS {
        return Ok(());
    }

    let slack = w_2x - ex_u - ex_v;
    if slack > 0 {
        if sv == STATE_FROZEN {
            let ev_t = checked_event_time::<UNIT_WEIGHT>(time, slack)?;
            arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
        } else {
            debug_assert_eq!(slack & 1, 0);
            let ev_t = checked_event_time::<UNIT_WEIGHT>(time, slack >> 1)?;
            arena.edge_queue.push(ev_t, pack_edge_event(u, dir));
        }
        return Ok(());
    }
    debug_assert_eq!(slack, 0);

    let leaf_u = backing.source_leaf(arena, u);
    let leaf_v = backing.source_leaf(arena, v);

    if sv == STATE_FROZEN {
        let mv = arena.match_region[rv as usize];
        if mv == NONE_U32 || (OPEN_BOUNDARY && mv == BOUNDARY_SENTINEL) {
            *unmatched_trees -= 1;
            let skip_notify = *unmatched_trees == 0;
            augment_into_frozen_endpoint_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                leaf_u,
                rv,
                leaf_v,
                skip_notify,
                time,
            )?;
            arena.stats.augmentations += 1;
        } else {
            grow_tree_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
            )?;
        }
    } else if !arena.same_active_tree(ru, rv) {
        *unmatched_trees -= 2;
        let skip_notify = *unmatched_trees == 0;
        augment_two_trees_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            ru,
            leaf_u,
            rv,
            leaf_v,
            skip_notify,
            time,
        )?;
        arena.stats.augmentations += 1;
    } else {
        shrink_blossom_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            ru,
            rv,
            leaf_u,
            leaf_v,
            time,
        )?;
        arena.stats.blossoms_created += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grow_tree_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    plus_r: u32,
    plus_leaf: u32,
    frozen_r: u32,
    frozen_leaf: u32,
    time: i32,
) -> Result<(), WarpError> {
    let tid = arena.ensure_real_tree_for_plus(plus_r);
    let fi = frozen_r as usize;
    let mate_r = arena.match_region[fi];
    debug_assert!(mate_r != NONE_U32 && mate_r != BOUNDARY_SENTINEL);

    let f_slot = arena.ensure_tree_slot(frozen_r);
    arena.tree_slots[f_slot].tree_id = tid;
    arena.tree_slots[f_slot].parent_my_leaf = frozen_leaf;
    arena.tree_slots[f_slot].parent_peer_leaf = plus_leaf;
    arena.set_region_state_mode::<UNIT_WEIGHT>(frozen_r, STATE_MINUS, time)?;
    arena.add_to_tree_list(tid, frozen_r);
    schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, frozen_r, time)?;

    let m_my_leaf = arena.match_my_leaf_of(mate_r);
    let m_peer_leaf = arena.match_my_leaf_of(frozen_r);
    let m_slot = arena.ensure_tree_slot(mate_r);
    arena.tree_slots[m_slot].tree_id = tid;
    arena.tree_slots[m_slot].parent_my_leaf = m_my_leaf;
    arena.tree_slots[m_slot].parent_peer_leaf = m_peer_leaf;
    arena.set_region_state_mode::<UNIT_WEIGHT>(mate_r, STATE_PLUS, time)?;
    arena.add_to_tree_list(tid, mate_r);
    schedule_region_as_plus_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
        grid,
        edge_weights,
        arena,
        backing,
        allow_wrap_x,
        allow_wrap_y,
        mate_r,
        time,
    )
}

#[inline]
fn rebase_blossom_tiled(arena: &mut TileArena, root_b: u32, root_leaf: u32) {
    if !arena.is_blossom(root_b) {
        return;
    }
    rebase_blossom_tiled_slow(arena, root_b, root_leaf);
}

fn rebase_blossom_tiled_slow(arena: &mut TileArena, root_b: u32, root_leaf: u32) {
    arena.rebase_stack.clear();
    arena.rebase_stack.push((root_b, root_leaf));

    while let Some((b, new_base_leaf)) = arena.rebase_stack.pop() {
        if !arena.is_blossom(b) {
            continue;
        }
        let target_child = arena.direct_child_containing(b, new_base_leaf);
        let (start, len) = arena.blossom_span_of(b);
        let s = start as usize;
        let l = len as usize;
        let mut j = 0usize;
        while j < l {
            if arena.blossom_children_pool[s + j] == target_child {
                break;
            }
            j += 1;
        }
        debug_assert!(j < l);
        if j != 0 {
            arena.blossom_children_pool[s..s + l].rotate_left(j);
            arena.blossom_edges_pool[s..s + l].rotate_left(j);
            let mut i = 1usize;
            while i < l {
                let c1 = arena.blossom_children_pool[s + i];
                let c2 = arena.blossom_children_pool[s + i + 1];
                let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
                if arena.is_blossom(c1) {
                    arena.rebase_stack.push((c1, u_leaf));
                }
                if arena.is_blossom(c2) {
                    arena.rebase_stack.push((c2, v_leaf));
                }
                i += 2;
            }
        }
        let base_c = arena.blossom_children_pool[s];
        if arena.is_blossom(base_c) {
            arena.rebase_stack.push((base_c, new_base_leaf));
        }
    }
}

fn augment_tree_path_tiled<const UNIT_WEIGHT: bool>(
    arena: &mut TileArena,
    start_plus: u32,
    init_mate: u32,
    init_my_leaf: u32,
) -> Result<(), WarpError> {
    let mut cur = start_plus;
    let mut new_mate = init_mate;
    let mut my_leaf = init_my_leaf;

    loop {
        let ci = cur as usize;
        let old_mate = arena.match_region[ci];
        arena.match_region[ci] = new_mate;
        arena.set_match_my_leaf(cur, my_leaf);
        rebase_blossom_tiled(arena, cur, my_leaf);

        if old_mate == NONE_U32 {
            break;
        }
        let oi = old_mate as usize;
        let next_plus = arena.tree_parent_top_mode::<UNIT_WEIGHT>(old_mate)?;
        let om_leaf = arena.parent_my_leaf_of(old_mate);
        let np_leaf = arena.parent_peer_leaf_of(old_mate);
        arena.match_region[oi] = next_plus;
        arena.set_match_my_leaf(old_mate, om_leaf);
        rebase_blossom_tiled(arena, old_mate, om_leaf);

        new_mate = old_mate;
        my_leaf = np_leaf;
        cur = next_plus;
    }
    Ok(())
}

fn freeze_tree_collect_regions<const UNIT_WEIGHT: bool>(
    arena: &mut TileArena,
    tid: u32,
    collect: bool,
    time: i32,
) -> Result<(), WarpError> {
    let ti = tid as usize;
    arena.tree_root_region[ti] = NONE_U32;
    let mut cur = arena.tree_head[ti];
    arena.tree_head[ti] = NONE_U32;

    while cur != NONE_U32 {
        let ci = cur as usize;
        let slot = arena.tree_slot[ci];
        if !is_real_tree_slot(slot)
            || arena.tree_slots[real_tree_slot_index(slot)].in_tree_list != tid
        {
            break;
        }
        let next = arena.tree_slots[real_tree_slot_index(slot)].tree_next;
        if arena.parent_blossom[ci] == 0 && arena.state[ci] != STATE_DEAD {
            arena.set_region_state_mode::<UNIT_WEIGHT>(cur, STATE_FROZEN, time)?;
            if collect {
                arena.requeue_regions.push(cur);
            }
        }
        arena.release_tree_slot(cur, NO_TREE_SLOT);
        cur = next;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn freeze_tree_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    tid: u32,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    arena.requeue_regions.clear();
    freeze_tree_collect_regions::<UNIT_WEIGHT>(arena, tid, !skip_notify, time)?;

    if !skip_notify {
        let n_req = arena.requeue_regions.len();
        for idx in 0..n_req {
            let r = arena.requeue_regions[idx];
            notify_plus_neighbors_of_frozen_region_with_backing::<
                IS_TORUS,
                OPEN_BOUNDARY,
                UNIT_WEIGHT,
                S,
            >(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                r,
                time,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pause_tree_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    tid: u32,
    blocking_seam_mask: u8,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    let ti = tid as usize;
    let root_r = arena.tree_root_region[ti];
    arena.tree_root_region[ti] = NONE_U32;
    arena.requeue_regions.clear();
    let paused_idx = arena.paused_trees.len() as u32;
    let paused_tag = PAUSED_TAG | paused_idx;
    let mut members: Vec<PausedTreeMember> = Vec::new();
    let mut cur = arena.tree_head[ti];
    arena.tree_head[ti] = NONE_U32;

    while cur != NONE_U32 {
        let ci = cur as usize;
        let slot = arena.tree_slot[ci];
        if !is_real_tree_slot(slot)
            || arena.tree_slots[real_tree_slot_index(slot)].in_tree_list != tid
        {
            break;
        }
        let si = real_tree_slot_index(slot);
        let next = arena.tree_slots[si].tree_next;
        if arena.parent_blossom[ci] == 0 && arena.state[ci] != STATE_DEAD {
            let was_plus = arena.state[ci] == STATE_PLUS;
            let par_top = arena.tree_parent_top_mode::<UNIT_WEIGHT>(cur)?;
            let (pml, ppl) = if par_top != NONE_U32 {
                let s = &arena.tree_slots[si];
                (s.parent_my_leaf, s.parent_peer_leaf)
            } else {
                (NONE_U32, NONE_U32)
            };
            members.push(PausedTreeMember::new(cur, was_plus, par_top, pml, ppl));
            arena.set_region_state_mode::<UNIT_WEIGHT>(cur, STATE_FROZEN, time)?;
            arena.release_tree_slot(cur, paused_tag);
            if !skip_notify {
                arena.requeue_regions.push(cur);
            }
        } else {
            arena.release_tree_slot(cur, NO_TREE_SLOT);
        }
        cur = next;
    }

    arena.paused_trees.push(PausedTree {
        root: root_r,
        intact: true,
        blocking_seam_mask,
        members,
    });

    if !skip_notify {
        let n_req = arena.requeue_regions.len();
        for idx in 0..n_req {
            let r = arena.requeue_regions[idx];
            notify_plus_neighbors_of_frozen_region_with_backing::<
                IS_TORUS,
                OPEN_BOUNDARY,
                UNIT_WEIGHT,
                S,
            >(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                r,
                time,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn freeze_singleton_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r: u32,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    debug_assert_eq!(arena.tree_slot[r as usize], SINGLETON_TREE_TAG);
    arena.set_region_state_mode::<UNIT_WEIGHT>(r, STATE_FROZEN, time)?;
    arena.set_tree_slot(r, NO_TREE_SLOT);
    if !skip_notify {
        notify_plus_neighbors_of_frozen_region_with_backing::<
            IS_TORUS,
            OPEN_BOUNDARY,
            UNIT_WEIGHT,
            S,
        >(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pause_singleton_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r: u32,
    blocking_seam_mask: u8,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    debug_assert_eq!(arena.tree_slot[r as usize], SINGLETON_TREE_TAG);
    let paused_idx = arena.paused_trees.len() as u32;
    let paused_tag = PAUSED_TAG | paused_idx;
    arena.set_region_state_mode::<UNIT_WEIGHT>(r, STATE_FROZEN, time)?;
    arena.tree_slot[r as usize] = paused_tag;
    arena.paused_trees.push(PausedTree {
        root: r,
        intact: false,
        blocking_seam_mask,
        members: Vec::new(),
    });
    if !skip_notify {
        notify_plus_neighbors_of_frozen_region_with_backing::<
            IS_TORUS,
            OPEN_BOUNDARY,
            UNIT_WEIGHT,
            S,
        >(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn augment_two_trees_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    r2: u32,
    leaf2: u32,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    let s1 = arena.tree_slot[r1 as usize];
    let s2 = arena.tree_slot[r2 as usize];
    if s1 == SINGLETON_TREE_TAG && s2 == SINGLETON_TREE_TAG {
        let i1 = r1 as usize;
        let i2 = r2 as usize;
        debug_assert_eq!(arena.match_region[i1], NONE_U32);
        debug_assert_eq!(arena.match_region[i2], NONE_U32);
        arena.match_region[i1] = r2;
        arena.set_match_my_leaf(r1, leaf1);
        rebase_blossom_tiled(arena, r1, leaf1);
        arena.match_region[i2] = r1;
        arena.set_match_my_leaf(r2, leaf2);
        rebase_blossom_tiled(arena, r2, leaf2);
        arena.set_region_state_mode::<UNIT_WEIGHT>(r1, STATE_FROZEN, time)?;
        arena.set_tree_slot(r1, NO_TREE_SLOT);
        arena.set_region_state_mode::<UNIT_WEIGHT>(r2, STATE_FROZEN, time)?;
        arena.set_tree_slot(r2, NO_TREE_SLOT);
        if !skip_notify {
            notify_plus_neighbors_of_frozen_region_with_backing::<
                IS_TORUS,
                OPEN_BOUNDARY,
                UNIT_WEIGHT,
                S,
            >(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                r1,
                time,
            )?;
            notify_plus_neighbors_of_frozen_region_with_backing::<
                IS_TORUS,
                OPEN_BOUNDARY,
                UNIT_WEIGHT,
                S,
            >(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                r2,
                time,
            )?;
        }
        return Ok(());
    }

    let tid1 = if s1 == SINGLETON_TREE_TAG {
        NONE_U32
    } else {
        arena.tree_slots[real_tree_slot_index(s1)].tree_id
    };
    let tid2 = if s2 == SINGLETON_TREE_TAG {
        NONE_U32
    } else {
        arena.tree_slots[real_tree_slot_index(s2)].tree_id
    };
    augment_tree_path_tiled::<UNIT_WEIGHT>(arena, r1, r2, leaf1)?;
    augment_tree_path_tiled::<UNIT_WEIGHT>(arena, r2, r1, leaf2)?;

    arena.requeue_regions.clear();
    if tid1 == NONE_U32 {
        debug_assert_eq!(arena.tree_slot[r1 as usize], SINGLETON_TREE_TAG);
        arena.set_region_state_mode::<UNIT_WEIGHT>(r1, STATE_FROZEN, time)?;
        arena.set_tree_slot(r1, NO_TREE_SLOT);
        if !skip_notify {
            arena.requeue_regions.push(r1);
        }
    } else {
        freeze_tree_collect_regions::<UNIT_WEIGHT>(arena, tid1, !skip_notify, time)?;
    }
    if tid2 == NONE_U32 {
        debug_assert_eq!(arena.tree_slot[r2 as usize], SINGLETON_TREE_TAG);
        arena.set_region_state_mode::<UNIT_WEIGHT>(r2, STATE_FROZEN, time)?;
        arena.set_tree_slot(r2, NO_TREE_SLOT);
        if !skip_notify {
            arena.requeue_regions.push(r2);
        }
    } else {
        freeze_tree_collect_regions::<UNIT_WEIGHT>(arena, tid2, !skip_notify, time)?;
    }

    if !skip_notify {
        let n_req = arena.requeue_regions.len();
        for idx in 0..n_req {
            let r = arena.requeue_regions[idx];
            notify_plus_neighbors_of_frozen_region_with_backing::<
                IS_TORUS,
                OPEN_BOUNDARY,
                UNIT_WEIGHT,
                S,
            >(
                grid,
                edge_weights,
                arena,
                backing,
                allow_wrap_x,
                allow_wrap_y,
                r,
                time,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn augment_to_boundary_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    let s1 = arena.tree_slot[r1 as usize];
    if s1 == SINGLETON_TREE_TAG {
        let i1 = r1 as usize;
        debug_assert_eq!(arena.match_region[i1], NONE_U32);
        arena.match_region[i1] = BOUNDARY_SENTINEL;
        arena.set_match_my_leaf(r1, leaf1);
        rebase_blossom_tiled(arena, r1, leaf1);
        return freeze_singleton_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r1,
            skip_notify,
            time,
        );
    }
    let tid1 = arena.tree_id_of(r1);
    augment_tree_path_tiled::<UNIT_WEIGHT>(arena, r1, BOUNDARY_SENTINEL, leaf1)?;
    freeze_tree_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
        grid,
        edge_weights,
        arena,
        backing,
        allow_wrap_x,
        allow_wrap_y,
        tid1,
        skip_notify,
        time,
    )
}

#[allow(clippy::too_many_arguments)]
fn augment_into_frozen_endpoint_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    rv: u32,
    leaf_v: u32,
    skip_notify: bool,
    time: i32,
) -> Result<(), WarpError> {
    let s1 = arena.tree_slot[r1 as usize];
    let vi = rv as usize;
    let sv = arena.tree_slot[vi];
    if is_paused_tree_slot(sv) {
        let pidx = (sv & !PAUSED_TAG) as usize;
        if pidx < arena.paused_trees.len() {
            arena.paused_trees[pidx].intact = false;
            arena.paused_trees[pidx].blocking_seam_mask = SEAM_ALL;
        }
        arena.tree_slot[vi] = NO_TREE_SLOT;
    }
    arena.match_region[vi] = r1;
    arena.set_match_my_leaf(rv, leaf_v);
    rebase_blossom_tiled(arena, rv, leaf_v);
    if s1 == SINGLETON_TREE_TAG {
        let i1 = r1 as usize;
        debug_assert_eq!(arena.match_region[i1], NONE_U32);
        arena.match_region[i1] = rv;
        arena.set_match_my_leaf(r1, leaf1);
        rebase_blossom_tiled(arena, r1, leaf1);
        return freeze_singleton_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r1,
            skip_notify,
            time,
        );
    }
    let tid1 = arena.tree_id_of(r1);
    augment_tree_path_tiled::<UNIT_WEIGHT>(arena, r1, rv, leaf1)?;
    freeze_tree_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
        grid,
        edge_weights,
        arena,
        backing,
        allow_wrap_x,
        allow_wrap_y,
        tid1,
        skip_notify,
        time,
    )
}

#[allow(clippy::too_many_arguments)]
fn shrink_blossom_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    r2: u32,
    leaf1: u32,
    leaf2: u32,
    time: i32,
) -> Result<(), WarpError> {
    let tid = arena.tree_id_of(r1);
    debug_assert_eq!(tid, arena.tree_id_of(r2));

    let lca = if r1 == r2 {
        r1
    } else {
        let (epoch_a, epoch_b) = arena.next_lca_epoch_pair();
        let mut cur_a = r1;
        let mut cur_b = r2;
        loop {
            if cur_a != NONE_U32 {
                let sa = real_tree_slot_index(arena.tree_slot[cur_a as usize]);
                if arena.tree_slots[sa].lca_stamp == epoch_b {
                    break cur_a;
                }
                arena.tree_slots[sa].lca_stamp = epoch_a;
                cur_a = arena.tree_parent_top_mode::<UNIT_WEIGHT>(cur_a)?;
            }
            if cur_b != NONE_U32 {
                let sb = real_tree_slot_index(arena.tree_slot[cur_b as usize]);
                if arena.tree_slots[sb].lca_stamp == epoch_a {
                    break cur_b;
                }
                arena.tree_slots[sb].lca_stamp = epoch_b;
                cur_b = arena.tree_parent_top_mode::<UNIT_WEIGHT>(cur_b)?;
            }
            debug_assert!(cur_a != NONE_U32 || cur_b != NONE_U32);
        }
    };

    arena.path_a.clear();
    let mut cur = r1;
    while cur != lca {
        arena.path_a.push(cur);
        cur = arena.tree_parent_top_mode::<UNIT_WEIGHT>(cur)?;
    }
    arena.path_a.push(lca);
    arena.path_a.reverse();

    arena.path_b.clear();
    let mut cur = r2;
    while cur != lca {
        arena.path_b.push(cur);
        cur = arena.tree_parent_top_mode::<UNIT_WEIGHT>(cur)?;
    }

    arena.new_children.clear();
    arena.new_edges.clear();
    let pa_len = arena.path_a.len();
    for i in 0..pa_len {
        let c = arena.path_a[i];
        arena.new_children.push(c);
        if i + 1 < pa_len {
            let next = arena.path_a[i + 1];
            arena
                .new_edges
                .push((arena.parent_peer_leaf_of(next), arena.parent_my_leaf_of(next)));
        } else {
            arena.new_edges.push((leaf1, leaf2));
        }
    }
    let pb_len = arena.path_b.len();
    for i in 0..pb_len {
        let c = arena.path_b[i];
        arena.new_children.push(c);
        arena
            .new_edges
            .push((arena.parent_my_leaf_of(c), arena.parent_peer_leaf_of(c)));
    }

    let cycle_len = arena.new_children.len();
    debug_assert!(cycle_len >= 3 && (cycle_len & 1) == 1);

    let lca_pml = arena.parent_my_leaf_of(lca);
    let lca_ppl = arena.parent_peer_leaf_of(lca);
    let lca_match = arena.match_region[lca as usize];
    let lca_my_leaf = if lca_match == NONE_U32 {
        NONE_U32
    } else {
        arena.match_my_leaf_of(lca)
    };

    let pool_start = arena.blossom_children_pool.len() as u32;
    ensure_bounded_push_cap(&mut arena.blossom_children_pool, cycle_len);
    ensure_bounded_push_cap(&mut arena.blossom_edges_pool, cycle_len);
    for i in 0..cycle_len {
        arena.blossom_children_pool.push(arena.new_children[i]);
        arena.blossom_edges_pool.push(arena.new_edges[i]);
    }

    let meta_idx = arena.compact_blossom_meta.len() as u32;
    ensure_bounded_push_cap(&mut arena.compact_blossom_meta, 1);
    arena.compact_blossom_meta.push(CompactBlossomMeta {
        start: pool_start,
        len: cycle_len as u32,
        match_my_leaf: lca_my_leaf,
    });
    let b = arena.alloc_blossom_region(BLOSSOM_TAG | meta_idx, STATE_PLUS, -time, tid);
    arena.live_blossoms += 1;
    arena.live_pool_entries += cycle_len;
    let bi = b as usize;

    let b_slot = arena.ensure_tree_slot(b);
    arena.tree_slots[b_slot].parent_my_leaf = lca_pml;
    arena.tree_slots[b_slot].parent_peer_leaf = lca_ppl;

    arena.match_region[bi] = lca_match;
    if lca_match != NONE_U32 && lca_match != BOUNDARY_SENTINEL {
        arena.match_region[lca_match as usize] = b;
    }
    if arena.tree_root_region[tid as usize] == lca {
        arena.tree_root_region[tid as usize] = b;
    }
    arena.add_to_tree_list(tid, b);

    arena.requeue_regions.clear();
    let s = pool_start as usize;
    let b_enc = encode_opt_region(b);
    for i in 0..cycle_len {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        if arena.state[ci] == STATE_MINUS {
            arena.requeue_regions.push(c);
        }
        let r_c = arena.current_radius_mode::<UNIT_WEIGHT>(c, time)?;
        arena.set_region_state_mode::<UNIT_WEIGHT>(c, STATE_FROZEN, time)?;
        arena.unlink_from_tree_list(c);
        arena.release_tree_slot(c, NO_TREE_SLOT);
        arena.parent_blossom[ci] = b_enc;
        arena.uf_parent[ci] = b_enc;
        arena.set_uf_offset(c, r_c);
    }

    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let c = arena.requeue_regions[idx];
        schedule_region_as_plus_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            c,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn expand_blossom_with_backing<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    S: NodeBacking,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    backing: &S,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    b: u32,
    time: i32,
) -> Result<(), WarpError> {
    let bi = b as usize;
    let tid = arena.tree_id_of(b);
    let par_my_leaf = arena.parent_my_leaf_of(b);
    let par_peer_leaf = arena.parent_peer_leaf_of(b);
    let mate = arena.match_region[bi];
    let mate_my_leaf = arena.match_my_leaf_of(b);

    debug_assert_eq!(arena.owned_head[bi], NONE_U32);
    arena.set_region_state_mode::<UNIT_WEIGHT>(b, STATE_DEAD, time)?;
    arena.unlink_from_tree_list(b);
    arena.release_tree_slot(b, NO_TREE_SLOT);

    let (start, len) = arena.blossom_span_of(b);
    arena.leaf_node[bi] = NONE_U32;
    arena.live_blossoms -= 1;
    arena.live_pool_entries -= len as usize;
    arena.unreclaimed_dead_blossoms += 1;
    arena.unreclaimed_dead_pool_entries += len as usize;
    let s = start as usize;
    let m = len as usize;

    for i in 0..m {
        let c = arena.blossom_children_pool[s + i];
        arena.set_parent_blossom(c, NONE_U32);
        arena.set_uf_parent(c, NONE_U32);
        arena.set_uf_offset(c, 0);
    }

    let mut entry_c = par_my_leaf;
    while arena.parent_blossom[entry_c as usize] != 0 {
        entry_c = arena.parent_blossom[entry_c as usize] - 1;
    }
    let mut j = 0usize;
    while j < m {
        if arena.blossom_children_pool[s + j] == entry_c {
            break;
        }
        j += 1;
    }
    debug_assert!(j < m);

    let c0 = arena.blossom_children_pool[s];
    let mi = mate as usize;
    let _ = arena.ensure_tree_slot(mate);
    arena.match_region[mi] = c0;

    arena.path_a.clear();
    arena.path_b.clear();

    if j == 0 {
        let c0i = c0 as usize;
        let c0_slot = arena.ensure_tree_slot(c0);
        arena.tree_slots[c0_slot].tree_id = tid;
        arena.tree_slots[c0_slot].parent_my_leaf = par_my_leaf;
        arena.tree_slots[c0_slot].parent_peer_leaf = par_peer_leaf;
        arena.match_region[c0i] = mate;
        arena.set_match_my_leaf(c0, mate_my_leaf);
        arena.set_region_state_mode::<UNIT_WEIGHT>(c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, c0, time)?;

        let mut i = 1usize;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled::<UNIT_WEIGHT>(arena, c1, c2, u_leaf, v_leaf, time)?;
            arena.path_b.push(c1);
            arena.path_b.push(c2);
            i += 2;
        }
    } else if (j & 1) == 0 {
        let mut k = j;
        while k >= 2 {
            let minus_c = arena.blossom_children_pool[s + k];
            let plus_c = arena.blossom_children_pool[s + k - 1];
            let (p_leaf, m_leaf) = arena.blossom_edges_pool[s + k - 1];

            let mci = minus_c as usize;
            let pci = plus_c as usize;

            let mc_slot = arena.ensure_tree_slot(minus_c);
            arena.tree_slots[mc_slot].tree_id = tid;
            if k == j {
                arena.tree_slots[mc_slot].parent_my_leaf = par_my_leaf;
                arena.tree_slots[mc_slot].parent_peer_leaf = par_peer_leaf;
            } else {
                let (u_prev, v_prev) = arena.blossom_edges_pool[s + k];
                arena.tree_slots[mc_slot].parent_my_leaf = u_prev;
                arena.tree_slots[mc_slot].parent_peer_leaf = v_prev;
            }
            arena.match_region[mci] = plus_c;
            arena.set_match_my_leaf(minus_c, m_leaf);
            arena.set_region_state_mode::<UNIT_WEIGHT>(minus_c, STATE_MINUS, time)?;
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, minus_c, time)?;

            let pc_slot = arena.ensure_tree_slot(plus_c);
            arena.tree_slots[pc_slot].tree_id = tid;
            arena.tree_slots[pc_slot].parent_my_leaf = p_leaf;
            arena.tree_slots[pc_slot].parent_peer_leaf = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.set_match_my_leaf(plus_c, p_leaf);
            arena.set_region_state_mode::<UNIT_WEIGHT>(plus_c, STATE_PLUS, time)?;
            arena.add_to_tree_list(tid, plus_c);
            arena.path_a.push(plus_c);

            k -= 2;
        }

        let c0i = c0 as usize;
        let (u0, v1) = arena.blossom_edges_pool[s];
        let c0_slot = arena.ensure_tree_slot(c0);
        arena.tree_slots[c0_slot].tree_id = tid;
        arena.tree_slots[c0_slot].parent_my_leaf = u0;
        arena.tree_slots[c0_slot].parent_peer_leaf = v1;
        arena.match_region[c0i] = mate;
        arena.set_match_my_leaf(c0, mate_my_leaf);
        arena.set_region_state_mode::<UNIT_WEIGHT>(c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, c0, time)?;

        let mut i = j + 1;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled::<UNIT_WEIGHT>(arena, c1, c2, u_leaf, v_leaf, time)?;
            arena.path_b.push(c1);
            arena.path_b.push(c2);
            i += 2;
        }
    } else {
        let mut k = j;
        while k + 1 < m {
            let minus_c = arena.blossom_children_pool[s + k];
            let plus_c = arena.blossom_children_pool[s + k + 1];
            let (m_leaf, p_leaf) = arena.blossom_edges_pool[s + k];

            let mci = minus_c as usize;
            let pci = plus_c as usize;

            let mc_slot = arena.ensure_tree_slot(minus_c);
            arena.tree_slots[mc_slot].tree_id = tid;
            if k == j {
                arena.tree_slots[mc_slot].parent_my_leaf = par_my_leaf;
                arena.tree_slots[mc_slot].parent_peer_leaf = par_peer_leaf;
            } else {
                let (prev_leaf, my_leaf) = arena.blossom_edges_pool[s + k - 1];
                arena.tree_slots[mc_slot].parent_my_leaf = my_leaf;
                arena.tree_slots[mc_slot].parent_peer_leaf = prev_leaf;
            }
            arena.match_region[mci] = plus_c;
            arena.set_match_my_leaf(minus_c, m_leaf);
            arena.set_region_state_mode::<UNIT_WEIGHT>(minus_c, STATE_MINUS, time)?;
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, minus_c, time)?;

            let pc_slot = arena.ensure_tree_slot(plus_c);
            arena.tree_slots[pc_slot].tree_id = tid;
            arena.tree_slots[pc_slot].parent_my_leaf = p_leaf;
            arena.tree_slots[pc_slot].parent_peer_leaf = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.set_match_my_leaf(plus_c, p_leaf);
            arena.set_region_state_mode::<UNIT_WEIGHT>(plus_c, STATE_PLUS, time)?;
            arena.add_to_tree_list(tid, plus_c);
            arena.path_a.push(plus_c);

            k += 2;
        }

        let c0i = c0 as usize;
        let (last_leaf, u0) = arena.blossom_edges_pool[s + m - 1];
        let c0_slot = arena.ensure_tree_slot(c0);
        arena.tree_slots[c0_slot].tree_id = tid;
        arena.tree_slots[c0_slot].parent_my_leaf = u0;
        arena.tree_slots[c0_slot].parent_peer_leaf = last_leaf;
        arena.match_region[c0i] = mate;
        arena.set_match_my_leaf(c0, mate_my_leaf);
        arena.set_region_state_mode::<UNIT_WEIGHT>(c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_with_backing::<UNIT_WEIGHT, S>(arena, backing, c0, time)?;

        let mut i = 1usize;
        while i < j {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled::<UNIT_WEIGHT>(arena, c1, c2, u_leaf, v_leaf, time)?;
            arena.path_b.push(c1);
            arena.path_b.push(c2);
            i += 2;
        }
    }

    let n_plus = arena.path_a.len();
    for idx in 0..n_plus {
        let r = arena.path_a[idx];
        schedule_region_as_plus_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, S>(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        )?;
    }
    let n_frozen = arena.path_b.len();
    for idx in 0..n_frozen {
        let r = arena.path_b[idx];
        notify_plus_neighbors_of_frozen_region_with_backing::<
            IS_TORUS,
            OPEN_BOUNDARY,
            UNIT_WEIGHT,
            S,
        >(
            grid,
            edge_weights,
            arena,
            backing,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        )?;
    }
    Ok(())
}

#[inline]
fn freeze_expanded_pair_tiled<const UNIT_WEIGHT: bool>(
    arena: &mut TileArena,
    c1: u32,
    c2: u32,
    u_leaf: u32,
    v_leaf: u32,
    time: i32,
) -> Result<(), WarpError> {
    let i1 = c1 as usize;
    let i2 = c2 as usize;
    let s1 = arena.tree_slot[i1];
    if is_real_tree_slot(s1) {
        arena.unlink_from_tree_list(c1);
        arena.release_tree_slot(c1, NO_TREE_SLOT);
    } else {
        arena.set_tree_slot(c1, NO_TREE_SLOT);
    }
    arena.match_region[i1] = c2;
    arena.set_match_my_leaf(c1, u_leaf);
    arena.set_region_state_mode::<UNIT_WEIGHT>(c1, STATE_FROZEN, time)?;

    let s2 = arena.tree_slot[i2];
    if is_real_tree_slot(s2) {
        arena.unlink_from_tree_list(c2);
        arena.release_tree_slot(c2, NO_TREE_SLOT);
    } else {
        arena.set_tree_slot(c2, NO_TREE_SLOT);
    }
    arena.match_region[i2] = c1;
    arena.set_match_my_leaf(c2, v_leaf);
    arena.set_region_state_mode::<UNIT_WEIGHT>(c2, STATE_FROZEN, time)
}

#[inline]
fn leaf_dual_sum_until_tiled(arena: &TileArena, leaf: u32, stop_blossom: u32) -> i64 {
    let mut sum = 0i64;
    let mut cur = leaf;
    while cur != stop_blossom && cur != NONE_U32 {
        sum += arena.radius_offset_of(cur as usize);
        cur = arena.parent_blossom_of(cur);
    }
    debug_assert_eq!(cur, stop_blossom);
    sum
}

#[inline]
fn leaf_dual_sum_below_ancestor_tiled(
    arena: &TileArena,
    leaf_a: u32,
    leaf_b: u32,
    stop_blossom: u32,
) -> i64 {
    debug_assert_ne!(leaf_a, leaf_b);
    let pa = arena.parent_blossom[leaf_a as usize];
    let pb = arena.parent_blossom[leaf_b as usize];
    if pa == pb {
        debug_assert_eq!(decode_opt_region(pa), stop_blossom);
        return arena.radius_offset_of(leaf_a as usize) + arena.radius_offset_of(leaf_b as usize);
    }
    leaf_dual_sum_until_tiled(arena, leaf_a, stop_blossom)
        + leaf_dual_sum_until_tiled(arena, leaf_b, stop_blossom)
}

pub(crate) type ExtractedMatching = (Vec<MatchedPair>, u64, Option<[bool; 2]>);

pub(crate) fn extract_matching_tiled<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &TileArena,
    edge_weights: Option<&GridEdgeWeights>,
) -> Result<ExtractedMatching, WarpError> {
    extract_matching_tiled_inner::<IS_TORUS, UNIT_WEIGHT>(grid, arena, edge_weights)
        .map(|(extracted, _)| extracted)
}

pub(crate) fn extract_matching_tiled_inner<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &TileArena,
    edge_weights: Option<&GridEdgeWeights>,
) -> Result<(ExtractedMatching, bool), WarpError> {
    extract_matching_tiled_with_stats::<IS_TORUS, UNIT_WEIGHT>(grid, arena, edge_weights)
        .map(|(extracted, used_pf, _)| (extracted, used_pf))
}

fn extract_matching_tiled_with_stats<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &TileArena,
    edge_weights: Option<&GridEdgeWeights>,
) -> Result<(ExtractedMatching, bool, usize), WarpError> {
    let n_regions = arena.state.len();
    let mut pairs = Vec::with_capacity((arena.num_defects as usize).div_ceil(2));
    let mut unpack_stack: Vec<u32> = Vec::new();
    let mut max_unpack_depth = 0usize;
    let mut torus_finder: Option<WeightedTorusPathFinder> = None;
    let torus_ew = if IS_TORUS && !UNIT_WEIGHT {
        Some(edge_weights.ok_or(WarpError::WeightLengthMismatch)?)
    } else {
        None
    };
    let mut total_weight = 0u64;
    let mut winding = [false, false];

    for r in 0..n_regions {
        if arena.parent_blossom[r] != 0 || arena.state[r] == STATE_DEAD {
            continue;
        }
        let m = arena.match_region[r];
        if m == BOUNDARY_SENTINEL {
            let leaf = arena.match_my_leaf_of(r as u32);
            let u = NodeId(arena.leaf_node[leaf as usize]);
            let weight = if UNIT_WEIGHT {
                grid.boundary_distance(u.0)
            } else {
                dual_sum_2x_to_weight_u32(leaf_dual_sum_until_tiled(arena, leaf, NONE_U32))?
            };
            pairs.push(MatchedPair {
                u,
                v: None,
                weight,
                torus_crossing: [false, false],
            });
            total_weight = total_weight
                .checked_add(u64::from(weight))
                .ok_or(WarpError::WeightOverflow)?;
            let r_u32 = r as u32;
            if arena.is_blossom(r_u32) {
                unpack_stack.push(r_u32);
                max_unpack_depth = max_unpack_depth.max(unpack_stack.len());
            }
        } else if m != NONE_U32 && (r as u32) < m {
            let lu = arena.match_my_leaf_of(r as u32);
            let lv = arena.match_my_leaf_of(m);
            let u = NodeId(arena.leaf_node[lu as usize]);
            let v = NodeId(arena.leaf_node[lv as usize]);
            let (weight, crossing) = if UNIT_WEIGHT {
                grid.manhattan_distance(u, v)
            } else {
                let w = dual_sum_2x_to_weight_u32(leaf_dual_sum_below_ancestor_tiled(
                    arena, lu, lv, NONE_U32,
                ))?;
                let c = if let Some(ew) = torus_ew {
                    weighted_torus_crossing_lazy(grid, ew, &mut torus_finder, u, v, w)?
                } else {
                    [false, false]
                };
                (w, c)
            };
            if IS_TORUS {
                winding[0] ^= crossing[0];
                winding[1] ^= crossing[1];
            }
            pairs.push(MatchedPair {
                u,
                v: Some(v),
                weight,
                torus_crossing: crossing,
            });
            total_weight = total_weight
                .checked_add(u64::from(weight))
                .ok_or(WarpError::WeightOverflow)?;
            let r_u32 = r as u32;
            if arena.is_blossom(r_u32) {
                unpack_stack.push(r_u32);
            }
            if arena.is_blossom(m) {
                unpack_stack.push(m);
            }
            max_unpack_depth = max_unpack_depth.max(unpack_stack.len());
        }
    }

    while let Some(b) = unpack_stack.pop() {
        debug_assert!(arena.is_blossom(b));
        let (start, len) = arena.blossom_span_of(b);
        let s = start as usize;
        let l = len as usize;
        let c0 = arena.blossom_children_pool[s];
        if arena.is_blossom(c0) {
            unpack_stack.push(c0);
        }
        let mut i = 1usize;
        while i < l {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (lu, lv) = arena.blossom_edges_pool[s + i];
            let u = NodeId(arena.leaf_node[lu as usize]);
            let v = NodeId(arena.leaf_node[lv as usize]);
            let (weight, crossing) = if UNIT_WEIGHT {
                grid.manhattan_distance(u, v)
            } else {
                let w = dual_sum_2x_to_weight_u32(leaf_dual_sum_below_ancestor_tiled(
                    arena, lu, lv, b,
                ))?;
                let c = if let Some(ew) = torus_ew {
                    weighted_torus_crossing_lazy(grid, ew, &mut torus_finder, u, v, w)?
                } else {
                    [false, false]
                };
                (w, c)
            };
            if IS_TORUS {
                winding[0] ^= crossing[0];
                winding[1] ^= crossing[1];
            }
            pairs.push(MatchedPair {
                u,
                v: Some(v),
                weight,
                torus_crossing: crossing,
            });
            total_weight = total_weight
                .checked_add(u64::from(weight))
                .ok_or(WarpError::WeightOverflow)?;
            if arena.is_blossom(c1) {
                unpack_stack.push(c1);
            }
            if arena.is_blossom(c2) {
                unpack_stack.push(c2);
            }
            i += 2;
        }
        max_unpack_depth = max_unpack_depth.max(unpack_stack.len());
    }

    let homology_winding = if IS_TORUS { Some(winding) } else { None };
    let used_path_finder = torus_finder.is_some();
    Ok(((pairs, total_weight, homology_winding), used_path_finder, max_unpack_depth))
}

pub(crate) fn compute_dual_objective_2x_tiled(arena: &TileArena) -> i64 {
    let mut sum = 0i64;
    for r in 0..arena.state.len() {
        if arena.state[r] != STATE_DEAD {
            sum += arena.radius_offset_of(r);
        }
    }
    sum
}

fn collect_blossom_member_defects_tiled(
    arena: &TileArena,
    blossom: u32,
    stack: &mut Vec<u32>,
) -> Vec<NodeId> {
    let mut members = Vec::new();
    stack.clear();
    stack.push(blossom);
    while let Some(r) = stack.pop() {
        if !arena.is_blossom(r) {
            members.push(NodeId(arena.leaf_node[r as usize]));
        } else {
            let (start, len) = arena.blossom_span_of(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
    members
}

pub(crate) fn build_dual_certificate_tiled(
    arena: &TileArena,
    num_nodes: usize,
    primal_weight: u64,
    dual_objective_2x: i64,
) -> DualCertificate {
    let mut node_duals_2x = vec![0i32; num_nodes];
    let n_regions = arena.state.len();
    for r in 0..n_regions {
        if arena.state[r] != STATE_DEAD && !arena.is_blossom(r as u32) {
            let leaf = arena.leaf_node[r];
            node_duals_2x[leaf as usize] = arena.radius_offset[r];
        }
    }

    let mut blossom_duals = Vec::new();
    let mut member_stack: Vec<u32> = Vec::new();
    for r in 0..n_regions {
        if !arena.is_blossom(r as u32)
            || arena.state[r] == STATE_DEAD
            || arena.radius_offset[r] <= 0
        {
            continue;
        }
        let mut p = arena.parent_blossom_of(r as u32);
        while p != NONE_U32
            && (arena.state[p as usize] == STATE_DEAD || arena.radius_offset[p as usize] <= 0)
        {
            p = arena.parent_blossom_of(p);
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes =
            collect_blossom_member_defects_tiled(arena, r as u32, &mut member_stack);
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(r as u32),
            z_2x: arena.radius_offset[r] as u32,
            parent: parent_id,
            member_nodes,
        });
    }

    DualCertificate {
        node_duals_2x,
        blossom_duals,
        primal_weight,
        dual_objective_2x,
    }
}

#[derive(Debug)]
pub struct ParallelWarpBlossomBackend {
    config: SolverConfig,
}

impl Default for ParallelWarpBlossomBackend {
    fn default() -> Self {
        Self {
            config: SolverConfig {
                parallel_threads: rayon::current_num_threads().max(2),
                ..SolverConfig::default()
            },
        }
    }
}

impl ParallelWarpBlossomBackend {
    pub fn new(config: SolverConfig) -> Self {
        Self { config }
    }
}

impl MwpmBackend for ParallelWarpBlossomBackend {
    fn name(&self) -> &'static str {
        "warpblossom-parallel"
    }

    fn solve(
        &mut self,
        topology: Topology,
        weights: WeightMode,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<MatchingSolution, WarpError> {
        let mut solver = WarpBlossomSolver::new(topology, weights, self.config)?;
        solver.solve(defects, edge_weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BoundaryMode;

    #[test]
    fn shared_global_arena_eliminates_per_tile_node_allocations_and_copies() {
        let topo = Topology::TorusGrid2D {
            width: 64,
            height: 64,
        };
        let grid = ImplicitGrid::new(topo).expect("valid grid");
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: true,
            ..SolverConfig::default()
        };
        let mut defects = Vec::new();
        for y in 0..64u32 {
            for x in 0..64u32 {
                if ((x * 13 + y * 29) & 3) == 0 {
                    defects.push(NodeId(y * 64 + x));
                }
            }
        }
        if (defects.len() & 1) != 0 {
            defects.pop();
        }
        let x_cuts = [0u32, 32, 64];
        let y_cuts = [0u32, 32, 64];
        let mut tile_defects = vec![Vec::new(); 4];
        for &d in &defects {
            let (gy, gx) = grid.divmod_width(d.0);
            let ix = usize::from(gx >= 32);
            let iy = usize::from(gy >= 32);
            tile_defects[iy * 2 + ix].push(d.0);
        }
        let mut global_nodes = GlobalNodeArena::new(64, 64);
        let (root, _root_lease) = solve_subtree_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            &x_cuts,
            &y_cuts,
            2,
            &tile_defects,
            0,
            2,
            0,
            2,
            global_nodes.lease(),
            ParallelExecutor::SpinPool,
            3,
        )
        .expect("subtree solve");

        assert!(root.owner.is_empty());
        assert!(root.source_leaf.is_empty());
        assert!(root.vert_next.is_empty());
        assert!(root.frozen_excess.is_empty());
        assert!(root.paused_trees.is_empty());
        assert!(root.tree_slot.len() >= root.state.len());
    }

    #[test]
    fn leaf_tile_pause_preserves_multinode_alternating_tree() {
        let topo = Topology::PlanarGrid2D {
            width: 16,
            height: 8,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("valid grid");
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: false,
            ..SolverConfig::default()
        };
        let left_rect = TileRect {
            x0: 0,
            x1: 8,
            y0: 0,
            y1: 8,
        };
        let right_rect = TileRect {
            x0: 8,
            x1: 16,
            y0: 0,
            y1: 8,
        };
        let mut global_nodes = GlobalNodeArena::new(16, 8);
        let (mut left_lease, mut right_lease) = global_nodes.lease().split_x(8);
        let left_defects = vec![4 * 16 + 1, 4 * 16 + 4, 4 * 16 + 6];
        let left = solve_leaf_tile_shared::<false, false, true>(
            &grid,
            &cfg,
            None,
            left_rect,
            &left_defects,
            &mut left_lease,
        )
        .expect("left leaf solve");
        assert_eq!(left.paused_trees.len(), 1);
        assert!(left.paused_trees[0].intact);
        assert_eq!(left.paused_trees[0].members.len(), 3);
        let plus_count = left.paused_trees[0]
            .members
            .iter()
            .filter(|m| m.was_plus())
            .count();
        let minus_count = left.paused_trees[0]
            .members
            .iter()
            .filter(|m| !m.was_plus())
            .count();
        assert_eq!(plus_count, 2);
        assert_eq!(minus_count, 1);

        let right = solve_leaf_tile_shared::<false, false, true>(
            &grid,
            &cfg,
            None,
            right_rect,
            &[4 * 16 + 10],
            &mut right_lease,
        )
        .expect("right leaf solve");
        let (mut merged, mut merged_lease) = merge_shared_tiles(
            left,
            right,
            left_lease,
            right_lease,
            false,
            ParallelExecutor::SpinPool,
            1,
        );
        assert!(merged.owner.is_empty());
        assert!(merged.source_leaf.is_empty());
        assert!(merged.vert_next.is_empty());
        assert!(merged.frozen_excess.is_empty());
        assert_eq!(merged.paused_trees.len(), 2);
        let mut backing = SharedGlobalBacking::new(&mut merged_lease);
        resume_merged_arena_with_backing::<false, false, true, _>(
            &grid,
            None,
            &mut merged,
            &mut backing,
        )
        .expect("resume merged");
        assert!(merged.paused_trees.is_empty());
        let (_pairs, total_weight, _) =
            extract_matching_tiled::<false, true>(&grid, &merged, None).expect("extract");
        assert_eq!(total_weight, 7);
    }

    fn gen_dense_defects_xorshift(w: u32, h: u32, seed: u64) -> Vec<u32> {
        let mut s = seed;
        let mut out = Vec::new();
        for u in 0..(w * h) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if (s & 1) == 0 {
                out.push(u);
            }
        }
        if (out.len() & 1) != 0 {
            out.pop();
        }
        out
    }

    #[test]
    fn dead_blossom_midloop_gc_reclaims_slots_and_pools_on_high_churn_torus() {
        let l = 256u32;
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let defects_u32 = gen_dense_defects_xorshift(l, l, 0xA11C_E551_0001);
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let x_cuts = [0u32, l / 2, l];
        let y_cuts = [0u32, l / 2, l];
        let mut tile_defects = vec![Vec::new(); 4];
        for &d in &defects_u32 {
            let (gy, gx) = grid.divmod_width(d);
            let ix = usize::from(gx >= l / 2);
            let iy = usize::from(gy >= l / 2);
            tile_defects[iy * 2 + ix].push(d);
        }
        let mut global_nodes = GlobalNodeArena::new(l, l);
        let (root, _root_lease) = solve_subtree_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            &x_cuts,
            &y_cuts,
            2,
            &tile_defects,
            0,
            2,
            0,
            2,
            global_nodes.lease(),
            ParallelExecutor::SpinPool,
            3,
        )
        .expect("subtree solve");

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<true, true>(&grid, &root, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&root);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: root.stats,
        };
        let cert =
            build_dual_certificate_tiled(&root, (l * l) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert");

        assert!(root.stats.blossoms_created > 15_000);
        assert!(root.stats.blossoms_expanded > 10_000);
        assert!(root.gc_runs > 0);
        let dead_regions = root.count_dead_regions();
        assert!(
            dead_regions < (root.stats.blossoms_expanded as usize) / 3,
            "dead_regions={} expanded={}",
            dead_regions,
            root.stats.blossoms_expanded
        );
        assert!(
            root.state.len()
                < (root.num_defects as usize)
                    + root.live_blossoms
                    + (root.state.len() / 7)
                    + 512,
            "state.len()={} defects={} live={} dead={}",
            root.state.len(),
            root.num_defects,
            root.live_blossoms,
            dead_regions
        );
        assert!(
            root.state.len()
                < (root.num_defects as usize) + (root.stats.blossoms_created as usize) * 3 / 5,
            "state.len()={} defects={} created={} expanded={}",
            root.state.len(),
            root.num_defects,
            root.stats.blossoms_created,
            root.stats.blossoms_expanded
        );
        assert!(
            root.compact_blossom_meta.len() < (root.stats.blossoms_created as usize) / 2,
            "meta={} created={}",
            root.compact_blossom_meta.len(),
            root.stats.blossoms_created
        );
        assert!(
            root.blossom_children_pool.len() < (root.stats.blossoms_created as usize) * 2,
            "pool={} created={}",
            root.blossom_children_pool.len(),
            root.stats.blossoms_created
        );
        assert!(
            root.state.capacity() < root.state.len() * 3 / 2 + 1024,
            "state.cap={} state.len={}",
            root.state.capacity(),
            root.state.len()
        );
    }

    #[test]
    fn merge_shared_tiles_compacts_dead_blossoms_and_reserves_seam_headroom_without_doubling() {
        let w = 192u32;
        let h = 192u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let defects_u32 = gen_dense_defects_xorshift(w, h, 0x5EED_1920_0002);
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let left_rect = TileRect {
            x0: 0,
            x1: w / 2,
            y0: 0,
            y1: h,
        };
        let right_rect = TileRect {
            x0: w / 2,
            x1: w,
            y0: 0,
            y1: h,
        };
        let mut left_defects = Vec::new();
        let mut right_defects = Vec::new();
        for &d in &defects_u32 {
            let (_gy, gx) = grid.divmod_width(d);
            if gx < w / 2 {
                left_defects.push(d);
            } else {
                right_defects.push(d);
            }
        }

        let mut global_nodes = GlobalNodeArena::new(w, h);
        let (mut left_lease, mut right_lease) = global_nodes.lease().split_x(w / 2);
        let left = solve_leaf_tile_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            left_rect,
            &left_defects,
            &mut left_lease,
        )
        .expect("left leaf");
        let right = solve_leaf_tile_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            right_rect,
            &right_defects,
            &mut right_lease,
        )
        .expect("right leaf");

        let left_dead = left.count_dead_regions();
        let right_dead = right.count_dead_regions();
        let left_live = left.state.len() - left_dead;
        let right_live = right.state.len() - right_dead;
        assert!(left_dead > 0 && right_dead > 0);
        let paused_total = left
            .paused_trees
            .iter()
            .filter(|pt| pt.root != NONE_U32)
            .count()
            + right
                .paused_trees
                .iter()
                .filter(|pt| pt.root != NONE_U32)
                .count();
        let new_r_len = left_live + right_live;
        let total_live_blossoms = left.live_blossoms + right.live_blossoms;
        let expected_headroom = if paused_total == 0 {
            0
        } else {
            paused_total
                .saturating_mul(4)
                .max((new_r_len / 256).min(131_072))
                .max(64)
        };
        let expected_span_headroom = if paused_total == 0 {
            0
        } else {
            expected_headroom
                .min(total_live_blossoms.max(64).saturating_add(paused_total.saturating_mul(2)))
        };

        let (mut merged, mut merged_lease) = merge_shared_tiles(
            left,
            right,
            left_lease,
            right_lease,
            true,
            ParallelExecutor::SpinPool,
            1,
        );
        assert_eq!(merged.count_dead_regions(), 0);
        assert_eq!(merged.state.len(), new_r_len);
        assert_eq!(merged.tw_div.divisor(), merged.rect.width());
        assert!(merged.free_blossom_ids.is_empty());
        assert_eq!(merged.unreclaimed_dead_blossoms, 0);

        let min_reg_cap = merged.state.len() + expected_headroom;
        assert!(merged.leaf_node.capacity() >= min_reg_cap);
        assert!(merged.parent_blossom.len() >= min_reg_cap);
        assert!(merged.uf_parent.len() >= min_reg_cap);
        assert!(merged.uf_offset.len() >= min_reg_cap);
        assert!(merged.state.capacity() >= min_reg_cap);
        assert!(merged.radius_offset.capacity() >= min_reg_cap);
        assert!(merged.owned_head.capacity() >= min_reg_cap);
        assert!(merged.match_region.capacity() >= min_reg_cap);
        assert!(merged.tree_slot.len() >= min_reg_cap);
        assert!(
            merged.compact_blossom_meta.capacity()
                >= merged.compact_blossom_meta.len() + expected_span_headroom
        );
        assert!(
            merged.blossom_children_pool.capacity()
                >= merged.blossom_children_pool.len() + expected_span_headroom * 6
        );
        assert!(
            merged.blossom_edges_pool.capacity()
                >= merged.blossom_edges_pool.len() + expected_span_headroom * 6
        );

        let mut backing = SharedGlobalBacking::new(&mut merged_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut merged,
            &mut backing,
        )
        .expect("resume merged");
        assert!(merged.paused_trees.is_empty());
        assert!(
            merged.state.capacity() < merged.state.len() * 3 / 2 + 1024,
            "unexpected doubling after seam resume: cap={} len={}",
            merged.state.capacity(),
            merged.state.len()
        );

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<true, true>(&grid, &merged, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&merged);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: merged.stats,
        };
        let cert =
            build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert after compacted merge");
    }

    #[test]
    fn merge_tiles_x_and_y_compact_dead_blossoms_and_reserve_headroom() {
        let w = 128u32;
        let h = 128u32;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let defects_u32 = gen_dense_defects_xorshift(w, h, 0xCAFE_0128_0003);
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut global_nodes = GlobalNodeArena::new(w, h);
        let (top_lease, bot_lease) = global_nodes.lease().split_y(h / 2);
        let (mut tl_lease, mut tr_lease) = top_lease.split_x(w / 2);
        let (mut bl_lease, mut br_lease) = bot_lease.split_x(w / 2);

        let solve_shared_quad = |lease: &mut TileLease<'_>| -> TileArena {
            let rect = lease.rect();
            let mut quad_defs = Vec::new();
            for &d in &defects_u32 {
                let (gy, gx) = grid.divmod_width(d);
                if gx >= rect.x0 && gx < rect.x1 && gy >= rect.y0 && gy < rect.y1 {
                    quad_defs.push(d);
                }
            }
            solve_leaf_tile_shared::<false, false, true>(&grid, &cfg, None, rect, &quad_defs, lease)
                .expect("shared quad")
        };

        let tl = solve_shared_quad(&mut tl_lease);
        let tr = solve_shared_quad(&mut tr_lease);
        let bl = solve_shared_quad(&mut bl_lease);
        let br = solve_shared_quad(&mut br_lease);
        assert!(tl.count_dead_regions() + tr.count_dead_regions() > 0);
        assert!(bl.count_dead_regions() + br.count_dead_regions() > 0);

        let (mut top, mut top_lease) =
            merge_shared_tiles(tl, tr, tl_lease, tr_lease, false, ParallelExecutor::SpinPool, 1);
        assert_eq!(top.count_dead_regions(), 0);
        assert!(top.state.capacity() >= top.state.len() + 64);
        assert!(top.compact_blossom_meta.capacity() >= top.compact_blossom_meta.len() + 64);
        let mut top_backing = SharedGlobalBacking::new(&mut top_lease);
        resume_merged_arena_with_backing::<false, false, true, _>(
            &grid,
            None,
            &mut top,
            &mut top_backing,
        )
        .expect("resume top");

        let (mut bot, mut bot_lease) =
            merge_shared_tiles(bl, br, bl_lease, br_lease, false, ParallelExecutor::SpinPool, 1);
        assert_eq!(bot.count_dead_regions(), 0);
        let mut bot_backing = SharedGlobalBacking::new(&mut bot_lease);
        resume_merged_arena_with_backing::<false, false, true, _>(
            &grid,
            None,
            &mut bot,
            &mut bot_backing,
        )
        .expect("resume bot");

        let (mut full, mut full_lease) =
            merge_shared_tiles(top, bot, top_lease, bot_lease, false, ParallelExecutor::SpinPool, 1);
        assert_eq!(full.count_dead_regions(), 0);
        assert!(full.state.capacity() >= full.state.len());
        let mut full_backing = SharedGlobalBacking::new(&mut full_lease);
        resume_merged_arena_with_backing::<false, false, true, _>(
            &grid,
            None,
            &mut full,
            &mut full_backing,
        )
        .expect("resume full");
        assert!(full.paused_trees.is_empty());

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<false, true>(&grid, &full, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&full);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: full.stats,
        };
        let cert =
            build_dual_certificate_tiled(&full, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert after local x+y merges");
    }

    #[test]
    fn bounded_1_125x_growth_prevents_2x_doubling_on_push_region_above_64k() {
        let rect = TileRect {
            x0: 0,
            x1: 512,
            y0: 0,
            y1: 512,
        };
        let mut arena = TileArena::new_shared(rect, 64, 65_536);
        let initial_cap = arena.state.capacity();
        assert!(initial_cap >= 65_536);
        for i in 0..initial_cap {
            arena.push_region(i as u32, STATE_FROZEN, 0, NONE_U32, NONE_U32);
        }
        assert_eq!(arena.state.len(), initial_cap);
        assert_eq!(arena.state.capacity(), initial_cap);

        arena.push_region(initial_cap as u32, STATE_PLUS, 0, NONE_U32, NONE_U32);
        let grown_cap = arena.state.capacity();
        assert!(grown_cap > initial_cap);
        assert!(
            grown_cap <= initial_cap + (initial_cap / 8).max(4096) + 64,
            "expected 1.125x bounded growth, got {} -> {}",
            initial_cap,
            grown_cap
        );
        assert!(
            grown_cap < initial_cap + initial_cap / 2,
            "2x doubling must not occur: {} -> {}",
            initial_cap,
            grown_cap
        );
        assert_eq!(arena.leaf_node.capacity(), grown_cap);
        assert_eq!(arena.tree_slot.capacity(), grown_cap);
    }

    #[test]
    fn cross_tree_tree_head_unlink_and_gc_does_not_corrupt_or_panic() {
        let rect = TileRect {
            x0: 0,
            x1: 16,
            y0: 0,
            y1: 16,
        };
        let mut arena = TileArena::new_shared(rect, 64, 16);
        let a = arena.push_region(0, STATE_PLUS, 0, 0, NONE_U32);
        let c = arena.push_region(1, STATE_PLUS, 0, 1, NONE_U32);
        let d = arena.push_region(2, STATE_PLUS, 0, 2, NONE_U32);
        let e = arena.push_region(3, STATE_PLUS, 0, 3, NONE_U32);
        arena.num_defects = 4;

        let span_idx = arena.compact_blossom_meta.len() as u32;
        arena.compact_blossom_meta.push(CompactBlossomMeta {
            start: 0,
            len: 0,
            match_my_leaf: NONE_U32,
        });
        let b = arena.push_region(BLOSSOM_TAG | span_idx, STATE_MINUS, 0, NONE_U32, NONE_U32);
        arena.live_blossoms = 1;

        let tid1 = arena.register_tree(a);
        let tid2 = arena.register_tree(d);

        arena.add_to_tree_list(tid1, c);
        arena.add_to_tree_list(tid1, b);
        arena.add_to_tree_list(tid1, a);

        arena.add_to_tree_list(tid2, e);
        arena.add_to_tree_list(tid2, d);

        arena.add_to_tree_list(tid2, b);

        let mut list1 = Vec::new();
        let mut cur = arena.tree_head[tid1 as usize];
        while cur != NONE_U32 {
            list1.push(cur);
            let slot = real_tree_slot_index(arena.tree_slot[cur as usize]);
            cur = arena.tree_slots[slot].tree_next;
        }
        assert_eq!(list1, vec![a, c]);

        arena.state[b as usize] = STATE_DEAD;
        arena.leaf_node[b as usize] = NONE_U32;
        arena.live_blossoms = 0;
        arena.unreclaimed_dead_blossoms = 1;

        let slot_a = real_tree_slot_index(arena.tree_slot[a as usize]);
        let saved_next_a = arena.tree_slots[slot_a].tree_next;
        arena.tree_slots[slot_a].tree_next = b;

        arena.gc_dead_blossoms_mode::<true>().expect("gc");

        let slot_a2 = real_tree_slot_index(arena.tree_slot[a as usize]);
        assert_eq!(arena.tree_slots[slot_a2].tree_next, NONE_U32);
        assert_eq!(saved_next_a, c);
        assert!(is_no_tree_slot(arena.tree_slot[b as usize]));

        let mut list2 = Vec::new();
        let mut cur2 = arena.tree_head[tid2 as usize];
        while cur2 != NONE_U32 {
            list2.push(cur2);
            let slot = real_tree_slot_index(arena.tree_slot[cur2 as usize]);
            cur2 = arena.tree_slots[slot].tree_next;
        }
        assert_eq!(list2, vec![d, e]);
        assert!(arena.free_blossom_ids.contains(&b));
        let slot_d = real_tree_slot_index(arena.tree_slot[d as usize]);
        let slot_e = real_tree_slot_index(arena.tree_slot[e as usize]);
        assert_eq!(arena.tree_slots[slot_d].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[slot_d].tree_next, e);
        assert_eq!(arena.tree_slots[slot_e].tree_prev, d);
        assert_eq!(arena.tree_slots[slot_e].tree_next, NONE_U32);

        let tid3 = arena.register_tree(d);
        let n0 = arena.push_region(4, STATE_PLUS, 0, 4, NONE_U32);
        let n1 = arena.push_region(5, STATE_PLUS, 0, 5, NONE_U32);
        let n2 = arena.push_region(6, STATE_PLUS, 0, 6, NONE_U32);
        let n3 = arena.push_region(7, STATE_PLUS, 0, 7, NONE_U32);
        arena.add_to_tree_list(tid3, n3);
        arena.add_to_tree_list(tid3, n2);
        arena.add_to_tree_list(tid3, n1);
        arena.add_to_tree_list(tid3, n0);

        arena.unlink_from_tree_list(n1);
        assert_eq!(arena.tree_head[tid3 as usize], n0);
        let s0 = real_tree_slot_index(arena.tree_slot[n0 as usize]);
        let s1 = real_tree_slot_index(arena.tree_slot[n1 as usize]);
        let s2 = real_tree_slot_index(arena.tree_slot[n2 as usize]);
        let s3 = real_tree_slot_index(arena.tree_slot[n3 as usize]);
        assert_eq!(arena.tree_slots[s0].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s0].tree_next, n2);
        assert_eq!(arena.tree_slots[s2].tree_prev, n0);
        assert_eq!(arena.tree_slots[s1].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s1].tree_next, NONE_U32);
        assert_eq!(arena.tree_slots[s1].in_tree_list, NONE_U32);

        arena.unlink_from_tree_list(n0);
        assert_eq!(arena.tree_head[tid3 as usize], n2);
        assert_eq!(arena.tree_slots[s2].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s2].tree_next, n3);
        assert_eq!(arena.tree_slots[s3].tree_prev, n2);

        arena.unlink_from_tree_list(n3);
        assert_eq!(arena.tree_head[tid3 as usize], n2);
        assert_eq!(arena.tree_slots[s2].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s2].tree_next, NONE_U32);

        arena.unlink_from_tree_list(n2);
        assert_eq!(arena.tree_head[tid3 as usize], NONE_U32);

        let tid4 = arena.register_tree(n0);
        arena.add_to_tree_list(tid3, n2);
        arena.add_to_tree_list(tid3, n1);
        arena.add_to_tree_list(tid3, n0);
        arena.add_to_tree_list(tid4, n3);
        arena.add_to_tree_list(tid4, n1);
        assert_eq!(arena.tree_head[tid3 as usize], n0);
        assert_eq!(arena.tree_slots[s0].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s0].tree_next, n2);
        assert_eq!(arena.tree_slots[s2].tree_prev, n0);
        assert_eq!(arena.tree_slots[s2].tree_next, NONE_U32);
        assert_eq!(arena.tree_head[tid4 as usize], n1);
        assert_eq!(arena.tree_slots[s1].tree_prev, NONE_U32);
        assert_eq!(arena.tree_slots[s1].tree_next, n3);
        assert_eq!(arena.tree_slots[s3].tree_prev, n1);
        assert_eq!(arena.tree_slots[s3].tree_next, NONE_U32);
    }

    #[test]
    fn expand_blossom_unlinks_and_releases_tree_slot_with_valid_doubly_linked_list() {
        let grid = ImplicitGrid::new(Topology::TorusGrid2D {
            width: 16,
            height: 16,
        })
        .expect("grid");
        let rect = TileRect {
            x0: 0,
            x1: 16,
            y0: 0,
            y1: 16,
        };
        let mut arena = TileArena::new(rect, 64, 16);
        let time = 10i32;

        let v_p = 0u32;
        let v_c0 = 2 * 16 + 2;
        let v_c1 = 2 * 16 + 4;
        let v_c2 = 2 * 16 + 6;
        let v_m = 8 * 16 + 8;

        let p = arena.push_region(v_p, STATE_PLUS, -time, v_p, NONE_U32);
        let c0 = arena.push_region(v_c0, STATE_FROZEN, 0, v_c0, NONE_U32);
        let c1 = arena.push_region(v_c1, STATE_FROZEN, 0, v_c1, NONE_U32);
        let c2 = arena.push_region(v_c2, STATE_FROZEN, 0, v_c2, NONE_U32);
        let m = arena.push_region(v_m, STATE_PLUS, -time, v_m, NONE_U32);
        arena.owner[v_p as usize] = p;
        arena.owner[v_c0 as usize] = c0;
        arena.owner[v_c1 as usize] = c1;
        arena.owner[v_c2 as usize] = c2;
        arena.owner[v_m as usize] = m;
        arena.num_defects = 5;

        let tid = arena.register_tree(p);
        arena.add_to_tree_list(tid, p);
        arena.add_to_tree_list(tid, c1);
        arena.add_to_tree_list(tid, c2);

        let pool_start = arena.blossom_children_pool.len() as u32;
        arena.blossom_children_pool.extend_from_slice(&[c0, c1, c2]);
        arena
            .blossom_edges_pool
            .extend_from_slice(&[(c0, c1), (c1, c2), (c2, c0)]);
        let meta_idx = arena.compact_blossom_meta.len() as u32;
        arena.compact_blossom_meta.push(CompactBlossomMeta {
            start: pool_start,
            len: 3,
            match_my_leaf: c0,
        });
        let b = arena.alloc_blossom_region(BLOSSOM_TAG | meta_idx, STATE_MINUS, time, tid);
        arena.live_blossoms = 1;
        arena.live_pool_entries = 3;

        for c in [c0, c1, c2] {
            arena.set_parent_blossom(c, b);
            arena.set_uf_parent(c, b);
            arena.set_uf_offset(c, 0);
        }

        let bs = arena.ensure_tree_slot(b);
        arena.tree_slots[bs].tree_id = tid;
        arena.tree_slots[bs].parent_my_leaf = c0;
        arena.tree_slots[bs].parent_peer_leaf = p;
        arena.match_region[b as usize] = m;
        arena.set_match_my_leaf(b, c0);
        arena.add_to_tree_list(tid, b);

        let ms = arena.ensure_tree_slot(m);
        arena.tree_slots[ms].tree_id = tid;
        arena.tree_slots[ms].parent_my_leaf = m;
        arena.tree_slots[ms].parent_peer_leaf = c0;
        arena.match_region[m as usize] = b;
        arena.add_to_tree_list(tid, m);

        expand_blossom_with_backing::<true, false, true, LocalNodeBacking>(
            &grid,
            None,
            &mut arena,
            &LocalNodeBacking,
            true,
            true,
            b,
            time,
        )
        .expect("expand blossom");

        assert_eq!(arena.state[b as usize], STATE_DEAD);
        assert!(is_no_tree_slot(arena.tree_slot[b as usize]));
        assert_eq!(arena.state[c1 as usize], STATE_FROZEN);
        assert_eq!(arena.state[c2 as usize], STATE_FROZEN);
        assert!(is_no_tree_slot(arena.tree_slot[c1 as usize]));
        assert!(is_no_tree_slot(arena.tree_slot[c2 as usize]));

        let mut forward = Vec::new();
        let mut cur = arena.tree_head[tid as usize];
        let mut prev = NONE_U32;
        while cur != NONE_U32 {
            let slot = arena.tree_slot[cur as usize];
            assert!(is_real_tree_slot(slot));
            let s = &arena.tree_slots[real_tree_slot_index(slot)];
            assert_eq!(s.in_tree_list, tid);
            assert_eq!(s.tree_prev, prev);
            forward.push(cur);
            prev = cur;
            cur = s.tree_next;
        }
        assert!(!forward.contains(&b));
        assert!(!forward.contains(&c1));
        assert!(!forward.contains(&c2));
        assert!(forward.contains(&p));
        assert!(forward.contains(&m));
        assert!(forward.contains(&c0));

        let mut backward = Vec::new();
        let mut cur_back = prev;
        while cur_back != NONE_U32 {
            backward.push(cur_back);
            let slot = arena.tree_slot[cur_back as usize];
            cur_back = arena.tree_slots[real_tree_slot_index(slot)].tree_prev;
        }
        backward.reverse();
        assert_eq!(backward, forward);
    }

    #[test]
    fn tile_arena_non_compact_midloop_gc_triggers_and_verifies_cert() {
        let l = 192u32;
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let defects_u32 = gen_dense_defects_xorshift(l, l, 0xA10C_0192_0004);
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let rect = TileRect {
            x0: 0,
            x1: l,
            y0: 0,
            y1: l,
        };
        let mut arena = TileArena::new(rect, 64, defects_u32.len());
        for (idx, &d) in defects_u32.iter().enumerate() {
            let r = idx as u32;
            arena.push_region(d, STATE_PLUS, 0, d, NONE_U32);
            arena.owner[d as usize] = r;
            arena.source_leaf[d as usize] = r;
            arena.num_defects = r + 1;
            arena.owned_count += 1;
        }
        arena.reserve_trees(arena.num_defects as usize);
        let mut unmatched = 0u32;
        for r in 0..arena.num_defects {
            let tid = arena.register_tree(r);
            arena.add_to_tree_list(tid, r);
            unmatched += 1;
        }
        for r in 0..arena.num_defects {
            let u = arena.leaf_node[r as usize];
            schedule_outgoing_vertex_tiled::<true, false, true>(
                &grid,
                None,
                &mut arena,
                true,
                true,
                u,
                0,
            )
            .expect("schedule");
        }
        run_blossom_loop::<true, false, true>(&grid, None, &mut arena, true, true, 0, unmatched)
            .expect("local backing loop");

        assert!(arena.gc_runs > 0);
        assert!(arena.stats.blossoms_expanded > 5_000);
        assert!(arena.compact_blossom_meta.len() < (arena.stats.blossoms_created as usize) / 2);
        assert!(
            arena.state.len()
                < (arena.num_defects as usize) + (arena.stats.blossoms_created as usize)
        );

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<true, true>(&grid, &arena, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&arena);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: arena.stats,
        };
        let cert = build_dual_certificate_tiled(&arena, (l * l) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert in non-compact mode");
    }

    #[test]
    fn small_integer_weight_and_open_boundary_midloop_gc_and_merge_compaction() {
        let open_l = 256u32;
        let open_topo = Topology::PlanarGrid2D {
            width: open_l,
            height: open_l,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let open_grid = ImplicitGrid::new(open_topo).expect("open grid");
        let open_defects_u32 = gen_dense_defects_xorshift(open_l, open_l, 0x0FE4_0192_0005);
        let open_defects: Vec<NodeId> = open_defects_u32.iter().copied().map(NodeId).collect();
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let open_x_cuts = [0u32, open_l / 2, open_l];
        let open_y_cuts = [0u32, open_l / 2, open_l];
        let mut tile_defects = vec![Vec::new(); 4];
        for &d in &open_defects_u32 {
            let (gy, gx) = open_grid.divmod_width(d);
            tile_defects[usize::from(gy >= open_l / 2) * 2 + usize::from(gx >= open_l / 2)].push(d);
        }
        let mut global_nodes = GlobalNodeArena::new(open_l, open_l);
        let (open_root, _open_lease) = solve_subtree_shared::<false, true, true>(
            &open_grid,
            &cfg,
            None,
            &open_x_cuts,
            &open_y_cuts,
            2,
            &tile_defects,
            0,
            2,
            0,
            2,
            global_nodes.lease(),
            ParallelExecutor::SpinPool,
            3,
        )
        .expect("open subtree");
        assert!(open_root.gc_runs > 0);
        let (pairs, total_weight, winding) =
            extract_matching_tiled::<false, true>(&open_grid, &open_root, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&open_root);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding: winding,
            stats: open_root.stats,
        };
        let cert = build_dual_certificate_tiled(
            &open_root,
            (open_l * open_l) as usize,
            total_weight,
            dual_obj,
        );
        crate::certificate::verify_primal_dual_certificate(
            &open_grid,
            WeightMode::UnitWeight,
            &open_defects,
            None,
            &sol,
            &cert,
        )
        .expect("open cert");

        let l = 256u32;
        let x_cuts = [0u32, l / 2, l];
        let y_cuts = [0u32, l];
        let w_topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let w_grid = ImplicitGrid::new(w_topo).expect("weighted grid");
        let w_defects_u32 = gen_dense_defects_xorshift(l, l, 0x0E16_0192_0006);
        let w_defects: Vec<NodeId> = w_defects_u32.iter().copied().map(NodeId).collect();
        let mut ws = 0x9988_7766_5544_3322u64;
        let n_edges = (l as usize) * (l as usize);
        let mut horizontal = Vec::with_capacity(n_edges);
        let mut vertical = Vec::with_capacity(n_edges);
        for _ in 0..n_edges {
            ws ^= ws << 13;
            ws ^= ws >> 7;
            ws ^= ws << 17;
            horizontal.push(((ws % 3) as u16) + 1);
            ws ^= ws << 13;
            ws ^= ws >> 7;
            ws ^= ws << 17;
            vertical.push(((ws % 3) as u16) + 1);
        }
        let ew = GridEdgeWeights {
            horizontal,
            vertical,
        };
        let mut w_tile_defects = vec![Vec::new(); 2];
        for &d in &w_defects_u32 {
            let (_gy, gx) = w_grid.divmod_width(d);
            w_tile_defects[usize::from(gx >= l / 2)].push(d);
        }
        let mut w_global = GlobalNodeArena::new(l, l);
        let (w_root, _w_lease) = solve_subtree_shared::<true, false, false>(
            &w_grid,
            &cfg,
            Some(&ew),
            &x_cuts,
            &y_cuts,
            2,
            &w_tile_defects,
            0,
            2,
            0,
            1,
            w_global.lease(),
            ParallelExecutor::Rayon,
            3,
        )
        .expect("weighted subtree");
        assert!(w_root.gc_runs > 0);
        let (wpairs, wweight, wwinding) =
            extract_matching_tiled::<true, false>(&w_grid, &w_root, Some(&ew)).expect("extract");
        let wdual = compute_dual_objective_2x_tiled(&w_root);
        let wsol = MatchingSolution {
            total_weight: wweight,
            dual_objective_2x: wdual,
            pairs: wpairs,
            homology_winding: wwinding,
            stats: w_root.stats,
        };
        let wcert = build_dual_certificate_tiled(&w_root, (l * l) as usize, wweight, wdual);
        crate::certificate::verify_primal_dual_certificate(
            &w_grid,
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 3,
            },
            &w_defects,
            Some(&ew),
            &wsol,
            &wcert,
        )
        .expect("weighted cert");
    }

    #[test]
    fn asymmetric_merge_shared_tiles_branches_and_shrink_oversized() {
        let mut big: Vec<u32> = Vec::with_capacity(200_000);
        big.resize(20_000, 7);
        shrink_vec_if_oversized(&mut big, 22_000);
        assert!(big.capacity() < 100_000);
        assert!(big.capacity() >= 22_000);

        let mut modest: Vec<u32> = Vec::with_capacity(25_000);
        modest.resize(20_000, 7);
        let cap_before = modest.capacity();
        shrink_vec_if_oversized(&mut modest, 22_000);
        assert_eq!(modest.capacity(), cap_before);

        let n_par = 50_003usize;
        let mut par_state = Vec::with_capacity(n_par);
        for i in 0..n_par {
            par_state.push(if (i % 5) == 0 { STATE_DEAD } else { STATE_FROZEN });
        }
        let (chunks, live) = compute_live_chunk_offsets(&par_state);
        for exec in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let map = build_compact_map_exec(&par_state, &chunks, 100, exec, 3);
            let mut expected = 100u32;
            for (&st, &m) in par_state.iter().zip(&map) {
                if st == STATE_DEAD {
                    assert_eq!(m, NONE_U32);
                } else {
                    assert_eq!(m, expected);
                    expected += 1;
                }
            }
            assert_eq!((expected - 100) as usize, live);
            let mut dst = vec![999u32; 7];
            let src: Vec<u32> = (0..(n_par as u32)).collect();
            extend_compact_map_exec(&mut dst, src, &par_state, &chunks, live, 64, exec, 3, |v| {
                v * 2 + 1
            });
            assert_eq!(dst.len(), 7 + live);
            let mut k = 7usize;
            for (i, &st) in par_state.iter().enumerate() {
                if st != STATE_DEAD {
                    assert_eq!(dst[k], (i as u32) * 2 + 1);
                    k += 1;
                }
            }
        }

        let w = 128u32;
        let h = 64u32;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let left_rect = TileRect {
            x0: 0,
            x1: 64,
            y0: 0,
            y1: 64,
        };
        let right_rect = TileRect {
            x0: 64,
            x1: 128,
            y0: 0,
            y1: 64,
        };
        let dense_all = gen_dense_defects_xorshift(w, h, 0xA5A5_1280_0007);
        let mut left_defs: Vec<u32> = dense_all
            .iter()
            .copied()
            .filter(|&d| (d % w) < 64)
            .collect();
        if (left_defs.len() & 1) != 0 {
            left_defs.pop();
        }

        {
            let mut global = GlobalNodeArena::new(w, h);
            let (mut left_lease, right_lease) = global.lease().split_x(64);
            let left = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                left_rect,
                &left_defs,
                &mut left_lease,
            )
            .expect("left");
            assert!(left.count_dead_regions() > 0);
            let right_empty = TileArena::new_shared(right_rect, 64, 0);
            let (mut merged, mut merged_lease) = merge_shared_tiles(
                left,
                right_empty,
                left_lease,
                right_lease,
                false,
                ParallelExecutor::SpinPool,
                1,
            );
            assert_eq!(merged.count_dead_regions(), 0);
            assert_eq!(merged.tw_div.divisor(), w);
            let mut backing = SharedGlobalBacking::new(&mut merged_lease);
            resume_merged_arena_with_backing::<false, false, true, _>(
                &grid,
                None,
                &mut merged,
                &mut backing,
            )
            .expect("resume empty right");
            let defects: Vec<NodeId> = left_defs.iter().copied().map(NodeId).collect();
            let (pairs, total_weight, winding) =
                extract_matching_tiled::<false, true>(&grid, &merged, None).expect("extract");
            let dual_obj = compute_dual_objective_2x_tiled(&merged);
            let sol = MatchingSolution {
                total_weight,
                dual_objective_2x: dual_obj,
                pairs,
                homology_winding: winding,
                stats: merged.stats,
            };
            let cert =
                build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
            crate::certificate::verify_primal_dual_certificate(
                &grid,
                WeightMode::UnitWeight,
                &defects,
                None,
                &sol,
                &cert,
            )
            .expect("cert empty right");
        }

        {
            let right_sparse = vec![10 * w + 70, 10 * w + 72, 20 * w + 80, 20 * w + 82];
            let mut all_defs = left_defs.clone();
            all_defs.extend_from_slice(&right_sparse);
            let mut global = GlobalNodeArena::new(w, h);
            let (mut left_lease, mut right_lease) = global.lease().split_x(64);
            let left = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                left_rect,
                &left_defs,
                &mut left_lease,
            )
            .expect("left dense");
            let right = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                right_rect,
                &right_sparse,
                &mut right_lease,
            )
            .expect("right sparse");
            assert!(left.count_dead_regions() > 0);
            assert_eq!(right.count_dead_regions(), 0);
            let (mut merged, mut merged_lease) = merge_shared_tiles(
                left,
                right,
                left_lease,
                right_lease,
                false,
                ParallelExecutor::SpinPool,
                1,
            );
            assert_eq!(merged.count_dead_regions(), 0);
            let mut backing = SharedGlobalBacking::new(&mut merged_lease);
            resume_merged_arena_with_backing::<false, false, true, _>(
                &grid,
                None,
                &mut merged,
                &mut backing,
            )
            .expect("resume first_dead_only");
            let defects: Vec<NodeId> = all_defs.iter().copied().map(NodeId).collect();
            let (pairs, total_weight, winding) =
                extract_matching_tiled::<false, true>(&grid, &merged, None).expect("extract");
            let dual_obj = compute_dual_objective_2x_tiled(&merged);
            let sol = MatchingSolution {
                total_weight,
                dual_objective_2x: dual_obj,
                pairs,
                homology_winding: winding,
                stats: merged.stats,
            };
            let cert =
                build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
            crate::certificate::verify_primal_dual_certificate(
                &grid,
                WeightMode::UnitWeight,
                &defects,
                None,
                &sol,
                &cert,
            )
            .expect("cert first_dead_only");
        }

        {
            let mut left_sparse = Vec::new();
            for row in 0..32u32 {
                for col in 0..16u32 {
                    let x = col * 4;
                    let y = row * 2;
                    left_sparse.push(y * w + x);
                    left_sparse.push(y * w + x + 1);
                }
            }
            let right_small_dense: Vec<u32> = dense_all
                .iter()
                .copied()
                .filter(|&d| (d % w) >= 64 && (d % w) < 96 && (d / w) < 28)
                .collect();
            let mut right_trimmed = right_small_dense;
            if (right_trimmed.len() & 1) != 0 {
                right_trimmed.pop();
            }
            let mut all_defs = left_sparse.clone();
            all_defs.extend_from_slice(&right_trimmed);
            let mut global = GlobalNodeArena::new(w, h);
            let (mut left_lease, mut right_lease) = global.lease().split_x(64);
            let left = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                left_rect,
                &left_sparse,
                &mut left_lease,
            )
            .expect("left clean");
            let right = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                right_rect,
                &right_trimmed,
                &mut right_lease,
            )
            .expect("right dead");
            assert_eq!(left.count_dead_regions(), 0);
            assert!(right.count_dead_regions() > 0);
            assert!(left.state.len() > right.state.len() - right.count_dead_regions());
            let (mut merged, mut merged_lease) = merge_shared_tiles(
                left,
                right,
                left_lease,
                right_lease,
                false,
                ParallelExecutor::Rayon,
                2,
            );
            assert_eq!(merged.count_dead_regions(), 0);
            let mut backing = SharedGlobalBacking::new(&mut merged_lease);
            resume_merged_arena_with_backing::<false, false, true, _>(
                &grid,
                None,
                &mut merged,
                &mut backing,
            )
            .expect("resume second_dead_only");
            let defects: Vec<NodeId> = all_defs.iter().copied().map(NodeId).collect();
            let (pairs, total_weight, winding) =
                extract_matching_tiled::<false, true>(&grid, &merged, None).expect("extract");
            let dual_obj = compute_dual_objective_2x_tiled(&merged);
            let sol = MatchingSolution {
                total_weight,
                dual_objective_2x: dual_obj,
                pairs,
                homology_winding: winding,
                stats: merged.stats,
            };
            let cert =
                build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
            crate::certificate::verify_primal_dual_certificate(
                &grid,
                WeightMode::UnitWeight,
                &defects,
                None,
                &sol,
                &cert,
            )
            .expect("cert second_dead_only");
        }
    }

    #[test]
    fn pack_edge_event_u32_boundary_and_max_node_roundtrip() {
        let max_u = MAX_EDGE_EVENT_NODES - 1;
        let nodes = [0u32, 1, 7, 1024, 100_000_000, max_u];
        let dirs = [DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN, DIR_BOUNDARY];
        for &u in &nodes {
            for &dir in &dirs {
                let packed: u32 = pack_edge_event(u, dir);
                let (unpacked_u, unpacked_dir) = unpack_edge_event(packed);
                assert_eq!(unpacked_u, u);
                assert_eq!(unpacked_dir, dir);
            }
        }
    }

    #[test]
    fn global_node_arena_zero_init_and_r_plus_one_encoding_including_region_zero() {
        let mut g = GlobalNodeArena::new(16, 16);
        assert!(g.owner.get_mut().iter().all(|&x| x == 0));
        assert!(g.source_leaf.get_mut().iter().all(|&x| x == 0));
        assert!(g.vert_next.get_mut().iter().all(|&x| x == 0));
        assert!(g.frozen_excess.get_mut().iter().all(|&x| x == 0));

        let rect = TileRect {
            x0: 0,
            x1: 16,
            y0: 0,
            y1: 16,
        };
        let mut dummy = TileArena::new_shared_for_mode(rect, 64, 4, true);
        {
            let mut lease = g.lease();
            let mut backing = SharedGlobalBacking::new(&mut lease);
            assert_eq!(backing.owner(&dummy, 0), NONE_U32);
            assert_eq!(backing.owner(&dummy, 255), NONE_U32);

            backing.set_owner(&mut dummy, 0, 0);
            backing.set_source_leaf(&mut dummy, 0, 0);
            backing.set_vert_next(&mut dummy, 0, NONE_U32);
            assert_eq!(backing.owner(&dummy, 0), 0);

            backing.set_owner(&mut dummy, 17, 42);
            backing.set_source_leaf(&mut dummy, 17, 5);
            backing.set_vert_next(&mut dummy, 17, NONE_U32);
            assert_eq!(backing.owner(&dummy, 17), 42);

            backing.set_owner(&mut dummy, 17, NONE_U32);
            assert_eq!(backing.owner(&dummy, 17), NONE_U32);
        }

        assert_eq!(g.owner.get_mut()[0], 1);
        assert_eq!(g.owner.get_mut()[17], 0);
        assert_eq!(g.owner.get_mut()[255], 0);

        let (decoded_owner, _, _, _) = g.into_decoded_vecs();
        assert_eq!(decoded_owner[0], 0);
        assert_eq!(decoded_owner[17], NONE_U32);
        assert_eq!(decoded_owner[255], NONE_U32);
    }

    #[test]
    fn tile_arena_unit_weight_uses_radix_4_and_weighted_keeps_256() {
        let rect = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 32,
        };
        let unit = TileArena::new_shared_for_mode(rect, 64, 16, true);
        assert_eq!(unit.edge_queue.radix(), 4);
        assert_eq!(unit.seam_queue.radix(), 4);
        assert_eq!(unit.shrink_queue.radix(), 256);

        let weighted = TileArena::new_shared_for_mode(rect, 64, 16, false);
        assert_eq!(weighted.edge_queue.radix(), 256);
        assert_eq!(weighted.seam_queue.radix(), 256);
        assert_eq!(weighted.shrink_queue.radix(), 256);
    }

    #[test]
    fn lazy_singleton_trees_allocate_zero_slots_on_direct_pairing_and_pause_resume() {
        let w = 64u32;
        let h = 64u32;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        let mut left_defs = Vec::new();
        for row in 0..8u32 {
            let y = row * 8 + 3;
            left_defs.push(y * w + 4);
            left_defs.push(y * w + 6);
            left_defs.push(y * w + 16);
            left_defs.push(y * w + 18);
        }
        left_defs.push(32 * w + 31);

        let mut right_defs = Vec::new();
        for row in 0..8u32 {
            let y = row * 8 + 3;
            right_defs.push(y * w + 40);
            right_defs.push(y * w + 42);
            right_defs.push(y * w + 52);
            right_defs.push(y * w + 54);
        }
        right_defs.push(32 * w + 32);

        let left_rect = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 64,
        };
        let right_rect = TileRect {
            x0: 32,
            x1: 64,
            y0: 0,
            y1: 64,
        };

        let mut global = GlobalNodeArena::new(w, h);
        let (mut left_lease, mut right_lease) = global.lease().split_x(32);
        let left = solve_leaf_tile_shared::<false, false, true>(
            &grid,
            &cfg,
            None,
            left_rect,
            &left_defs,
            &mut left_lease,
        )
        .expect("left");
        let right = solve_leaf_tile_shared::<false, false, true>(
            &grid,
            &cfg,
            None,
            right_rect,
            &right_defs,
            &mut right_lease,
        )
        .expect("right");

        assert_eq!(left.peak_tree_slots, 0);
        assert_eq!(right.peak_tree_slots, 0);
        assert_eq!(left.paused_trees.len(), 1);
        assert!(!left.paused_trees[0].intact);
        assert!(left.paused_trees[0].members.is_empty());
        assert_eq!(right.paused_trees.len(), 1);
        assert!(!right.paused_trees[0].intact);
        assert!(right.paused_trees[0].members.is_empty());

        let (mut merged, mut merged_lease) = merge_shared_tiles(
            left,
            right,
            left_lease,
            right_lease,
            false,
            ParallelExecutor::SpinPool,
            1,
        );
        let mut backing = SharedGlobalBacking::new(&mut merged_lease);
        resume_merged_arena_with_backing::<false, false, true, _>(
            &grid,
            None,
            &mut merged,
            &mut backing,
        )
        .expect("resume");
        assert!(merged.paused_trees.is_empty());
        assert_eq!(merged.peak_tree_slots, 0);

        let mut all_defs: Vec<NodeId> = left_defs.iter().copied().map(NodeId).collect();
        all_defs.extend(right_defs.iter().copied().map(NodeId));
        let (pairs, total_weight, winding) =
            extract_matching_tiled::<false, true>(&grid, &merged, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&merged);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        assert_eq!(total_weight, 32 * 2 + 1);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding: winding,
            stats: merged.stats,
        };
        let cert = build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &all_defs,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert");
    }

    #[test]
    fn lazy_singleton_trees_grow_augment_vs_grown_and_keep_peak_slots_small() {
        let w = 128u32;
        let h = 128u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        let mut defects_u32 = Vec::new();
        for y in (4..124).step_by(4) {
            for x in (4..124).step_by(6) {
                defects_u32.push(y * w + x);
                defects_u32.push(y * w + x + 2);
            }
        }
        defects_u32.push(2 * w + 10);
        defects_u32.push(2 * w + 14);
        defects_u32.push(2 * w + 16);
        defects_u32.push(2 * w + 26);

        let mut tile_defects = vec![Vec::new(); 4];
        for &d in &defects_u32 {
            let (gy, gx) = grid.divmod_width(d);
            tile_defects[usize::from(gy >= 64) * 2 + usize::from(gx >= 64)].push(d);
        }

        let x_cuts = [0u32, 64, 128];
        let y_cuts = [0u32, 64, 128];
        let mut global = GlobalNodeArena::new(w, h);
        let (root, _root_lease) = solve_subtree_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            &x_cuts,
            &y_cuts,
            2,
            &tile_defects,
            0,
            2,
            0,
            2,
            global.lease(),
            ParallelExecutor::SpinPool,
            3,
        )
        .expect("solve");

        assert!(
            (root.peak_tree_slots as usize) < defects_u32.len() / 4,
            "peak_tree_slots={} defects={}",
            root.peak_tree_slots,
            defects_u32.len()
        );
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let (pairs, total_weight, winding) =
            extract_matching_tiled::<true, true>(&grid, &root, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&root);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding: winding,
            stats: root.stats,
        };
        let cert = build_dual_certificate_tiled(&root, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert");
    }

    #[test]
    fn lazy_singleton_boundary_paused_augment_and_release_solver_only_buffers() {
        let w = 64u32;
        let h = 64u32;
        let open_topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let open_grid = ImplicitGrid::new(open_topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        let mut open_defs = vec![
            0u32,
            w + 63,
            63 * w + 1,
            62 * w + 63,
            10 * w + 31,
            10 * w + 28,
            10 * w + 26,
            10 * w + 22,
            10 * w + 33,
            31 * w + 15,
            32 * w + 15,
            40 * w + 29,
            40 * w + 31,
            40 * w + 34,
        ];
        open_defs.sort_unstable();
        open_defs.dedup();
        let mut tile_defects = vec![Vec::new(); 4];
        for &d in &open_defs {
            let (gy, gx) = open_grid.divmod_width(d);
            tile_defects[usize::from(gy >= 32) * 2 + usize::from(gx >= 32)].push(d);
        }
        let x_cuts = [0u32, 32, 64];
        let y_cuts = [0u32, 32, 64];
        let mut global = GlobalNodeArena::new(w, h);
        let (mut root, _root_lease) = solve_subtree_shared::<false, true, true>(
            &open_grid,
            &cfg,
            None,
            &x_cuts,
            &y_cuts,
            2,
            &tile_defects,
            0,
            2,
            0,
            2,
            global.lease(),
            ParallelExecutor::SpinPool,
            3,
        )
        .expect("open solve");
        let _ = _root_lease;
        drop(global);

        root.release_solver_only_buffers(false);
        assert_eq!(root.uf_parent.capacity(), 0);
        assert_eq!(root.uf_offset.capacity(), 0);
        assert_eq!(root.tree_slot.capacity(), 0);
        assert_eq!(root.owned_head.capacity(), 0);
        assert_eq!(root.paused_trees.capacity(), 0);
        assert_eq!(root.tree_slots.capacity(), 0);
        assert_eq!(root.rebase_stack.capacity(), 0);

        let defects: Vec<NodeId> = open_defs.iter().copied().map(NodeId).collect();
        let (pairs, total_weight, winding) =
            extract_matching_tiled::<false, true>(&open_grid, &root, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&root);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding: winding,
            stats: root.stats,
        };
        let cert =
            build_dual_certificate_tiled(&root, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &open_grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid open cert after solver-only drops");
    }

    #[test]
    fn merge_shared_tiles_skips_tree_slot_when_no_paused_and_zero_inits_when_paused() {
        let w = 64u32;
        let h = 32u32;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: true,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let left_rect = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 32,
        };
        let right_rect = TileRect {
            x0: 32,
            x1: 64,
            y0: 0,
            y1: 32,
        };

        {
            let mut global = GlobalNodeArena::new(w, h);
            let (mut left_lease, mut right_lease) = global.lease().split_x(32);
            let left = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                left_rect,
                &[4 * w + 4, 4 * w + 5, 16 * w + 10, 16 * w + 11],
                &mut left_lease,
            )
            .expect("left");
            let right = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                right_rect,
                &[8 * w + 40, 8 * w + 41, 20 * w + 50, 20 * w + 51],
                &mut right_lease,
            )
            .expect("right");
            assert!(left.paused_trees.is_empty());
            assert!(right.paused_trees.is_empty());
            let (merged, _merged_lease) = merge_shared_tiles(
                left,
                right,
                left_lease,
                right_lease,
                false,
                ParallelExecutor::SpinPool,
                1,
            );
            assert!(merged.paused_trees.is_empty());
            assert!(merged.tree_slot.is_empty());
            assert_eq!(merged.tree_slot.capacity(), 0);
            assert!(global.frozen_excess.get_mut().iter().all(|&x| x == 0));
        }

        {
            let mut global = GlobalNodeArena::new(w, h);
            let (mut left_lease, mut right_lease) = global.lease().split_x(32);
            let left = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                left_rect,
                &[12 * w + 31],
                &mut left_lease,
            )
            .expect("left paused");
            let right = solve_leaf_tile_shared::<false, false, true>(
                &grid,
                &cfg,
                None,
                right_rect,
                &[12 * w + 32],
                &mut right_lease,
            )
            .expect("right paused");
            let (merged, _merged_lease) = merge_shared_tiles(
                left,
                right,
                left_lease,
                right_lease,
                false,
                ParallelExecutor::SpinPool,
                1,
            );
            assert_eq!(merged.paused_trees.len(), 2);
            assert!(merged.tree_slot.len() >= merged.state.len());
            assert!(merged.tree_slot.iter().all(|&x| x == NO_TREE_SLOT));
        }
    }

    #[test]
    fn demand_zero_parent_blossom_uf_and_region_zero_roundtrip() {
        let rect = TileRect {
            x0: 0,
            x1: 64,
            y0: 0,
            y1: 64,
        };
        let mut arena = TileArena::new_shared_for_mode(rect, 64, 1_000, true);
        assert!(arena.parent_blossom.len() >= 1_000);
        assert!(arena.parent_blossom.iter().all(|&x| x == 0));
        assert!(arena.uf_parent.iter().all(|&x| x == 0));
        assert!(arena.uf_offset.iter().all(|&x| x == 0));
        assert!(arena.tree_slot.iter().all(|&x| x == NO_TREE_SLOT));

        let b0_meta = arena.compact_blossom_meta.len() as u32;
        arena.compact_blossom_meta.push(CompactBlossomMeta {
            start: 0,
            len: 3,
            match_my_leaf: 1,
        });
        let b0 = arena.push_region(BLOSSOM_TAG | b0_meta, STATE_FROZEN, 4, NONE_U32, NONE_U32);
        assert_eq!(b0, 0);
        let l1 = arena.push_region(10, STATE_FROZEN, 2, 10, NONE_U32);
        let l2 = arena.push_region(12, STATE_FROZEN, 2, 12, NONE_U32);
        let l3 = arena.push_region(14, STATE_FROZEN, 2, 14, NONE_U32);
        let l4 = arena.push_region(20, STATE_FROZEN, 2, 20, NONE_U32);

        arena.set_parent_blossom(l1, b0);
        arena.set_parent_blossom(l2, b0);
        arena.set_parent_blossom(l3, b0);
        arena.set_uf_parent(l1, b0);
        arena.set_uf_offset(l1, 2);
        arena.set_uf_parent(l2, b0);
        arena.set_uf_offset(l2, 2);
        arena.set_uf_parent(l3, b0);
        arena.set_uf_offset(l3, 2);

        assert_eq!(arena.parent_blossom[l1 as usize], 1);
        assert_eq!(arena.parent_blossom_of(l1), 0);
        assert_eq!(arena.parent_blossom_of(b0), NONE_U32);
        assert_eq!(arena.parent_blossom_of(l4), NONE_U32);
        assert_eq!(arena.find_top_and_offset(l1), (0, 2));
        assert_eq!(arena.find_top_and_offset(b0), (0, 0));
        assert_eq!(arena.find_top_and_offset(l4), (l4, 0));
        assert_eq!(arena.parent_blossom[l4 as usize], 0);
        assert_eq!(arena.uf_parent[l4 as usize], 0);
        assert_eq!(arena.uf_offset[l4 as usize], 0);

        arena.match_region[b0 as usize] = l4;
        arena.match_region[l4 as usize] = b0;
        assert_eq!(arena.match_my_leaf_of(b0), l1);
        assert_eq!(arena.match_peer_leaf_of(b0), l4);
        assert_eq!(arena.match_my_leaf_of(l4), l4);
        assert_eq!(arena.match_peer_leaf_of(l4), l1);
    }

    #[test]
    fn lockstep_lca_epoch_pair_wraparound_never_zero_or_equal() {
        let rect = TileRect {
            x0: 0,
            x1: 8,
            y0: 0,
            y1: 8,
        };
        let mut arena = TileArena::new_shared(rect, 64, 8);
        let r = arena.push_region(0, STATE_PLUS, 0, 0, NONE_U32);
        let slot = arena.ensure_tree_slot(r);
        arena.tree_slots[slot].lca_stamp = u32::MAX - 1;

        for start_epoch in [0u32, 10, u32::MAX - 3, u32::MAX - 2, u32::MAX - 1, u32::MAX] {
            arena.lca_epoch = start_epoch;
            arena.tree_slots[slot].lca_stamp = 77;
            let (ea, eb) = arena.next_lca_epoch_pair();
            assert_ne!(ea, 0);
            assert_ne!(eb, 0);
            assert_ne!(ea, eb);
            if start_epoch >= u32::MAX - 2 {
                assert_eq!(arena.tree_slots[slot].lca_stamp, 0);
                assert_eq!(ea, 1);
                assert_eq!(eb, 2);
            }
        }
    }

    #[test]
    fn outer_seam_paused_tree_skips_unpause_on_intermediate_merge_and_resumes_when_opened() {
        let w = 64u32;
        let h = 64u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let r0 = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 32,
        };
        let r1 = TileRect {
            x0: 32,
            x1: 64,
            y0: 0,
            y1: 32,
        };
        let r2 = TileRect {
            x0: 0,
            x1: 32,
            y0: 32,
            y1: 64,
        };
        let r3 = TileRect {
            x0: 32,
            x1: 64,
            y0: 32,
            y1: 64,
        };
        let defects_u32 = [8u32, 8 * w + 40, 8 * w + 42, (h - 1) * w + 8];
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let mut global = GlobalNodeArena::new(w, h);
        let (top_l, bot_l) = global.lease().split_y(32);
        let (mut l0, mut l1) = top_l.split_x(32);
        let (mut l2, mut l3) = bot_l.split_x(32);

        let t0 = solve_leaf_tile_shared::<true, false, true>(&grid, &cfg, None, r0, &[8], &mut l0)
            .expect("t0");
        assert_eq!(t0.paused_trees.len(), 1);
        assert_eq!(t0.paused_trees[0].blocking_seam_mask, SEAM_TOP);

        let t1 = solve_leaf_tile_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            r1,
            &[8 * w + 40, 8 * w + 42],
            &mut l1,
        )
        .expect("t1");
        assert!(t1.paused_trees.is_empty());

        let (mut top, mut top_lease) =
            merge_shared_tiles(t0, t1, l0, l1, true, ParallelExecutor::SpinPool, 1);
        assert_eq!(top.paused_trees.len(), 1);
        assert_eq!(top.paused_trees[0].blocking_seam_mask, SEAM_TOP);

        let mut backing_top = SharedGlobalBacking::new(&mut top_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut top,
            &mut backing_top,
        )
        .expect("intermediate top resume");
        assert_eq!(top.paused_trees.len(), 1);
        assert_eq!(top.paused_trees[0].blocking_seam_mask, SEAM_TOP);
        assert_eq!(top.stats.augmentations, 1);

        let t2 = solve_leaf_tile_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            r2,
            &[(h - 1) * w + 8],
            &mut l2,
        )
        .expect("t2");
        assert_eq!(t2.paused_trees.len(), 1);
        assert_eq!(t2.paused_trees[0].blocking_seam_mask, SEAM_BOTTOM);
        let t3 = solve_leaf_tile_shared::<true, false, true>(&grid, &cfg, None, r3, &[], &mut l3)
            .expect("t3");
        let (mut bot, mut bot_lease) =
            merge_shared_tiles(t2, t3, l2, l3, true, ParallelExecutor::SpinPool, 1);
        assert_eq!(bot.paused_trees.len(), 1);
        assert_eq!(bot.paused_trees[0].blocking_seam_mask, SEAM_BOTTOM);
        let mut backing_bot = SharedGlobalBacking::new(&mut bot_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut bot,
            &mut backing_bot,
        )
        .expect("intermediate bot resume");
        assert_eq!(bot.paused_trees.len(), 1);
        assert_eq!(bot.paused_trees[0].blocking_seam_mask, SEAM_BOTTOM);

        let (mut full, mut full_lease) =
            merge_shared_tiles(top, bot, top_lease, bot_lease, true, ParallelExecutor::SpinPool, 1);
        assert_eq!(full.paused_trees.len(), 2);
        assert!(full
            .paused_trees
            .iter()
            .all(|pt| pt.blocking_seam_mask == SEAM_ALL));
        let mut backing_full = SharedGlobalBacking::new(&mut full_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut full,
            &mut backing_full,
        )
        .expect("final vertical resume");
        assert!(full.paused_trees.is_empty());

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<true, true>(&grid, &full, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&full);
        assert_eq!(total_weight, 3);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: full.stats,
        };
        let cert = build_dual_certificate_tiled(&full, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid full cert");
    }

    #[test]
    fn kept_outer_seam_multinode_paused_tree_disturbed_via_ensure_tree_slot_resumes_and_verifies() {
        let w = 64u32;
        let h = 64u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let r0 = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 32,
        };
        let r1 = TileRect {
            x0: 32,
            x1: 64,
            y0: 0,
            y1: 32,
        };
        let r2 = TileRect {
            x0: 0,
            x1: 32,
            y0: 32,
            y1: 64,
        };
        let r3 = TileRect {
            x0: 32,
            x1: 64,
            y0: 32,
            y1: 64,
        };

        let c_node = 4 * w + 26;
        let a_node = 4 * w + 29;
        let b_node = w + 29;
        let d_node = 3 * w + 32;
        let all_defects_u32 = [c_node, a_node, b_node, d_node];
        let all_defects: Vec<NodeId> = all_defects_u32.iter().copied().map(NodeId).collect();

        let mut global = GlobalNodeArena::new(w, h);
        let (top_l, bot_l) = global.lease().split_y(32);
        let (mut l0, mut l1) = top_l.split_x(32);
        let (mut l2, mut l3) = bot_l.split_x(32);

        let t0 = solve_leaf_tile_shared::<true, false, true>(
            &grid,
            &cfg,
            None,
            r0,
            &[a_node, b_node, c_node],
            &mut l0,
        )
        .expect("t0");
        assert_eq!(t0.paused_trees.len(), 1);
        assert!(t0.paused_trees[0].intact);
        assert_eq!(t0.paused_trees[0].members.len(), 3);
        assert_eq!(t0.paused_trees[0].blocking_seam_mask, SEAM_TOP);

        let t1 =
            solve_leaf_tile_shared::<true, false, true>(&grid, &cfg, None, r1, &[d_node], &mut l1)
                .expect("t1");
        assert_eq!(t1.paused_trees.len(), 1);
        assert_eq!(t1.paused_trees[0].blocking_seam_mask, SEAM_LEFT);

        let (mut top, mut top_lease) =
            merge_shared_tiles(t0, t1, l0, l1, true, ParallelExecutor::SpinPool, 1);
        assert_eq!(top.paused_trees.len(), 2);
        assert_eq!(top.paused_trees[0].blocking_seam_mask, SEAM_TOP);
        assert!(top.paused_trees[0].intact);
        assert_eq!(top.paused_trees[1].blocking_seam_mask, SEAM_ALL);

        let mut backing_top = SharedGlobalBacking::new(&mut top_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut top,
            &mut backing_top,
        )
        .expect("horizontal merge resume");

        assert!(
            !top.paused_trees.is_empty(),
            "kept tree must remain tracked or match via disturbance"
        );
        let disturbed = top
            .paused_trees
            .iter()
            .any(|pt| !pt.intact && pt.blocking_seam_mask == SEAM_ALL);
        assert!(
            disturbed,
            "expected active tree to disturb kept outer-seam paused tree via ensure_tree_slot"
        );

        let t2 = solve_leaf_tile_shared::<true, false, true>(&grid, &cfg, None, r2, &[], &mut l2)
            .expect("t2");
        let t3 = solve_leaf_tile_shared::<true, false, true>(&grid, &cfg, None, r3, &[], &mut l3)
            .expect("t3");
        let (bot, bot_lease) =
            merge_shared_tiles(t2, t3, l2, l3, true, ParallelExecutor::SpinPool, 1);

        let (mut full, mut full_lease) =
            merge_shared_tiles(top, bot, top_lease, bot_lease, true, ParallelExecutor::SpinPool, 1);
        let mut backing_full = SharedGlobalBacking::new(&mut full_lease);
        resume_merged_arena_with_backing::<true, false, true, _>(
            &grid,
            None,
            &mut full,
            &mut backing_full,
        )
        .expect("final vertical resume");
        assert!(full.paused_trees.is_empty());

        let (pairs, total_weight, homology_winding) =
            extract_matching_tiled::<true, true>(&grid, &full, None).expect("extract");
        let dual_obj = compute_dual_objective_2x_tiled(&full);
        assert_eq!(dual_obj, (total_weight as i64) * 2);
        let sol = MatchingSolution {
            total_weight,
            dual_objective_2x: dual_obj,
            pairs,
            homology_winding,
            stats: full.stats,
        };
        let cert = build_dual_certificate_tiled(&full, (w * h) as usize, total_weight, dual_obj);
        crate::certificate::verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &all_defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert after disturbed kept paused tree");

        let mut serial_arena =
            crate::arena::SolverArena::new((w * h) as usize, cfg.bucket_queue_radix);
        let (serial_sol, _) = crate::serial_blossom::solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &cfg,
            &mut serial_arena,
            &all_defects,
            None,
            false,
        )
        .expect("serial");
        assert_eq!(total_weight, serial_sol.total_weight);
    }

    #[test]
    fn sparse_owned_head_parallel_remap_above_8192_inplace_and_with_map() {
        let w = 512u32;
        let h = 512u32;
        let rect = TileRect {
            x0: 0,
            x1: w,
            y0: 0,
            y1: h,
        };
        let n_regs = 10_500usize;
        for exec in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let mut global_inplace = GlobalNodeArena::new(w, h);
            let mut lease_in = global_inplace.lease();
            let mut arena_in = TileArena::new_shared(rect, 64, n_regs);
            let mut backing_in = SharedGlobalBacking::new(&mut lease_in);
            let mut owned_nodes = Vec::with_capacity(n_regs * 2);
            for i in 0..n_regs {
                let v0 = (i as u32) * 19;
                let v1 = v0 + 1;
                let r = arena_in.push_region(v0, STATE_FROZEN, 1, v1, NONE_U32);
                backing_in.set_owner(&mut arena_in, v0, r);
                backing_in.set_source_leaf(&mut arena_in, v0, r);
                backing_in.set_vert_next(&mut arena_in, v0, NONE_U32);
                backing_in.set_owner(&mut arena_in, v1, r);
                backing_in.set_source_leaf(&mut arena_in, v1, r);
                backing_in.set_vert_next(&mut arena_in, v1, v0);
                arena_in.owned_count += 2;
                owned_nodes.push((v0, r));
                owned_nodes.push((v1, r));
            }
            assert!(arena_in.owned_head.len() > 8_192);
            assert!(u64::from(arena_in.owned_count) * 4 < u64::from(rect.num_nodes()));

            let r_off = 5_000u32;
            remap_global_nodes_inplace(&mut lease_in, &arena_in, r_off, exec, 3);
            let backing_in = SharedGlobalBacking::new(&mut lease_in);
            for &(v, orig_r) in &owned_nodes {
                assert_eq!(backing_in.owner(&arena_in, v), orig_r + r_off);
                assert_eq!(backing_in.source_leaf(&arena_in, v), orig_r + r_off);
            }

            let mut global_map = GlobalNodeArena::new(w, h);
            let mut lease_map = global_map.lease();
            let mut arena_map = TileArena::new_shared(rect, 64, n_regs + 2_000);
            let mut backing_map = SharedGlobalBacking::new(&mut lease_map);
            let mut map = Vec::with_capacity(n_regs + 2_000);
            let mut next_id = 7_000u32;
            let mut expected = Vec::with_capacity(n_regs * 2);
            for i in 0..(n_regs + 2_000) {
                if i % 6 == 0 {
                    arena_map.push_region(NONE_U32, STATE_DEAD, 0, NONE_U32, NONE_U32);
                    map.push(NONE_U32);
                } else {
                    let v0 = (i as u32) * 19;
                    let v1 = v0 + 1;
                    let r = arena_map.push_region(v0, STATE_FROZEN, 1, v1, NONE_U32);
                    backing_map.set_owner(&mut arena_map, v0, r);
                    backing_map.set_source_leaf(&mut arena_map, v0, r);
                    backing_map.set_vert_next(&mut arena_map, v0, NONE_U32);
                    backing_map.set_owner(&mut arena_map, v1, r);
                    backing_map.set_source_leaf(&mut arena_map, v1, r);
                    backing_map.set_vert_next(&mut arena_map, v1, v0);
                    arena_map.owned_count += 2;
                    map.push(next_id);
                    expected.push((v0, next_id));
                    expected.push((v1, next_id));
                    next_id += 1;
                }
            }
            assert!(arena_map.owned_head.len() > 8_192);
            assert!(u64::from(arena_map.owned_count) * 4 < u64::from(rect.num_nodes()));

            remap_global_nodes_with_map(&mut lease_map, &arena_map, &map, exec, 3);
            let backing_map = SharedGlobalBacking::new(&mut lease_map);
            for &(v, exp_r) in &expected {
                assert_eq!(backing_map.owner(&arena_map, v), exp_r);
                assert_eq!(backing_map.source_leaf(&arena_map, v), exp_r);
            }
        }
    }

    #[test]
    fn parallel_merge_above_32k_dead_zero_and_dead_nonzero_spinpool_and_rayon() {
        let w = 384u32;
        let h = 384u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let defects_u32 = gen_dense_defects_xorshift(w, h, 0x0003_C0DE_0046);
        let defects: Vec<NodeId> = defects_u32.iter().copied().map(NodeId).collect();
        let left_rect = TileRect {
            x0: 0,
            x1: w / 2,
            y0: 0,
            y1: h,
        };
        let right_rect = TileRect {
            x0: w / 2,
            x1: w,
            y0: 0,
            y1: h,
        };
        let mut left_defs = Vec::new();
        let mut right_defs = Vec::new();
        for &d in &defects_u32 {
            let (_, gx) = grid.divmod_width(d);
            if gx < w / 2 {
                left_defs.push(d);
            } else {
                right_defs.push(d);
            }
        }
        assert!(left_defs.len() >= 35_000);
        assert!(right_defs.len() >= 35_000);

        let mut left_zero_dead = Vec::new();
        for y in 0..h {
            for x in (0..(w / 2)).step_by(3) {
                if x + 1 < w / 2 {
                    left_zero_dead.push(y * w + x);
                    left_zero_dead.push(y * w + x + 1);
                }
            }
        }
        let mut right_zero_dead = Vec::new();
        for y in 0..h {
            for x in ((w / 2)..w).step_by(3) {
                if x + 1 < w {
                    right_zero_dead.push(y * w + x);
                    right_zero_dead.push(y * w + x + 1);
                }
            }
        }
        assert!(left_zero_dead.len() >= 45_000);
        assert!(right_zero_dead.len() >= 45_000);

        for exec in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let cfg_d1 = SolverConfig {
                parallel_threads: 4,
                tile_grid: Some((2, 1)),
                enable_dist1_prematch: true,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            };
            let mut global_zz = GlobalNodeArena::new(w, h);
            let (mut tl_zz_l, mut tr_zz_l) = global_zz.lease().split_x(w / 2);
            let tl_zz = solve_leaf_tile_shared::<true, false, true>(
                &grid,
                &cfg_d1,
                None,
                left_rect,
                &left_zero_dead,
                &mut tl_zz_l,
            )
            .expect("tl_zz");
            let tr_zz = solve_leaf_tile_shared::<true, false, true>(
                &grid,
                &cfg_d1,
                None,
                right_rect,
                &right_zero_dead,
                &mut tr_zz_l,
            )
            .expect("tr_zz");
            assert_eq!(tl_zz.count_dead_regions(), 0);
            assert_eq!(tr_zz.count_dead_regions(), 0);
            assert!(tl_zz.state.len() >= 32_768 && tr_zz.state.len() >= 32_768);
            let (merged_zz, _merged_zz_l) =
                merge_shared_tiles(tl_zz, tr_zz, tl_zz_l, tr_zz_l, true, exec, 3);
            assert_eq!(merged_zz.count_dead_regions(), 0);
            let (_, w_zz, _) =
                extract_matching_tiled::<true, true>(&grid, &merged_zz, None).expect("extract");
            assert_eq!(w_zz, ((left_zero_dead.len() + right_zero_dead.len()) / 2) as u64);

            let cfg_no_d1 = SolverConfig {
                parallel_threads: 4,
                tile_grid: Some((2, 1)),
                enable_dist1_prematch: false,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            };
            let mut global_zn = GlobalNodeArena::new(w, h);
            let (mut tl_zn_l, mut tr_zn_l) = global_zn.lease().split_x(w / 2);
            let tl_zn = solve_leaf_tile_shared::<true, false, true>(
                &grid,
                &cfg_d1,
                None,
                left_rect,
                &left_zero_dead,
                &mut tl_zn_l,
            )
            .expect("tl_zn");
            let right_smaller: Vec<u32> = right_defs.iter().copied().take(34_000).collect();
            let tr_zn = solve_leaf_tile_shared::<true, false, true>(
                &grid,
                &cfg_no_d1,
                None,
                right_rect,
                &right_smaller,
                &mut tr_zn_l,
            )
            .expect("tr_zn");
            assert_eq!(tl_zn.count_dead_regions(), 0);
            assert!(tr_zn.count_dead_regions() > 0);
            assert!(tl_zn.state.len() >= 32_768 && tr_zn.state.len() >= 32_768);
            assert!(tl_zn.state.len() > tr_zn.state.len() - tr_zn.count_dead_regions());
            let (mut merged_zn, mut merged_zn_l) =
                merge_shared_tiles(tl_zn, tr_zn, tl_zn_l, tr_zn_l, true, exec, 3);
            assert_eq!(merged_zn.count_dead_regions(), 0);
            let mut backing_zn = SharedGlobalBacking::new(&mut merged_zn_l);
            resume_merged_arena_with_backing::<true, false, true, _>(
                &grid,
                None,
                &mut merged_zn,
                &mut backing_zn,
            )
            .expect("resume zn");
            let mut zn_defects: Vec<NodeId> = left_zero_dead.iter().copied().map(NodeId).collect();
            zn_defects.extend(right_smaller.iter().copied().map(NodeId));
            let (pairs_zn, w_zn, hw_zn) =
                extract_matching_tiled::<true, true>(&grid, &merged_zn, None).expect("extract");
            let dual_zn = compute_dual_objective_2x_tiled(&merged_zn);
            assert_eq!(dual_zn, (w_zn as i64) * 2);
            let sol_zn = MatchingSolution {
                total_weight: w_zn,
                dual_objective_2x: dual_zn,
                pairs: pairs_zn,
                homology_winding: hw_zn,
                stats: merged_zn.stats,
            };
            let cert_zn =
                build_dual_certificate_tiled(&merged_zn, (w * h) as usize, w_zn, dual_zn);
            crate::certificate::verify_primal_dual_certificate(
                &grid,
                WeightMode::UnitWeight,
                &zn_defects,
                None,
                &sol_zn,
                &cert_zn,
            )
            .expect("valid zn cert");
        }

        let mut expected_weight = None;
        for &enable_dist1 in &[true, false] {
            let cfg = SolverConfig {
                parallel_threads: 4,
                tile_grid: Some((2, 1)),
                enable_dist1_prematch: enable_dist1,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            };
            for exec in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
                let mut global = GlobalNodeArena::new(w, h);
                let (mut l_lease, mut r_lease) = global.lease().split_x(w / 2);
                let t_left = solve_leaf_tile_shared::<true, false, true>(
                    &grid,
                    &cfg,
                    None,
                    left_rect,
                    &left_defs,
                    &mut l_lease,
                )
                .expect("left");
                let t_right = solve_leaf_tile_shared::<true, false, true>(
                    &grid,
                    &cfg,
                    None,
                    right_rect,
                    &right_defs,
                    &mut r_lease,
                )
                .expect("right");
                assert!(t_left.state.len() >= 32_768);
                assert!(t_right.state.len() >= 32_768);
                if !enable_dist1 {
                    assert!(t_left.count_dead_regions() > 0 && t_right.count_dead_regions() > 0);
                }

                let (mut merged, mut merged_lease) =
                    merge_shared_tiles(t_left, t_right, l_lease, r_lease, true, exec, 3);
                let mut backing = SharedGlobalBacking::new(&mut merged_lease);
                resume_merged_arena_with_backing::<true, false, true, _>(
                    &grid,
                    None,
                    &mut merged,
                    &mut backing,
                )
                .expect("resume merged");

                let (pairs, total_weight, homology_winding) =
                    extract_matching_tiled::<true, true>(&grid, &merged, None).expect("extract");
                let dual_obj = compute_dual_objective_2x_tiled(&merged);
                assert_eq!(dual_obj, (total_weight as i64) * 2);
                let sol = MatchingSolution {
                    total_weight,
                    dual_objective_2x: dual_obj,
                    pairs,
                    homology_winding,
                    stats: merged.stats,
                };
                let cert =
                    build_dual_certificate_tiled(&merged, (w * h) as usize, total_weight, dual_obj);
                crate::certificate::verify_primal_dual_certificate(
                    &grid,
                    WeightMode::UnitWeight,
                    &defects,
                    None,
                    &sol,
                    &cert,
                )
                .expect("valid cert");
                match expected_weight {
                    None => expected_weight = Some(total_weight),
                    Some(w_exp) => assert_eq!(total_weight, w_exp),
                }
            }
        }
    }

    #[test]
    fn choose_tile_grid_non_power_of_two_balanced_and_power_of_two_preserved() {
        let cfg = |t: usize| SolverConfig {
            parallel_threads: t,
            tile_grid: None,
            ..SolverConfig::default()
        };
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(4)), (2, 2));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(6)), (3, 2));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(8)), (4, 2));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(9)), (3, 3));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(10)), (5, 2));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(12)), (4, 3));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(14)), (7, 2));
        assert_eq!(choose_tile_grid(10_000, 10_000, &cfg(16)), (4, 4));
    }

    #[test]
    fn weighted_find_top_and_offset_and_repair_dead_uf_parents_report_overflow() {
        let rect = TileRect {
            x0: 0,
            x1: 8,
            y0: 0,
            y1: 8,
        };
        let mut arena = TileArena::new_shared_for_mode(rect, 64, 4, false);
        let a = arena.push_region(0, STATE_FROZEN, 1_074_774_000, 0, NONE_U32);
        let b1 = arena.push_region(BLOSSOM_TAG, STATE_FROZEN, 1_074_839_535, NONE_U32, NONE_U32);
        let b2 = arena.push_region(BLOSSOM_TAG | 1, STATE_FROZEN, 10, NONE_U32, NONE_U32);
        arena.set_parent_blossom(a, b1);
        arena.set_uf_parent(a, b1);
        arena.set_uf_offset(a, 1_074_774_000);
        arena.set_parent_blossom(b1, b2);
        arena.set_uf_parent(b1, b2);
        arena.set_uf_offset(b1, 1_074_839_535);

        assert_eq!(
            arena.find_top_and_offset_mode::<false>(a),
            Err(WarpError::WeightOverflow)
        );

        let mut arena_dead = TileArena::new_shared_for_mode(rect, 64, 4, false);
        let da = arena_dead.push_region(0, STATE_FROZEN, 1_074_774_000, 0, NONE_U32);
        let dead_p = arena_dead.push_region(NONE_U32, STATE_DEAD, 0, NONE_U32, NONE_U32);
        let db1 =
            arena_dead.push_region(BLOSSOM_TAG, STATE_FROZEN, 1_074_839_535, NONE_U32, NONE_U32);
        let db2 =
            arena_dead.push_region(BLOSSOM_TAG | 1, STATE_FROZEN, 10, NONE_U32, NONE_U32);
        arena_dead.set_parent_blossom(da, db1);
        arena_dead.set_uf_parent(da, dead_p);
        arena_dead.set_uf_offset(da, 0);
        arena_dead.set_parent_blossom(db1, db2);
        arena_dead.set_uf_parent(db1, db2);
        arena_dead.set_uf_offset(db1, 1_074_839_535);
        assert_eq!(
            arena_dead.repair_dead_uf_parents::<false>(),
            Err(WarpError::WeightOverflow)
        );
    }

    #[test]
    fn tile_arena_is_blossom_rejects_dead_none_u32_region() {
        let rect = TileRect {
            x0: 0,
            x1: 8,
            y0: 0,
            y1: 8,
        };
        let mut arena = TileArena::new_shared_for_mode(rect, 64, 4, false);
        let leaf = arena.push_region(0, STATE_FROZEN, 0, 0, NONE_U32);
        let blossom = arena.push_region(BLOSSOM_TAG, STATE_FROZEN, 0, NONE_U32, NONE_U32);
        let blossom_nonzero =
            arena.push_region(BLOSSOM_TAG | 7, STATE_FROZEN, 0, NONE_U32, NONE_U32);
        let dead = arena.push_region(NONE_U32, STATE_DEAD, 0, NONE_U32, NONE_U32);
        assert!(!arena.is_blossom(leaf));
        assert!(arena.is_blossom(blossom));
        assert!(arena.is_blossom(blossom_nonzero));
        assert!(!arena.is_blossom(dead));
    }

    #[test]
    fn weighted_torus_direct_neighbors_do_not_allocate_path_finder() {
        let l = 8u32;
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let ew = GridEdgeWeights {
            horizontal: vec![2u16; (l * l) as usize],
            vertical: vec![3u16; (l * l) as usize],
        };
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 2)),
            ..SolverConfig::default()
        };
        let defs = [NodeId(0), NodeId(1), NodeId(16), NodeId(24)];
        let (sol, _cert, _snap) = solve_parallel_inner(
            &grid,
            WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
            &cfg,
            &defs,
            Some(&ew),
            false,
            false,
            None,
        )
        .expect("solve");
        assert_eq!(sol.total_weight, 5);

        let rect = TileRect {
            x0: 0,
            x1: l,
            y0: 0,
            y1: l,
        };
        let mut arena = TileArena::new(rect, 64, 4);
        let r0 = arena.push_region(0, STATE_FROZEN, 2, 0, NONE_U32);
        let r1 = arena.push_region(1, STATE_FROZEN, 2, 1, NONE_U32);
        let r2 = arena.push_region(16, STATE_FROZEN, 3, 16, NONE_U32);
        let r3 = arena.push_region(24, STATE_FROZEN, 3, 24, NONE_U32);
        arena.match_region[r0 as usize] = r1;
        arena.match_region[r1 as usize] = r0;
        arena.match_region[r2 as usize] = r3;
        arena.match_region[r3 as usize] = r2;
        arena.num_defects = 4;
        let ((pairs, total_weight, winding), used_finder) =
            extract_matching_tiled_inner::<true, false>(&grid, &arena, Some(&ew))
                .expect("extract");
        assert_eq!(pairs.len(), 2);
        assert_eq!(total_weight, 5);
        assert_eq!(winding, Some([false, false]));
        assert!(!used_finder);

        let mut finder_opt = None;
        let diag_cross = crate::grid::weighted_torus_crossing_lazy(
            &grid,
            &ew,
            &mut finder_opt,
            NodeId(0),
            NodeId(l + 1),
            5,
        )
        .expect("diag");
        assert_eq!(diag_cross, [false, false]);
        let finder = finder_opt.expect("lazy allocated");
        assert_eq!(finder.allocated_bytes(), 9 * (l * l) as usize);
    }

    #[test]
    fn tile_arena_wide_radius_offset_stays_lazy_until_overflow() {
        let rect = TileRect {
            x0: 0,
            x1: 4,
            y0: 0,
            y1: 1,
        };
        let mut arena = TileArena::new(rect, 64, 2);
        let t = 1_074_839_535i32;
        let r0 = arena.push_region(0, STATE_PLUS, 0, 0, NONE_U32);
        assert!(arena.radius_offset_wide.is_empty());
        arena
            .set_region_state_mode::<false>(r0, STATE_MINUS, t)
            .expect("wide minus offset");
        assert!(!arena.radius_offset_wide.is_empty());
        assert_eq!(arena.current_radius_mode::<false>(r0, t), Ok(t));
        assert_eq!(
            arena.finalize_radius_offsets(),
            Err(WarpError::WeightOverflow)
        );
        arena.state[r0 as usize] = STATE_DEAD;
        arena.finalize_radius_offsets().expect("dead finalize");
        assert!(arena.radius_offset_wide.is_empty());
    }

    #[test]
    fn handle_shrink_event_with_wide_radius_offset_releases_vertex_and_shrinks_to_zero() {
        let w = 4u32;
        let h = 2u32;
        let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        })
        .expect("grid");
        let ew = GridEdgeWeights {
            horizontal: vec![1u16; (h * (w - 1)) as usize],
            vertical: vec![1u16; ((h - 1) * w) as usize],
        };
        let rect = TileRect {
            x0: 0,
            x1: w,
            y0: 0,
            y1: h,
        };
        let mut arena = TileArena::new(rect, 64, 8);
        let t_wide = 2_000_000_000i32;
        let t_release = 2_050_000_000i32;
        let r_init = 200_000_000i32;

        let v_p = 0u32;
        let v_c0 = 1u32;
        let v_c1 = 2u32;
        let v_c2 = 3u32;
        let v_m = 7u32;
        let v_owned = 5u32;
        let v_owned_2 = 6u32;

        let p = arena.push_region(v_p, STATE_PLUS, -t_wide, v_p, NONE_U32);
        let c0 = arena.push_region(v_c0, STATE_FROZEN, 0, v_c0, NONE_U32);
        let c1 = arena.push_region(v_c1, STATE_FROZEN, 0, v_c1, NONE_U32);
        let c2 = arena.push_region(v_c2, STATE_FROZEN, 0, v_c2, NONE_U32);
        let m = arena.push_region(v_m, STATE_PLUS, -t_wide, v_m, NONE_U32);
        arena.owner[v_p as usize] = p;
        arena.owner[v_c0 as usize] = c0;
        arena.owner[v_c1 as usize] = c1;
        arena.owner[v_c2 as usize] = c2;
        arena.owner[v_m as usize] = m;
        arena.num_defects = 5;

        let tid = arena.register_tree(p);
        arena.add_to_tree_list(tid, p);
        let pool_start = arena.blossom_children_pool.len() as u32;
        arena.blossom_children_pool.extend_from_slice(&[c0, c1, c2]);
        arena
            .blossom_edges_pool
            .extend_from_slice(&[(c0, c1), (c1, c2), (c2, c0)]);
        let meta_idx = arena.compact_blossom_meta.len() as u32;
        arena.compact_blossom_meta.push(CompactBlossomMeta {
            start: pool_start,
            len: 3,
            match_my_leaf: c0,
        });
        let b = arena.alloc_blossom_region(
            BLOSSOM_TAG | meta_idx,
            STATE_PLUS,
            r_init - t_wide,
            tid,
        );
        arena.live_blossoms = 1;
        arena.live_pool_entries = 3;
        for c in [c0, c1, c2] {
            arena.set_parent_blossom(c, b);
            arena.set_uf_parent(c, b);
            arena.set_uf_offset(c, 0);
        }
        let bs = arena.ensure_tree_slot(b);
        arena.tree_slots[bs].tree_id = tid;
        arena.tree_slots[bs].parent_my_leaf = c0;
        arena.tree_slots[bs].parent_peer_leaf = p;
        arena.match_region[b as usize] = m;
        arena.set_match_my_leaf(b, c0);
        arena.add_to_tree_list(tid, b);

        let ms = arena.ensure_tree_slot(m);
        arena.tree_slots[ms].tree_id = tid;
        arena.tree_slots[ms].parent_my_leaf = m;
        arena.tree_slots[ms].parent_peer_leaf = c0;
        arena.match_region[m as usize] = b;
        arena.add_to_tree_list(tid, m);

        arena
            .set_region_state_mode::<false>(b, STATE_MINUS, t_wide)
            .expect("wide minus offset");
        assert!(!arena.radius_offset_wide.is_empty());
        assert_eq!(
            arena.radius_offset_wide[b as usize],
            i64::from(t_wide) + i64::from(r_init)
        );
        assert!(arena.radius_offset_wide[b as usize] > i64::from(i32::MAX));
        assert_eq!(arena.radius_offset[b as usize], r_init - t_wide);

        arena.owner[v_owned as usize] = b;
        arena.source_leaf[v_owned as usize] = c0;
        arena.frozen_excess[v_owned as usize] = -(r_init - (t_release - t_wide));
        arena.vert_next[v_owned as usize] = v_owned_2;
        arena.owner[v_owned_2 as usize] = b;
        arena.source_leaf[v_owned_2 as usize] = c0;
        arena.frozen_excess[v_owned_2 as usize] = -100_000_000;
        arena.vert_next[v_owned_2 as usize] = NONE_U32;
        arena.owned_head[b as usize] = v_owned;
        arena.owned_count = 7;

        let gen1 = arena.tree_slots[bs].shrink_gen;
        let mut backing = LocalNodeBacking;
        handle_shrink_event_with_backing::<false, false, false, LocalNodeBacking>(
            &grid,
            Some(&ew),
            &mut arena,
            &mut backing,
            false,
            false,
            pack_shrink_event(b, gen1),
            t_release,
        )
        .expect("release owned vertex with wide offset");
        assert_eq!(arena.owner[v_owned as usize], NONE_U32);
        assert_eq!(arena.owned_head[b as usize], v_owned_2);

        arena.owner[v_owned_2 as usize] = NONE_U32;
        arena.owned_head[b as usize] = NONE_U32;
        arena.radius_offset_wide[b as usize] = i64::from(t_wide);
        arena.radius_offset[b as usize] = 0;
        let bs2 = real_tree_slot_index(arena.tree_slot[b as usize]);
        let gen2 = arena.tree_slots[bs2].shrink_gen;
        handle_shrink_event_with_backing::<false, false, false, LocalNodeBacking>(
            &grid,
            Some(&ew),
            &mut arena,
            &mut backing,
            false,
            false,
            pack_shrink_event(b, gen2),
            t_wide,
        )
        .expect("shrink wide blossom to zero");
        assert_eq!(arena.state[b as usize], STATE_DEAD);
        assert_eq!(arena.stats.blossoms_expanded, 1);
    }

    #[test]
    fn shrink_blossom_recycles_absorbed_cycle_tree_slots() {
        assert_eq!(std::mem::size_of::<TreeNodeSlot>(), 32);
        assert_eq!(std::mem::size_of::<PausedTreeMember>(), 16);

        let w = 8u32;
        let h = 4u32;
        let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        })
        .expect("grid");
        let rect = TileRect {
            x0: 0,
            x1: w,
            y0: 0,
            y1: h,
        };
        let mut arena = TileArena::new(rect, 64, 8);
        let r0 = arena.push_region(0, STATE_PLUS, 0, 0, NONE_U32);
        let r1 = arena.push_region(2, STATE_FROZEN, 0, 2, NONE_U32);
        let r2 = arena.push_region(4, STATE_PLUS, 0, 4, NONE_U32);
        arena.owner[0] = r0;
        arena.owner[2] = r1;
        arena.owner[4] = r2;
        arena.match_region[r1 as usize] = r2;
        arena.match_region[r2 as usize] = r1;
        arena.num_defects = 3;

        let tid = arena.register_tree(r0);
        arena.add_to_tree_list(tid, r0);
        let s1 = arena.ensure_tree_slot(r1);
        arena.tree_slots[s1].tree_id = tid;
        arena.tree_slots[s1].parent_my_leaf = r1;
        arena.tree_slots[s1].parent_peer_leaf = r0;
        arena.add_to_tree_list(tid, r1);
        let s2 = arena.ensure_tree_slot(r2);
        arena.tree_slots[s2].tree_id = tid;
        arena.tree_slots[s2].parent_my_leaf = r2;
        arena.tree_slots[s2].parent_peer_leaf = r1;
        arena.add_to_tree_list(tid, r2);
        arena.set_region_state_mode::<true>(r1, STATE_MINUS, 1).expect("minus");
        let stale_gen = arena.tree_slots[s1].shrink_gen;

        let backing = LocalNodeBacking;
        shrink_blossom_with_backing::<false, false, true, LocalNodeBacking>(
            &grid,
            None,
            &mut arena,
            &backing,
            false,
            false,
            r0,
            r2,
            r0,
            r2,
            1,
        )
        .expect("shrink blossom");

        let b = arena.state.len() as u32 - 1;
        assert!(is_real_tree_slot(arena.tree_slot[b as usize]));
        for c in [r0, r1, r2] {
            assert!(is_no_tree_slot(arena.tree_slot[c as usize]));
        }
        assert_eq!(arena.free_tree_slots.len(), 3);
        assert!(arena.shrink_gen_counter > stale_gen);
        assert_eq!(arena.peak_tree_slots, 4);
    }

    #[test]
    fn tiled_extraction_skips_leaves_and_handles_deep_nested_blossoms() {
        let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
            width: 32,
            height: 32,
            boundary_mode: BoundaryMode::Free,
        })
        .expect("grid");
        let rect = TileRect {
            x0: 0,
            x1: 32,
            y0: 0,
            y1: 32,
        };
        let mut arena = TileArena::new_shared_for_mode(rect, 64, 4, false);
        arena.num_defects = 4;
        for i in 0..4u32 {
            arena.push_region(i, STATE_FROZEN, 2, NONE_U32, NONE_U32);
        }
        arena.match_region[0] = 1;
        arena.match_region[1] = 0;
        arena.match_region[2] = 3;
        arena.match_region[3] = 2;
        let ((pairs, total_w, _), _, max_depth) =
            extract_matching_tiled_with_stats::<false, false>(&grid, &arena, None)
                .expect("extract");
        assert_eq!(pairs.len(), 2);
        assert_eq!(total_w, 4);
        assert_eq!(max_depth, 0);

        let depth = 1_024u32;
        let mut deep = TileArena::new_shared_for_mode(rect, 64, (2 * depth + 2) as usize, false);
        deep.num_defects = 2 * depth + 2;
        for i in 0..deep.num_defects {
            deep.push_region(i, STATE_FROZEN, 1, NONE_U32, NONE_U32);
        }
        let mut prev_b = 0u32;
        for k in 0..depth {
            let c1 = 2 * k + 1;
            let c2 = 2 * k + 2;
            let b = deep.push_region(NONE_U32, STATE_FROZEN, 2, NONE_U32, NONE_U32);
            let start = deep.blossom_children_pool.len() as u32;
            deep.blossom_children_pool.extend_from_slice(&[prev_b, c1, c2]);
            deep.blossom_edges_pool
                .extend_from_slice(&[(0, 0), (c1, c2), (0, 0)]);
            let meta_idx = deep.compact_blossom_meta.len() as u32;
            deep.compact_blossom_meta.push(CompactBlossomMeta {
                start,
                len: 3,
                match_my_leaf: 0,
            });
            deep.leaf_node[b as usize] = BLOSSOM_TAG | meta_idx;
            deep.set_parent_blossom(prev_b, b);
            deep.set_parent_blossom(c1, b);
            deep.set_parent_blossom(c2, b);
            prev_b = b;
        }
        let outer_leaf = deep.num_defects - 1;
        deep.match_region[prev_b as usize] = outer_leaf;
        deep.set_match_my_leaf(prev_b, 0);
        deep.match_region[outer_leaf as usize] = prev_b;
        let ((deep_pairs, deep_w, _), _, deep_depth) =
            extract_matching_tiled_with_stats::<false, false>(&grid, &deep, None).expect("deep");
        assert_eq!(deep_pairs.len(), (depth + 1) as usize);
        let expected_top_w = depth + 1;
        assert_eq!(deep_w, u64::from(expected_top_w) + u64::from(depth));
        assert!(deep_depth >= 1);
    }

    #[test]
    #[should_panic(expected = "TileLease::reunify requires adjacent rects")]
    fn tile_lease_reunify_rejects_non_adjacent_rects() {
        let mut g = GlobalNodeArena::new(16, 16);
        let (left, right) = g.lease().split_x(8);
        let (top_left, _bot_left) = left.split_y(8);
        let (_top_right, bot_right) = right.split_y(8);
        let _ = TileLease::reunify(top_left, bot_right);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "sparse ownership cycle or duplicate vertex")]
    fn debug_verify_sparse_ownership_catches_cycle() {
        let mut g = GlobalNodeArena::new(16, 16);
        let mut lease = g.lease();
        let rect = lease.rect();
        let mut arena = TileArena::new_shared_for_mode(rect, 64, 2, true);
        let r = arena.push_region(1, STATE_FROZEN, 1, 1, NONE_U32);
        let mut backing = SharedGlobalBacking::new(&mut lease);
        backing.set_owner(&mut arena, 1, r);
        backing.set_source_leaf(&mut arena, 1, r);
        backing.set_vert_next(&mut arena, 1, 1);
        arena.owned_count = 1;
        debug_verify_sparse_ownership(lease.raw, &arena);
    }
}
