use crate::arena::{
    ensure_bounded_push_cap, BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_MINUS,
    STATE_PLUS,
};
use crate::radix_heap::{EventRadixHeap, RadixHeap};
use crate::types::{
    dual_sum_2x_to_weight_u32, dual_sum_2x_to_weight_u64, BlossomDualEntry, BlossomId, NodeId,
    WarpError,
};
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

pub const NO_BOUNDARY_W2X: i32 = i32::MAX;
pub const MAX_CSR_WEIGHT: u32 = (i32::MAX as u32) / 8;
const BOUNDARY_SLOT: u32 = 0x7FFF_FFFF;
const SLOT_MASK: u64 = 0x7FFF_FFFF;
const GEN_MASK: u32 = 0x7FFF_FFFF;
const NODE_MASK: u32 = 0x7FFF_FFFF;
const OBS_SHIFT: u32 = 31;
const STATE_ABSORBED: u8 = 4;
const TREE_ID_MASK: u32 = 0x1FFF_FFFF;
const NONE_TREE: u32 = 0x1FFF_FFFF;
const STATE_SHIFT: u32 = 29;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AdjEntry {
    to_packed: u32,
    w_2x: i32,
}

impl AdjEntry {
    #[inline(always)]
    const fn to(self) -> u32 {
        self.to_packed & NODE_MASK
    }

    #[inline(always)]
    const fn inline_obs(self) -> u64 {
        (self.to_packed >> OBS_SHIFT) as u64
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NodeHot {
    top_owner: u32,
    frozen_excess: i32,
}

impl NodeHot {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            top_owner: NONE_U32,
            frozen_excess: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NodeCold {
    pred_obs: u64,
    source_leaf: u32,
    vert_next: u32,
    owner: u32,
    base_excess: i32,
    defect_region: u32,
    next_adj_slot: u32,
}

impl NodeCold {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            pred_obs: 0,
            source_leaf: NONE_U32,
            vert_next: NONE_U32,
            owner: NONE_U32,
            base_excess: 0,
            defect_region: NONE_U32,
            next_adj_slot: NONE_U32,
        }
    }

    #[inline(always)]
    fn clear_ownership(&mut self) {
        self.pred_obs = 0;
        self.source_leaf = NONE_U32;
        self.vert_next = NONE_U32;
        self.owner = NONE_U32;
        self.base_excess = 0;
        self.next_adj_slot = NONE_U32;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RegionHot {
    radius_offset: i64,
    match_region: u32,
    tree_and_state: u32,
}

impl RegionHot {
    #[inline(always)]
    const fn new(state: u8, radius_offset: i64, tree_id: u32) -> Self {
        Self {
            radius_offset,
            match_region: NONE_U32,
            tree_and_state: ((state as u32) << STATE_SHIFT) | (tree_id & TREE_ID_MASK),
        }
    }

    #[inline(always)]
    const fn state(self) -> u8 {
        (self.tree_and_state >> STATE_SHIFT) as u8
    }

    #[inline(always)]
    const fn tree_id(self) -> u32 {
        self.tree_and_state & TREE_ID_MASK
    }

    #[inline(always)]
    fn set_state(&mut self, state: u8) {
        self.tree_and_state =
            (self.tree_and_state & TREE_ID_MASK) | ((state as u32) << STATE_SHIFT);
    }

    #[inline(always)]
    fn set_tree_id(&mut self, tid: u32) {
        self.tree_and_state = (self.tree_and_state & !TREE_ID_MASK) | (tid & TREE_ID_MASK);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RegionCold {
    match_obs: u64,
    leaf_node: u32,
    parent_blossom: u32,
    owned_head: u32,
    tree_parent: u32,
    tree_next: u32,
    in_tree_list: u32,
    shrink_gen: u32,
    match_my_leaf: u32,
    match_peer_leaf: u32,
    parent_my_leaf: u32,
    parent_obs: u64,
    parent_peer_leaf: u32,
    uf_top: u32,
    uf_offset: i32,
    sub_radius_sum: i32,
    lca_stamp: u32,
    peel_stamp: u32,
}

impl RegionCold {
    #[inline(always)]
    const fn new(leaf_node: u32, owned_head: u32) -> Self {
        Self {
            match_obs: 0,
            leaf_node,
            parent_blossom: NONE_U32,
            owned_head,
            tree_parent: NONE_U32,
            tree_next: NONE_U32,
            in_tree_list: NONE_U32,
            shrink_gen: 0,
            match_my_leaf: NONE_U32,
            match_peer_leaf: NONE_U32,
            parent_my_leaf: NONE_U32,
            parent_obs: 0,
            parent_peer_leaf: NONE_U32,
            uf_top: NONE_U32,
            uf_offset: 0,
            sub_radius_sum: 0,
            lca_stamp: 0,
            peel_stamp: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<AdjEntry>() == 8);
const _: () = assert!(std::mem::size_of::<NodeHot>() == 8);
const _: () = assert!(std::mem::size_of::<NodeCold>() == 32);
const _: () = assert!(std::mem::size_of::<RegionHot>() == 16);
const _: () = assert!(std::mem::size_of::<RegionCold>() == 80);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CsrEdgeInput {
    pub u: u32,
    pub v: u32,
    pub weight: u32,
    pub obs_mask: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CsrBoundaryInput {
    pub u: u32,
    pub weight: u32,
    pub obs_mask: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EdgeWeightTarget {
    Edge(u32),
    Boundary(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EdgeWeightUpdate {
    pub target: EdgeWeightTarget,
    pub new_weight: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CsrMatchedEdge {
    Edge(u32),
    Boundary(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CsrMatchedPair {
    pub u: NodeId,
    pub v: Option<NodeId>,
    pub weight: u32,
    pub obs_mask: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CsrSolveStats {
    pub num_nodes: u32,
    pub num_defects: u32,
    pub prematched_pairs: u32,
    pub prematched_boundary: u32,
    pub blossoms_created: u32,
    pub blossoms_expanded: u32,
    pub augmentations: u32,
    pub elapsed_ns: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CsrWarmStats {
    pub num_updates: u32,
    pub violated_updates: u32,
    pub in_place_shrunk_pairs: u32,
    pub peeled_regions: u32,
    pub peeled_defects: u32,
    pub retained_defects: u32,
    pub unmatched_mates_kept: u32,
    pub repair_augmentations: u32,
    pub repair_blossoms_created: u32,
    pub repair_blossoms_expanded: u32,
    pub elapsed_ns: u64,
}

impl CsrWarmStats {
    #[inline]
    pub fn retained_defect_fraction(&self) -> f64 {
        let total = u64::from(self.retained_defects) + u64::from(self.peeled_defects);
        if total == 0 {
            1.0
        } else {
            (self.retained_defects as f64) / (total as f64)
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CsrMatchingSolution {
    pub total_weight: u64,
    pub dual_objective_2x: i64,
    pub obs_mask: u64,
    pub pairs: Vec<CsrMatchedPair>,
    pub stats: CsrSolveStats,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CsrDualCertificate {
    pub node_duals_2x: Vec<i32>,
    pub blossom_duals: Vec<BlossomDualEntry>,
    pub primal_weight: u64,
    pub dual_objective_2x: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CsrSolverConfig {
    pub enable_min_edge_prematch: bool,
    pub verify_certificate_debug: bool,
}

impl Default for CsrSolverConfig {
    fn default() -> Self {
        Self {
            enable_min_edge_prematch: true,
            verify_certificate_debug: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CsrGraph {
    num_nodes: u32,
    num_edges: u32,
    row_ptr: Vec<u32>,
    adj: Vec<AdjEntry>,
    adj_edge_id: Vec<u32>,
    adj_rev_slot: Vec<u32>,
    edge_endpoints: Vec<(u32, u32)>,
    edge_slots: Vec<(u32, u32)>,
    edge_obs: Vec<u64>,
    edge_obs_bits: Vec<u64>,
    bnd_weight_2x: Vec<i32>,
    bnd_obs: Vec<u64>,
    min_inc_w2x: Vec<i32>,
    row_dirty_count: Vec<u32>,
    dirty_row_total: u32,
    has_any_boundary: bool,
    inline_obs_1bit: bool,
}

impl CsrGraph {
    pub fn build(
        num_nodes: u32,
        edges: &[CsrEdgeInput],
        boundaries: &[CsrBoundaryInput],
    ) -> Result<Self, WarpError> {
        if num_nodes >= BOUNDARY_SLOT {
            return Err(WarpError::InvalidGraph);
        }
        let n = num_nodes as usize;
        let m = edges.len();
        if m > (BOUNDARY_SLOT as usize) / 2 {
            return Err(WarpError::InvalidGraph);
        }

        let mut deg = vec![0u32; n];
        let mut inline_obs_1bit = true;
        for e in edges {
            if e.u >= num_nodes || e.v >= num_nodes {
                return Err(WarpError::OutOfBoundsNode);
            }
            if e.u == e.v {
                return Err(WarpError::InvalidGraph);
            }
            if e.weight > MAX_CSR_WEIGHT {
                return Err(WarpError::WeightOverflow);
            }
            if e.obs_mask > 1 {
                inline_obs_1bit = false;
            }
            deg[e.u as usize] += 1;
            deg[e.v as usize] += 1;
        }

        let mut bnd_weight_2x = vec![NO_BOUNDARY_W2X; n];
        let mut bnd_obs = vec![0u64; n];
        let mut has_any_boundary = false;
        for b in boundaries {
            if b.u >= num_nodes {
                return Err(WarpError::OutOfBoundsNode);
            }
            if b.weight > MAX_CSR_WEIGHT {
                return Err(WarpError::WeightOverflow);
            }
            let w2 = (b.weight as i32) * 2;
            let ui = b.u as usize;
            if w2 < bnd_weight_2x[ui] {
                bnd_weight_2x[ui] = w2;
                bnd_obs[ui] = b.obs_mask;
            }
            has_any_boundary = true;
        }

        let mut row_ptr = vec![0u32; n + 1];
        for i in 0..n {
            row_ptr[i + 1] = row_ptr[i] + deg[i];
        }
        let total_dir = row_ptr[n] as usize;
        let mut raw_entries: Vec<(u32, i32, u32)> = vec![(0, 0, 0); total_dir];
        let mut cursor = deg;
        cursor.copy_from_slice(&row_ptr[..n]);

        let mut edge_endpoints = Vec::with_capacity(m);
        let mut edge_obs = if inline_obs_1bit {
            Vec::new()
        } else {
            Vec::with_capacity(m)
        };
        let mut edge_obs_bits = if inline_obs_1bit {
            vec![0u64; m.div_ceil(64)]
        } else {
            Vec::new()
        };
        for (eid, e) in edges.iter().enumerate() {
            let w2 = (e.weight as i32) * 2;
            let eu = e.u as usize;
            let ev = e.v as usize;
            let su = cursor[eu] as usize;
            cursor[eu] += 1;
            let sv = cursor[ev] as usize;
            cursor[ev] += 1;
            raw_entries[su] = (e.v, w2, eid as u32);
            raw_entries[sv] = (e.u, w2, eid as u32);
            edge_endpoints.push((e.u, e.v));
            if inline_obs_1bit {
                if (e.obs_mask & 1) != 0 {
                    edge_obs_bits[eid >> 6] |= 1u64 << (eid & 63);
                }
            } else {
                edge_obs.push(e.obs_mask);
            }
        }
        drop(cursor);

        for u in 0..n {
            let lo = row_ptr[u] as usize;
            let hi = row_ptr[u + 1] as usize;
            raw_entries[lo..hi].sort_unstable_by_key(|&(to, w2, eid)| (w2, to, eid));
        }

        let mut adj = Vec::with_capacity(total_dir);
        let mut adj_edge_id = Vec::with_capacity(total_dir);
        let mut edge_slots = vec![(NONE_U32, NONE_U32); m];
        let mut min_inc_w2x = bnd_weight_2x.clone();

        for u in 0..n {
            let lo = row_ptr[u] as usize;
            let hi = row_ptr[u + 1] as usize;
            let mut min_w = min_inc_w2x[u];
            for (slot, &(to, w2, eid)) in raw_entries.iter().enumerate().take(hi).skip(lo) {
                let ei = eid as usize;
                let to_packed = if inline_obs_1bit {
                    let bit = ((edge_obs_bits[ei >> 6] >> (ei & 63)) & 1) as u32;
                    to | (bit << OBS_SHIFT)
                } else {
                    to
                };
                adj.push(AdjEntry {
                    to_packed,
                    w_2x: w2,
                });
                adj_edge_id.push(eid);
                if w2 < min_w {
                    min_w = w2;
                }
                let (eu, _ev) = edge_endpoints[ei];
                if u as u32 == eu {
                    edge_slots[ei].0 = slot as u32;
                } else {
                    edge_slots[ei].1 = slot as u32;
                }
            }
            min_inc_w2x[u] = min_w;
        }
        drop(raw_entries);

        let mut adj_rev_slot = vec![0u32; total_dir];
        for &(su, sv) in &edge_slots {
            adj_rev_slot[su as usize] = sv;
            adj_rev_slot[sv as usize] = su;
        }

        Ok(Self {
            num_nodes,
            num_edges: m as u32,
            row_ptr,
            adj,
            adj_edge_id,
            adj_rev_slot,
            edge_endpoints,
            edge_slots,
            edge_obs,
            edge_obs_bits,
            bnd_weight_2x,
            bnd_obs,
            min_inc_w2x,
            row_dirty_count: vec![0u32; n],
            dirty_row_total: 0,
            has_any_boundary,
            inline_obs_1bit,
        })
    }

    #[inline(always)]
    fn edge_obs_at(&self, eid: usize) -> u64 {
        if self.inline_obs_1bit {
            debug_assert!((eid >> 6) < self.edge_obs_bits.len());
            (unsafe { *self.edge_obs_bits.get_unchecked(eid >> 6) } >> (eid & 63)) & 1
        } else {
            debug_assert!(eid < self.edge_obs.len());
            unsafe { *self.edge_obs.get_unchecked(eid) }
        }
    }

    #[inline(always)]
    fn slot_obs(&self, entry: AdjEntry, slot: usize) -> u64 {
        if self.inline_obs_1bit {
            entry.inline_obs()
        } else {
            debug_assert!(slot < self.adj_edge_id.len());
            let eid = unsafe { *self.adj_edge_id.get_unchecked(slot) } as usize;
            self.edge_obs_at(eid)
        }
    }

    #[inline(always)]
    fn is_row_sorted(&self, u: usize) -> bool {
        self.dirty_row_total == 0 || unsafe { *self.row_dirty_count.get_unchecked(u) } == 0
    }

    #[inline]
    fn mark_row_dirty(&mut self, u: u32) {
        let c = &mut self.row_dirty_count[u as usize];
        if *c == 0 {
            self.dirty_row_total += 1;
        }
        *c = c.saturating_add(1);
    }

    #[inline]
    fn unmark_row_dirty(&mut self, u: u32) {
        let c = &mut self.row_dirty_count[u as usize];
        if *c > 0 {
            *c -= 1;
            if *c == 0 {
                self.dirty_row_total -= 1;
            }
        }
    }

    #[inline]
    fn update_slot_backrefs(&mut self, u: u32, slot: usize) {
        let rev = self.adj_rev_slot[slot] as usize;
        self.adj_rev_slot[rev] = slot as u32;
        let eid = self.adj_edge_id[slot] as usize;
        let (eu, _ev) = self.edge_endpoints[eid];
        if u == eu {
            self.edge_slots[eid].0 = slot as u32;
        } else {
            self.edge_slots[eid].1 = slot as u32;
        }
    }

    fn resort_row(&mut self, u: u32) {
        let ui = u as usize;
        let lo = self.row_ptr[ui] as usize;
        let hi = self.row_ptr[ui + 1] as usize;
        let deg = hi - lo;
        if deg > 32 {
            let mut tmp: Vec<(AdjEntry, u32, u32)> = (lo..hi)
                .map(|s| (self.adj[s], self.adj_edge_id[s], self.adj_rev_slot[s]))
                .collect();
            tmp.sort_unstable_by_key(|&(entry, eid, _rev)| (entry.w_2x, entry.to(), eid));
            for (off, (entry, eid, rev)) in tmp.into_iter().enumerate() {
                let slot = lo + off;
                self.adj[slot] = entry;
                self.adj_edge_id[slot] = eid;
                self.adj_rev_slot[slot] = rev;
            }
            for slot in lo..hi {
                self.update_slot_backrefs(u, slot);
            }
        } else if deg > 1 {
            let mut moved = false;
            for i in (lo + 1)..hi {
                let entry = self.adj[i];
                let eid = self.adj_edge_id[i];
                let rev = self.adj_rev_slot[i];
                let key = (entry.w_2x, entry.to(), eid);
                let mut pos = i;
                while pos > lo {
                    let prev_e = self.adj[pos - 1];
                    let prev_eid = self.adj_edge_id[pos - 1];
                    if (prev_e.w_2x, prev_e.to(), prev_eid) <= key {
                        break;
                    }
                    self.adj[pos] = prev_e;
                    self.adj_edge_id[pos] = prev_eid;
                    self.adj_rev_slot[pos] = self.adj_rev_slot[pos - 1];
                    pos -= 1;
                }
                if pos != i {
                    self.adj[pos] = entry;
                    self.adj_edge_id[pos] = eid;
                    self.adj_rev_slot[pos] = rev;
                    moved = true;
                }
            }
            if moved {
                for slot in lo..hi {
                    self.update_slot_backrefs(u, slot);
                }
            }
        }
        if self.row_dirty_count[ui] > 0 {
            self.row_dirty_count[ui] = 0;
            self.dirty_row_total -= 1;
        }
    }

    fn sift_slot_in_sorted_row(&mut self, u: u32, slot: usize) {
        let ui = u as usize;
        if self.row_dirty_count[ui] != 0 {
            self.resort_row(u);
            return;
        }
        let lo = self.row_ptr[ui] as usize;
        let hi = self.row_ptr[ui + 1] as usize;
        if hi <= lo + 1 {
            return;
        }
        let entry = self.adj[slot];
        let eid = self.adj_edge_id[slot];
        let rev = self.adj_rev_slot[slot];
        let key = (entry.w_2x, entry.to(), eid);
        let mut pos = slot;
        while pos > lo {
            let prev_e = self.adj[pos - 1];
            let prev_eid = self.adj_edge_id[pos - 1];
            if (prev_e.w_2x, prev_e.to(), prev_eid) <= key {
                break;
            }
            self.adj[pos] = prev_e;
            self.adj_edge_id[pos] = prev_eid;
            self.adj_rev_slot[pos] = self.adj_rev_slot[pos - 1];
            pos -= 1;
        }
        if pos == slot {
            while pos + 1 < hi {
                let next_e = self.adj[pos + 1];
                let next_eid = self.adj_edge_id[pos + 1];
                if key <= (next_e.w_2x, next_e.to(), next_eid) {
                    break;
                }
                self.adj[pos] = next_e;
                self.adj_edge_id[pos] = next_eid;
                self.adj_rev_slot[pos] = self.adj_rev_slot[pos + 1];
                pos += 1;
            }
        }
        if pos != slot {
            self.adj[pos] = entry;
            self.adj_edge_id[pos] = eid;
            self.adj_rev_slot[pos] = rev;
            let (s_lo, s_hi) = if pos < slot { (pos, slot) } else { (slot, pos) };
            for s in s_lo..=s_hi {
                self.update_slot_backrefs(u, s);
            }
        }
    }

    #[doc(hidden)]
    #[inline]
    pub fn dirty_row_count(&self) -> u32 {
        self.dirty_row_total
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> u32 {
        self.num_edges
    }

    #[inline]
    pub fn has_any_boundary(&self) -> bool {
        self.has_any_boundary
    }

    #[inline]
    pub fn edge_endpoints(&self, edge_id: u32) -> (u32, u32) {
        self.edge_endpoints[edge_id as usize]
    }

    #[inline]
    pub fn edge_weight(&self, edge_id: u32) -> u32 {
        let (su, _) = self.edge_slots[edge_id as usize];
        (self.adj[su as usize].w_2x / 2) as u32
    }

    #[inline]
    pub fn edge_obs_mask(&self, edge_id: u32) -> u64 {
        let eid = edge_id as usize;
        assert!(eid < self.num_edges as usize);
        self.edge_obs_at(eid)
    }

    #[doc(hidden)]
    #[inline]
    pub fn debug_edge_obs_capacities(&self) -> (usize, usize, bool) {
        (
            self.edge_obs.capacity(),
            self.edge_obs_bits.capacity(),
            self.inline_obs_1bit,
        )
    }

    #[inline]
    pub fn boundary_weight(&self, u: u32) -> Option<u32> {
        let w2 = self.bnd_weight_2x[u as usize];
        if w2 == NO_BOUNDARY_W2X {
            None
        } else {
            Some((w2 / 2) as u32)
        }
    }

    #[inline]
    pub fn boundary_obs_mask(&self, u: u32) -> u64 {
        self.bnd_obs[u as usize]
    }

    #[inline]
    fn recompute_min_inc_w2x(&mut self, u: u32) {
        let ui = u as usize;
        let mut min_w = self.bnd_weight_2x[ui];
        let lo = self.row_ptr[ui] as usize;
        let hi = self.row_ptr[ui + 1] as usize;
        if lo < hi {
            if self.is_row_sorted(ui) {
                let first_w = self.adj[lo].w_2x;
                if first_w < min_w {
                    min_w = first_w;
                }
            } else {
                for entry in &self.adj[lo..hi] {
                    if entry.w_2x < min_w {
                        min_w = entry.w_2x;
                    }
                }
            }
        }
        self.min_inc_w2x[ui] = min_w;
    }

    #[inline]
    fn update_min_inc_after_change(&mut self, u: u32, old_w2x: i32, new_w2x: i32) {
        let ui = u as usize;
        if new_w2x < self.min_inc_w2x[ui] {
            self.min_inc_w2x[ui] = new_w2x;
        } else if old_w2x == self.min_inc_w2x[ui] && new_w2x > old_w2x {
            self.recompute_min_inc_w2x(u);
        }
    }

    pub fn set_edge_weight(&mut self, edge_id: u32, new_weight: u32) -> Result<u32, WarpError> {
        if edge_id >= self.num_edges {
            return Err(WarpError::OutOfBoundsNode);
        }
        if new_weight > MAX_CSR_WEIGHT {
            return Err(WarpError::WeightOverflow);
        }
        let ei = edge_id as usize;
        let (su, sv) = self.edge_slots[ei];
        let old_w2x = self.adj[su as usize].w_2x;
        let w2 = (new_weight as i32) * 2;
        if w2 == old_w2x {
            return Ok((old_w2x / 2) as u32);
        }
        self.adj[su as usize].w_2x = w2;
        self.adj[sv as usize].w_2x = w2;
        let (u, v) = self.edge_endpoints[ei];
        self.sift_slot_in_sorted_row(u, su as usize);
        self.sift_slot_in_sorted_row(v, sv as usize);
        self.update_min_inc_after_change(u, old_w2x, w2);
        self.update_min_inc_after_change(v, old_w2x, w2);
        Ok((old_w2x / 2) as u32)
    }

    pub fn set_boundary_weight(
        &mut self,
        u: u32,
        new_weight: u32,
    ) -> Result<Option<u32>, WarpError> {
        if u >= self.num_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        if new_weight > MAX_CSR_WEIGHT {
            return Err(WarpError::WeightOverflow);
        }
        let ui = u as usize;
        let old_w2x = self.bnd_weight_2x[ui];
        let old = if old_w2x == NO_BOUNDARY_W2X {
            None
        } else {
            Some((old_w2x / 2) as u32)
        };
        let w2 = (new_weight as i32) * 2;
        if w2 == old_w2x {
            return Ok(old);
        }
        self.bnd_weight_2x[ui] = w2;
        self.has_any_boundary = true;
        self.update_min_inc_after_change(u, old_w2x, w2);
        Ok(old)
    }

    #[inline]
    fn set_edge_weight_raw_2x(&mut self, edge_id: u32, new_w2x: i32) -> i32 {
        let (su, sv) = self.edge_slots[edge_id as usize];
        let old = self.adj[su as usize].w_2x;
        self.adj[su as usize].w_2x = new_w2x;
        self.adj[sv as usize].w_2x = new_w2x;
        old
    }

    #[inline]
    fn set_boundary_weight_raw_2x(&mut self, u: u32, new_w2x: i32) -> i32 {
        let ui = u as usize;
        let old = self.bnd_weight_2x[ui];
        self.bnd_weight_2x[ui] = new_w2x;
        if new_w2x != NO_BOUNDARY_W2X {
            self.has_any_boundary = true;
        }
        old
    }

    pub fn decode_batch_bitpacked(
        &self,
        packed_shots: &[u8],
        shot_stride: usize,
        num_threads: usize,
    ) -> Result<Vec<(u64, u64)>, WarpError> {
        let num_shots = validate_bitpacked_batch(packed_shots, shot_stride)?;
        if num_shots == 0 {
            return Ok(Vec::new());
        }
        let config = CsrSolverConfig::default();
        let global_threads = rayon::current_num_threads().max(1);
        let requested = if num_threads == 0 {
            global_threads
        } else {
            num_threads
        };
        let eff_threads = requested.max(1).min(num_shots);
        if eff_threads <= 1 {
            let mut arena = CsrArena::new(self.num_nodes as usize);
            let mut scratch = Vec::new();
            let mut out = Vec::with_capacity(num_shots);
            for shot in packed_shots.chunks_exact(shot_stride) {
                let res = solve_weight_and_obs_bitpacked_with_arena(
                    self,
                    &config,
                    &mut arena,
                    &mut scratch,
                    shot,
                );
                maybe_trim_defect_scratch(&mut scratch);
                out.push(res?);
            }
            return Ok(out);
        }

        let mut out = vec![(0u64, 0u64); num_shots];
        let out_slots = OutputSlots::from_mut_slice(&mut out);
        let cursor = CacheAlignedUsize(AtomicUsize::new(0));
        let first_err_idx = CacheAlignedUsize(AtomicUsize::new(usize::MAX));
        let first_err: Mutex<Option<(usize, WarpError)>> = Mutex::new(None);

        let run_parallel = |n_workers: usize| {
            let batch_size = compute_micro_batch_size(num_shots, n_workers);
            (0..n_workers).into_par_iter().for_each(|_| {
                let err_lim = first_err_idx.0.load(Ordering::Acquire);
                let cur = cursor.0.load(Ordering::Relaxed);
                if cur >= num_shots || cur >= err_lim {
                    return;
                }
                let mut arena = CsrArena::new(self.num_nodes as usize);
                let mut scratch = Vec::new();
                decode_bitpacked_worker(
                    self,
                    &config,
                    &mut arena,
                    &mut scratch,
                    packed_shots,
                    shot_stride,
                    num_shots,
                    batch_size,
                    &cursor,
                    &first_err_idx,
                    &first_err,
                    &out_slots,
                );
            });
        };

        if eff_threads > global_threads {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
            {
                pool.install(|| run_parallel(eff_threads));
            } else {
                let fallback = global_threads.min(num_shots).max(1);
                run_parallel(fallback);
            }
        } else {
            run_parallel(eff_threads);
        }

        if let Some((_, err)) = first_err.into_inner().expect("error mutex poisoned") {
            return Err(err);
        }
        Ok(out)
    }
}

#[repr(align(128))]
struct CacheAlignedUsize(AtomicUsize);

#[inline]
fn validate_bitpacked_batch(packed_shots: &[u8], shot_stride: usize) -> Result<usize, WarpError> {
    if shot_stride == 0 {
        if packed_shots.is_empty() {
            return Ok(0);
        }
        return Err(WarpError::InvalidDimensions);
    }
    if packed_shots.len() % shot_stride != 0 {
        return Err(WarpError::InvalidDimensions);
    }
    Ok(packed_shots.len() / shot_stride)
}

#[inline]
fn compute_micro_batch_size(num_shots: usize, eff_threads: usize) -> usize {
    let t = eff_threads.max(1);
    if num_shots >= t.saturating_mul(8) {
        let raw = num_shots / t.saturating_mul(4).max(1);
        let aligned = (raw & !7usize).max(8);
        aligned.min(32)
    } else if num_shots >= t.saturating_mul(4) {
        4
    } else {
        (num_shots / t).clamp(1, 3)
    }
}

#[inline]
fn maybe_trim_defect_scratch(scratch: &mut Vec<NodeId>) {
    let cap = scratch.capacity();
    let len = scratch.len();
    if cap > 16_384 && len.saturating_mul(4) < cap {
        scratch.shrink_to(len.max(2048).saturating_mul(2));
    }
}

#[inline]
fn shrink_vec_hysteresis<T>(v: &mut Vec<T>, recent_len: usize) {
    let thresh = recent_len.max(4096).saturating_mul(4);
    if v.capacity() > thresh {
        let target = recent_len.max(2048).saturating_mul(2);
        v.shrink_to(target);
    }
}

#[inline]
fn reserve_region_vec<T>(v: &mut Vec<T>, target: usize) {
    if v.capacity() < target {
        let extra = target - v.len();
        if target >= 16_384 || v.capacity() == 0 {
            v.reserve_exact(extra);
        } else {
            v.reserve(extra);
        }
    }
}

struct OutputSlots<'a> {
    slots: &'a [UnsafeCell<(u64, u64)>],
}

unsafe impl Sync for OutputSlots<'_> {}

impl<'a> OutputSlots<'a> {
    #[inline]
    fn from_mut_slice(slice: &'a mut [(u64, u64)]) -> Self {
        let ptr = slice.as_mut_ptr().cast::<UnsafeCell<(u64, u64)>>();
        let slots = unsafe { std::slice::from_raw_parts(ptr, slice.len()) };
        Self { slots }
    }

    #[inline]
    unsafe fn write_disjoint(&self, idx: usize, val: (u64, u64)) {
        debug_assert!(idx < self.slots.len());
        unsafe {
            *self.slots.get_unchecked(idx).get() = val;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_bitpacked_worker(
    graph: &CsrGraph,
    config: &CsrSolverConfig,
    arena: &mut CsrArena,
    scratch: &mut Vec<NodeId>,
    packed_shots: &[u8],
    shot_stride: usize,
    num_shots: usize,
    batch_size: usize,
    cursor: &CacheAlignedUsize,
    first_err_idx: &CacheAlignedUsize,
    first_err: &Mutex<Option<(usize, WarpError)>>,
    out_slots: &OutputSlots<'_>,
) {
    loop {
        let err_lim = first_err_idx.0.load(Ordering::Acquire);
        let cur = cursor.0.load(Ordering::Relaxed);
        if cur >= num_shots || cur >= err_lim {
            break;
        }
        let start = cursor.0.fetch_add(batch_size, Ordering::Relaxed);
        if start >= num_shots || start >= first_err_idx.0.load(Ordering::Relaxed) {
            break;
        }
        let end = start.saturating_add(batch_size).min(num_shots);
        for shot_idx in start..end {
            if shot_idx >= first_err_idx.0.load(Ordering::Relaxed) {
                return;
            }
            let shot = &packed_shots[shot_idx * shot_stride..(shot_idx + 1) * shot_stride];
            match solve_weight_and_obs_bitpacked_with_arena(graph, config, arena, scratch, shot) {
                Ok(pair) => {
                    maybe_trim_defect_scratch(scratch);
                    unsafe {
                        out_slots.write_disjoint(shot_idx, pair);
                    }
                }
                Err(err) => {
                    maybe_trim_defect_scratch(scratch);
                    {
                        let mut guard = first_err.lock().expect("error mutex poisoned");
                        let replace = match *guard {
                            None => true,
                            Some((prev_idx, _)) => shot_idx < prev_idx,
                        };
                        if replace {
                            *guard = Some((shot_idx, err));
                        }
                    }
                    first_err_idx.0.fetch_min(shot_idx, Ordering::Release);
                    return;
                }
            }
        }
    }
}

#[repr(align(128))]
#[derive(Debug)]
struct BatchWorkerState {
    arena: Option<Box<CsrArena>>,
    scratch: Vec<NodeId>,
}

impl BatchWorkerState {
    fn heap_bytes(&self) -> usize {
        let scratch_bytes = self.scratch.capacity() * std::mem::size_of::<NodeId>();
        let arena_bytes = self.arena.as_deref().map_or(0, CsrArena::heap_bytes);
        scratch_bytes.saturating_add(arena_bytes)
    }
}

#[derive(Debug)]
pub struct CsrBatchDecoder {
    graph: CsrGraph,
    config: CsrSolverConfig,
    num_threads: usize,
    max_retained_workers: Option<usize>,
    memory_budget_bytes: Option<usize>,
    pool: Option<rayon::ThreadPool>,
    workers: Vec<BatchWorkerState>,
}

impl CsrBatchDecoder {
    pub fn new(graph: CsrGraph, threads: usize) -> Result<Self, WarpError> {
        Self::with_config(graph, CsrSolverConfig::default(), threads)
    }

    pub fn with_config(
        graph: CsrGraph,
        config: CsrSolverConfig,
        threads: usize,
    ) -> Result<Self, WarpError> {
        let global_threads = rayon::current_num_threads().max(1);
        let requested = if threads == 0 {
            global_threads
        } else {
            threads
        };
        let (num_threads, pool) = if requested > 1 && requested != global_threads {
            match rayon::ThreadPoolBuilder::new()
                .num_threads(requested)
                .build()
            {
                Ok(p) => (requested, Some(p)),
                Err(_) => (requested.min(global_threads).max(1), None),
            }
        } else {
            (requested, None)
        };
        let mut workers = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            workers.push(BatchWorkerState {
                arena: None,
                scratch: Vec::new(),
            });
        }
        Ok(Self {
            graph,
            config,
            num_threads,
            max_retained_workers: None,
            memory_budget_bytes: None,
            pool,
            workers,
        })
    }

    #[inline]
    pub fn with_max_retained_workers(mut self, max_workers: Option<usize>) -> Self {
        self.max_retained_workers = max_workers;
        self
    }

    #[inline]
    pub fn set_max_retained_workers(&mut self, max_workers: Option<usize>) {
        self.max_retained_workers = max_workers;
        self.apply_retention_policy();
    }

    #[inline]
    pub fn with_memory_budget_bytes(mut self, budget_bytes: Option<usize>) -> Self {
        self.memory_budget_bytes = budget_bytes;
        self
    }

    #[inline]
    pub fn set_memory_budget_bytes(&mut self, budget_bytes: Option<usize>) {
        self.memory_budget_bytes = budget_bytes;
        self.apply_retention_policy();
    }

    pub fn retained_worker_bytes(&self) -> usize {
        self.workers.iter().map(BatchWorkerState::heap_bytes).sum()
    }

    pub fn release_idle_workers(&mut self, keep_workers: usize) {
        for worker in self.workers.iter_mut().skip(keep_workers) {
            worker.arena = None;
            worker.scratch = Vec::new();
        }
    }

    pub fn shrink_to_fit(&mut self) {
        for worker in &mut self.workers {
            worker.scratch.clear();
            worker.scratch.shrink_to_fit();
            if let Some(arena) = worker.arena.as_mut() {
                arena.clear_previous_solve();
                arena.shrink_to_fit();
            }
        }
    }

    fn apply_retention_policy(&mut self) {
        if let Some(max_w) = self.max_retained_workers {
            self.release_idle_workers(max_w);
        }
        if let Some(budget) = self.memory_budget_bytes {
            let mut total = self.retained_worker_bytes();
            if total > budget {
                for worker in self.workers.iter_mut().skip(1).rev() {
                    if total <= budget {
                        break;
                    }
                    let wb = worker.heap_bytes();
                    if wb > 0 || worker.arena.is_some() {
                        worker.arena = None;
                        worker.scratch = Vec::new();
                        total = total.saturating_sub(wb);
                    }
                }
            }
            if total > budget {
                self.shrink_to_fit();
            }
        }
    }

    #[inline]
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[doc(hidden)]
    #[inline]
    pub fn allocated_worker_arenas(&self) -> usize {
        self.workers.iter().filter(|w| w.arena.is_some()).count()
    }

    #[doc(hidden)]
    #[inline]
    pub fn has_thread_pool(&self) -> bool {
        self.pool.is_some()
    }

    #[doc(hidden)]
    #[inline]
    pub fn max_worker_capacities(&self) -> (usize, usize, usize) {
        let mut max_hot = 0usize;
        let mut max_cold = 0usize;
        let mut max_scratch = 0usize;
        for w in &self.workers {
            max_scratch = max_scratch.max(w.scratch.capacity());
            if let Some(a) = &w.arena {
                max_hot = max_hot.max(a.regions_hot.capacity());
                max_cold = max_cold.max(a.regions_cold.capacity());
            }
        }
        (max_hot, max_cold, max_scratch)
    }

    pub fn decode_batch_bitpacked(
        &mut self,
        packed_syndromes: &[u8],
        byte_stride: usize,
    ) -> Result<Vec<(u64, u64)>, WarpError> {
        let num_shots = validate_bitpacked_batch(packed_syndromes, byte_stride)?;
        if num_shots == 0 {
            return Ok(Vec::new());
        }
        let active_workers = self.num_threads.min(num_shots);
        let n_nodes = self.graph.num_nodes as usize;
        if active_workers <= 1 {
            let worker = &mut self.workers[0];
            let arena = worker
                .arena
                .get_or_insert_with(|| Box::new(CsrArena::new(n_nodes)));
            let mut out = Vec::with_capacity(num_shots);
            let mut batch_res = Ok(());
            for shot in packed_syndromes.chunks_exact(byte_stride) {
                let res = solve_weight_and_obs_bitpacked_with_arena(
                    &self.graph,
                    &self.config,
                    arena,
                    &mut worker.scratch,
                    shot,
                );
                maybe_trim_defect_scratch(&mut worker.scratch);
                match res {
                    Ok(pair) => out.push(pair),
                    Err(e) => {
                        batch_res = Err(e);
                        break;
                    }
                }
            }
            self.apply_retention_policy();
            batch_res?;
            return Ok(out);
        }

        let mut out = vec![(0u64, 0u64); num_shots];
        let out_slots = OutputSlots::from_mut_slice(&mut out);
        let cursor = CacheAlignedUsize(AtomicUsize::new(0));
        let first_err_idx = CacheAlignedUsize(AtomicUsize::new(usize::MAX));
        let first_err: Mutex<Option<(usize, WarpError)>> = Mutex::new(None);
        let batch_size = compute_micro_batch_size(num_shots, active_workers);

        let graph = &self.graph;
        let config = &self.config;
        let workers = &mut self.workers[..active_workers];
        let pool = self.pool.as_ref();

        let mut run_parallel = || {
            workers.par_iter_mut().for_each(|worker| {
                let err_lim = first_err_idx.0.load(Ordering::Acquire);
                let cur = cursor.0.load(Ordering::Relaxed);
                if cur >= num_shots || cur >= err_lim {
                    return;
                }
                let arena = worker
                    .arena
                    .get_or_insert_with(|| Box::new(CsrArena::new(n_nodes)));
                decode_bitpacked_worker(
                    graph,
                    config,
                    arena,
                    &mut worker.scratch,
                    packed_syndromes,
                    byte_stride,
                    num_shots,
                    batch_size,
                    &cursor,
                    &first_err_idx,
                    &first_err,
                    &out_slots,
                );
            });
        };

        if let Some(p) = pool {
            p.install(run_parallel);
        } else {
            run_parallel();
        }

        self.apply_retention_policy();
        if let Some((_, err)) = first_err.into_inner().expect("error mutex poisoned") {
            return Err(err);
        }
        Ok(out)
    }
}

#[inline]
const fn pack_edge_event(u: u32, slot: u32) -> u64 {
    ((u as u64) << 31) | ((slot as u64) & SLOT_MASK)
}

#[inline]
const fn unpack_edge_event(packed: u64) -> (u32, u32) {
    ((packed >> 31) as u32, (packed & SLOT_MASK) as u32)
}

#[inline]
const fn pack_shrink_event(r: u32, gen: u32) -> u64 {
    ((r as u64) << 31) | ((gen & GEN_MASK) as u64)
}

#[inline]
const fn unpack_shrink_event(packed: u64) -> (u32, u32) {
    ((packed >> 31) as u32, (packed & SLOT_MASK) as u32)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ObsBfsMode {
    PositiveOnly,
    StrictHopDag,
    ZeroSuffixSimple,
    UnrestrictedXorCancel,
}

#[derive(Clone, Copy, Debug)]
struct ObsBfsState {
    node: u32,
    parent_idx: u32,
    prev_eid: u32,
    obs: u64,
}

#[derive(Clone, Copy, Debug)]
struct ZeroDfsFrame {
    node: u32,
    obs: u64,
    slot_cursor: usize,
    edge_eid: u32,
    entered_positive_layer: bool,
}

#[inline(always)]
fn prev_vertex(graph: &CsrGraph, cur: u32, eid: u32) -> u32 {
    let (a, b) = graph.edge_endpoints[eid as usize];
    if a == cur { b } else { a }
}

#[derive(Debug)]
struct DijkScratch {
    dist: Vec<u32>,
    prev_eid: Vec<u32>,
    touched: Vec<u32>,
    heap: RadixHeap<u32>,
    rev_dist: Vec<u32>,
    hops: Vec<u32>,
    rev_touched: Vec<u32>,
    bfs_queue: VecDeque<u32>,
    bfs_states: Vec<ObsBfsState>,
    bfs_seen: HashSet<(u32, u64)>,
    cancel_edges: Vec<u32>,
    in_path: Vec<u8>,
    dfs_frames: Vec<ZeroDfsFrame>,
}

impl DijkScratch {
    fn new(num_nodes: usize) -> Self {
        Self {
            dist: vec![u32::MAX; num_nodes],
            prev_eid: vec![NONE_U32; num_nodes],
            touched: Vec::new(),
            heap: RadixHeap::new(),
            rev_dist: Vec::new(),
            hops: Vec::new(),
            rev_touched: Vec::new(),
            bfs_queue: VecDeque::new(),
            bfs_states: Vec::new(),
            bfs_seen: HashSet::new(),
            cancel_edges: Vec::new(),
            in_path: Vec::new(),
            dfs_frames: Vec::new(),
        }
    }

    #[inline]
    fn ensure_rev_dist(&mut self, num_nodes: usize) {
        if self.rev_dist.is_empty() {
            self.rev_dist.resize(num_nodes, u32::MAX);
        }
    }

    #[inline]
    fn ensure_hops(&mut self, num_nodes: usize) {
        if self.hops.is_empty() {
            self.hops.resize(num_nodes, u32::MAX);
        }
    }

    #[inline]
    fn ensure_in_path(&mut self, num_nodes: usize) {
        if self.in_path.is_empty() {
            self.in_path.resize(num_nodes, 0);
        }
    }
}

#[derive(Debug)]
struct CsrArena {
    num_defects: u32,
    dead_blossoms: u32,
    dead_pool_entries: usize,
    live_pool_entries: usize,
    last_compact_verts: usize,
    nodes_hot: Vec<NodeHot>,
    nodes_cold: Vec<NodeCold>,
    regions_hot: Vec<RegionHot>,
    regions_cold: Vec<RegionCold>,
    blossom_spans: Vec<(u32, u32)>,
    leaf_blossom_touched: Vec<u8>,
    blossom_touched_leaves: Vec<u32>,
    lca_epoch: u32,
    peel_epoch: u32,
    blossom_children_pool: Vec<u32>,
    blossom_edges_pool: Vec<(u32, u32)>,
    blossom_edges_obs_pool: Vec<u64>,
    tree_head: Vec<u32>,
    dfs_stack: Vec<u32>,
    path_a: Vec<u32>,
    path_b: Vec<u32>,
    new_children: Vec<u32>,
    new_edges: Vec<(u32, u32)>,
    new_edges_obs: Vec<u64>,
    requeue_regions: Vec<u32>,
    requeue_plus: Vec<u32>,
    requeue_frozen: Vec<u32>,
    rebase_stack: Vec<(u32, u32)>,
    unpack_stack: Vec<u32>,
    peel_list: Vec<u32>,
    kept_mates: Vec<u32>,
    retained_mates: Vec<u32>,
    released_leaves: Vec<u32>,
    event_queue: EventRadixHeap,
    dijk_scratch: Option<Box<DijkScratch>>,
}

impl CsrArena {
    fn new(num_nodes: usize) -> Self {
        Self {
            num_defects: 0,
            dead_blossoms: 0,
            dead_pool_entries: 0,
            live_pool_entries: 0,
            last_compact_verts: 0,
            nodes_hot: vec![NodeHot::empty(); num_nodes],
            nodes_cold: vec![NodeCold::empty(); num_nodes],
            regions_hot: Vec::new(),
            regions_cold: Vec::new(),
            blossom_spans: Vec::new(),
            leaf_blossom_touched: Vec::new(),
            blossom_touched_leaves: Vec::new(),
            lca_epoch: 0,
            peel_epoch: 0,
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            blossom_edges_obs_pool: Vec::new(),
            tree_head: Vec::new(),
            dfs_stack: Vec::new(),
            path_a: Vec::new(),
            path_b: Vec::new(),
            new_children: Vec::new(),
            new_edges: Vec::new(),
            new_edges_obs: Vec::new(),
            requeue_regions: Vec::new(),
            requeue_plus: Vec::new(),
            requeue_frozen: Vec::new(),
            rebase_stack: Vec::new(),
            unpack_stack: Vec::new(),
            peel_list: Vec::new(),
            kept_mates: Vec::new(),
            retained_mates: Vec::new(),
            released_leaves: Vec::new(),
            event_queue: EventRadixHeap::new(),
            dijk_scratch: None,
        }
    }

    #[inline(always)]
    fn blossom_span(&self, r: u32) -> (u32, u32) {
        let bi = (r - self.num_defects) as usize;
        self.blossom_spans[bi]
    }

    #[inline(always)]
    fn set_blossom_span(&mut self, r: u32, span: (u32, u32)) {
        let bi = (r - self.num_defects) as usize;
        self.blossom_spans[bi] = span;
    }

    fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        let dijk_bytes = self.dijk_scratch.as_deref().map_or(0, |s| {
            s.dist.capacity() * size_of::<u32>()
                + s.prev_eid.capacity() * size_of::<u32>()
                + s.touched.capacity() * size_of::<u32>()
                + s.rev_dist.capacity() * size_of::<u32>()
                + s.hops.capacity() * size_of::<u32>()
                + s.rev_touched.capacity() * size_of::<u32>()
                + s.bfs_queue.capacity() * size_of::<u32>()
                + s.bfs_states.capacity() * size_of::<ObsBfsState>()
                + s.bfs_seen.capacity() * size_of::<(u32, u64)>()
                + s.cancel_edges.capacity() * size_of::<u32>()
                + s.in_path.capacity() * size_of::<u8>()
                + s.dfs_frames.capacity() * size_of::<ZeroDfsFrame>()
        });
        self.nodes_hot.capacity() * size_of::<NodeHot>()
            + self.nodes_cold.capacity() * size_of::<NodeCold>()
            + self.regions_hot.capacity() * size_of::<RegionHot>()
            + self.regions_cold.capacity() * size_of::<RegionCold>()
            + self.blossom_spans.capacity() * size_of::<(u32, u32)>()
            + self.leaf_blossom_touched.capacity() * size_of::<u8>()
            + self.blossom_touched_leaves.capacity() * size_of::<u32>()
            + self.blossom_children_pool.capacity() * size_of::<u32>()
            + self.blossom_edges_pool.capacity() * size_of::<(u32, u32)>()
            + self.blossom_edges_obs_pool.capacity() * size_of::<u64>()
            + self.tree_head.capacity() * size_of::<u32>()
            + self.dfs_stack.capacity() * size_of::<u32>()
            + self.path_a.capacity() * size_of::<u32>()
            + self.path_b.capacity() * size_of::<u32>()
            + self.new_children.capacity() * size_of::<u32>()
            + self.new_edges.capacity() * size_of::<(u32, u32)>()
            + self.new_edges_obs.capacity() * size_of::<u64>()
            + self.requeue_regions.capacity() * size_of::<u32>()
            + self.requeue_plus.capacity() * size_of::<u32>()
            + self.requeue_frozen.capacity() * size_of::<u32>()
            + self.rebase_stack.capacity() * size_of::<(u32, u32)>()
            + self.unpack_stack.capacity() * size_of::<u32>()
            + self.peel_list.capacity() * size_of::<u32>()
            + self.kept_mates.capacity() * size_of::<u32>()
            + self.retained_mates.capacity() * size_of::<u32>()
            + self.released_leaves.capacity() * size_of::<u32>()
            + self.event_queue.heap_bytes()
            + dijk_bytes
    }

    fn shrink_to_fit(&mut self) {
        self.regions_hot.shrink_to_fit();
        self.regions_cold.shrink_to_fit();
        self.blossom_spans.shrink_to_fit();
        self.leaf_blossom_touched.shrink_to_fit();
        self.blossom_touched_leaves.shrink_to_fit();
        self.blossom_children_pool.shrink_to_fit();
        self.blossom_edges_pool.shrink_to_fit();
        self.blossom_edges_obs_pool.shrink_to_fit();
        self.tree_head.shrink_to_fit();
        self.dfs_stack.shrink_to_fit();
        self.path_a.shrink_to_fit();
        self.path_b.shrink_to_fit();
        self.new_children.shrink_to_fit();
        self.new_edges.shrink_to_fit();
        self.new_edges_obs.shrink_to_fit();
        self.requeue_regions.shrink_to_fit();
        self.requeue_plus.shrink_to_fit();
        self.requeue_frozen.shrink_to_fit();
        self.rebase_stack.shrink_to_fit();
        self.unpack_stack.shrink_to_fit();
        self.peel_list.shrink_to_fit();
        self.kept_mates.shrink_to_fit();
        self.retained_mates.shrink_to_fit();
        self.released_leaves.shrink_to_fit();
        self.event_queue.shrink_to_fit();
        self.dijk_scratch = None;
    }

    #[inline]
    fn reserve_regions(&mut self, cap: usize) {
        reserve_region_vec(&mut self.regions_hot, cap);
        reserve_region_vec(&mut self.regions_cold, cap);
    }

    #[inline(always)]
    fn clear_node_ownership(&mut self, vi: usize) {
        self.nodes_hot[vi] = NodeHot::empty();
        self.nodes_cold[vi].clear_ownership();
    }

    fn clear_previous_solve(&mut self) {
        let prev_defects = self.num_defects as usize;
        let prev_regions = self.regions_hot.len();
        let prev_blossoms = self.blossom_spans.len();
        let prev_pool = self.blossom_children_pool.len();
        let prev_trees = self.tree_head.len();
        for r in 0..self.regions_cold.len() {
            let rc = self.regions_cold[r];
            let mut v = rc.owned_head;
            while v != NONE_U32 {
                let vi = v as usize;
                let next = self.nodes_cold[vi].vert_next;
                self.nodes_hot[vi] = NodeHot::empty();
                self.nodes_cold[vi].clear_ownership();
                v = next;
            }
            if r < prev_defects {
                self.nodes_cold[rc.leaf_node as usize].defect_region = NONE_U32;
            }
        }
        self.num_defects = 0;
        self.dead_blossoms = 0;
        self.dead_pool_entries = 0;
        self.live_pool_entries = 0;
        self.last_compact_verts = 0;
        self.regions_hot.clear();
        self.regions_cold.clear();
        self.blossom_spans.clear();
        self.leaf_blossom_touched.clear();
        self.blossom_touched_leaves.clear();
        self.lca_epoch = 0;
        self.peel_epoch = 0;
        self.blossom_children_pool.clear();
        self.blossom_edges_pool.clear();
        self.blossom_edges_obs_pool.clear();
        self.tree_head.clear();
        self.dfs_stack.clear();
        self.path_a.clear();
        self.path_b.clear();
        self.new_children.clear();
        self.new_edges.clear();
        self.new_edges_obs.clear();
        self.requeue_regions.clear();
        self.requeue_plus.clear();
        self.requeue_frozen.clear();
        self.rebase_stack.clear();
        self.unpack_stack.clear();
        self.peel_list.clear();
        self.kept_mates.clear();
        self.retained_mates.clear();
        self.released_leaves.clear();
        self.event_queue.clear();

        shrink_vec_hysteresis(&mut self.regions_hot, prev_regions);
        shrink_vec_hysteresis(&mut self.regions_cold, prev_regions);
        shrink_vec_hysteresis(&mut self.blossom_spans, prev_blossoms);
        shrink_vec_hysteresis(&mut self.leaf_blossom_touched, prev_defects);
        shrink_vec_hysteresis(&mut self.blossom_touched_leaves, prev_defects);
        shrink_vec_hysteresis(&mut self.blossom_children_pool, prev_pool);
        shrink_vec_hysteresis(&mut self.blossom_edges_pool, prev_pool);
        shrink_vec_hysteresis(&mut self.blossom_edges_obs_pool, prev_pool);
        shrink_vec_hysteresis(&mut self.tree_head, prev_trees);
        shrink_vec_hysteresis(&mut self.requeue_regions, prev_regions);
        shrink_vec_hysteresis(&mut self.requeue_plus, prev_regions);
        shrink_vec_hysteresis(&mut self.requeue_frozen, prev_regions);
        shrink_vec_hysteresis(&mut self.dfs_stack, prev_regions);
        shrink_vec_hysteresis(&mut self.path_a, prev_blossoms);
        shrink_vec_hysteresis(&mut self.path_b, prev_blossoms);
        shrink_vec_hysteresis(&mut self.new_children, prev_blossoms);
        shrink_vec_hysteresis(&mut self.new_edges, prev_blossoms);
        shrink_vec_hysteresis(&mut self.new_edges_obs, prev_blossoms);
        shrink_vec_hysteresis(&mut self.rebase_stack, prev_blossoms);
        shrink_vec_hysteresis(&mut self.unpack_stack, prev_regions);
        shrink_vec_hysteresis(&mut self.peel_list, prev_regions);
        shrink_vec_hysteresis(&mut self.kept_mates, prev_regions);
        shrink_vec_hysteresis(&mut self.retained_mates, prev_regions);
        shrink_vec_hysteresis(&mut self.released_leaves, prev_regions);
    }

    #[inline]
    fn push_region(
        &mut self,
        leaf: u32,
        init_state: u8,
        init_radius_offset: i64,
        init_owned_head: u32,
        init_tree_id: u32,
    ) -> u32 {
        let id = self.regions_hot.len() as u32;
        ensure_bounded_push_cap(&mut self.regions_hot, 1);
        ensure_bounded_push_cap(&mut self.regions_cold, 1);
        self.regions_hot
            .push(RegionHot::new(init_state, init_radius_offset, init_tree_id));
        self.regions_cold
            .push(RegionCold::new(leaf, init_owned_head));
        if leaf != NONE_U32 {
            self.leaf_blossom_touched.push(0);
        } else {
            ensure_bounded_push_cap(&mut self.blossom_spans, 1);
            self.blossom_spans.push((0, 0));
        }
        id
    }

    #[inline(always)]
    fn current_radius(&self, r: u32, time: i64) -> i64 {
        let rh = self.regions_hot[r as usize];
        match rh.state() {
            STATE_PLUS => rh.radius_offset + time,
            STATE_MINUS => rh.radius_offset - time,
            _ => rh.radius_offset,
        }
    }

    #[inline(always)]
    fn resolve_region(&mut self, r: u32) -> (u32, i32) {
        let ri = r as usize;
        debug_assert!(ri < self.regions_hot.len());
        if unsafe { self.regions_hot.get_unchecked(ri).state() } < STATE_DEAD {
            return (r, 0);
        }
        let ut = self.regions_cold[ri].uf_top;
        if ut != NONE_U32 && self.regions_hot[ut as usize].state() < STATE_DEAD {
            return (ut, self.regions_cold[ri].uf_offset);
        }
        let mut cur = r;
        let mut total_off = 0i64;
        loop {
            let ci = cur as usize;
            let rh = self.regions_hot[ci];
            if rh.state() < STATE_DEAD {
                break;
            }
            total_off += rh.radius_offset;
            let p = self.regions_cold[ci].parent_blossom;
            debug_assert!(p != NONE_U32);
            cur = p;
        }
        let top = cur;
        let mut walk = r;
        let mut rem = total_off;
        while walk != top {
            let wi = walk as usize;
            let rc = &mut self.regions_cold[wi];
            rc.uf_top = top;
            rc.uf_offset = rem as i32;
            let next_walk = rc.parent_blossom;
            rem -= self.regions_hot[wi].radius_offset;
            walk = next_walk;
        }
        (top, total_off as i32)
    }

    #[inline(always)]
    fn resolve_region_readonly(&self, r: u32) -> (u32, i32) {
        let ri = r as usize;
        if self.regions_hot[ri].state() < STATE_DEAD {
            return (r, 0);
        }
        let ut = self.regions_cold[ri].uf_top;
        if ut != NONE_U32 && self.regions_hot[ut as usize].state() < STATE_DEAD {
            return (ut, self.regions_cold[ri].uf_offset);
        }
        let mut cur = r;
        let mut total_off = 0i64;
        loop {
            let ci = cur as usize;
            let rh = self.regions_hot[ci];
            if rh.state() < STATE_DEAD {
                break;
            }
            total_off += rh.radius_offset;
            let p = self.regions_cold[ci].parent_blossom;
            debug_assert!(p != NONE_U32);
            cur = p;
        }
        (cur, total_off as i32)
    }

    #[inline(always)]
    fn resolve_vertex(&mut self, v: u32) -> (u32, i32) {
        let vi = v as usize;
        debug_assert!(vi < self.nodes_hot.len());
        let nh = unsafe { *self.nodes_hot.get_unchecked(vi) };
        let top = nh.top_owner;
        if top == NONE_U32 {
            return (NONE_U32, 0);
        }
        debug_assert!((top as usize) < self.regions_hot.len());
        let st = unsafe { self.regions_hot.get_unchecked(top as usize).state() };
        if st < STATE_DEAD {
            return (top, nh.frozen_excess);
        }
        self.resolve_vertex_slow(v)
    }

    #[cold]
    fn resolve_vertex_slow(&mut self, v: u32) -> (u32, i32) {
        let vi = v as usize;
        let nc = self.nodes_cold[vi];
        let (top, reg_off) = self.resolve_region(nc.owner);
        let fe = nc.base_excess + reg_off;
        self.nodes_hot[vi] = NodeHot {
            top_owner: top,
            frozen_excess: fe,
        };
        (top, fe)
    }

    #[inline(always)]
    fn resolve_vertex_readonly(&self, v: u32) -> (u32, i32) {
        let vi = v as usize;
        let nh = self.nodes_hot[vi];
        let top = nh.top_owner;
        if top == NONE_U32 {
            return (NONE_U32, 0);
        }
        if self.regions_hot[top as usize].state() < STATE_DEAD {
            return (top, nh.frozen_excess);
        }
        let nc = self.nodes_cold[vi];
        let (real_top, reg_off) = self.resolve_region_readonly(nc.owner);
        (real_top, nc.base_excess + reg_off)
    }

    #[inline(always)]
    fn resolved_vertex_excess(&self, ru: u32, fe_u: i32, time: i64) -> i64 {
        if ru == NONE_U32 {
            return 0;
        }
        i64::from(fe_u) + self.current_radius(ru, time)
    }

    #[inline(always)]
    fn vertex_excess(&self, v: u32, time: i64) -> i64 {
        let (top, fe) = self.resolve_vertex_readonly(v);
        self.resolved_vertex_excess(top, fe, time)
    }

    #[inline]
    fn set_region_state(&mut self, r: u32, new_state: u8, time: i64) {
        let ri = r as usize;
        let cur_r = self.current_radius(r, time);
        let rh = &mut self.regions_hot[ri];
        rh.set_state(new_state);
        rh.radius_offset = match new_state {
            STATE_PLUS => cur_r - time,
            STATE_MINUS => cur_r + time,
            _ => cur_r,
        };
        let rc = &mut self.regions_cold[ri];
        rc.shrink_gen = (rc.shrink_gen.wrapping_add(1)) & GEN_MASK;
    }

    #[inline]
    fn add_to_tree_list(&mut self, tid: u32, r: u32) {
        let ri = r as usize;
        let rc = &mut self.regions_cold[ri];
        if rc.in_tree_list == tid {
            return;
        }
        let ti = tid as usize;
        rc.tree_next = self.tree_head[ti];
        self.tree_head[ti] = r;
        rc.in_tree_list = tid;
    }

    #[inline]
    fn direct_child_containing(&self, blossom: u32, leaf: u32) -> u32 {
        let mut cur = leaf;
        loop {
            let p = self.regions_cold[cur as usize].parent_blossom;
            debug_assert!(p != NONE_U32);
            if p == blossom {
                return cur;
            }
            cur = p;
        }
    }

    #[inline]
    fn tree_parent_top(&mut self, r: u32) -> u32 {
        let rc = self.regions_cold[r as usize];
        if rc.tree_parent == NONE_U32 {
            return NONE_U32;
        }
        self.resolve_region(rc.parent_peer_leaf).0
    }

    #[inline]
    fn next_lca_epoch_pair(&mut self) -> (u32, u32) {
        if self.lca_epoch >= u32::MAX - 1 {
            for rc in &mut self.regions_cold {
                rc.lca_stamp = 0;
            }
            self.lca_epoch = 0;
        }
        let a = self.lca_epoch + 1;
        let b = self.lca_epoch + 2;
        self.lca_epoch = b;
        (a, b)
    }

    #[inline]
    fn next_peel_epoch(&mut self) -> u32 {
        self.peel_epoch = self.peel_epoch.wrapping_add(1);
        if self.peel_epoch == 0 {
            for rc in &mut self.regions_cold {
                rc.peel_stamp = 0;
            }
            self.peel_epoch = 1;
        }
        self.peel_epoch
    }

    #[inline]
    fn region_sample_leaf_node(&self, r: u32) -> u32 {
        let mut cur = r;
        while cur >= self.num_defects {
            let (s, _l) = self.blossom_span(cur);
            cur = self.blossom_children_pool[s as usize];
        }
        self.regions_cold[cur as usize].leaf_node
    }

    #[inline]
    fn shrink_frozen_leaf_radius_in_place(&mut self, r: u32, new_radius: i64) {
        let ri = r as usize;
        let leaf_v = self.regions_cold[ri].leaf_node;
        loop {
            let head = self.regions_cold[ri].owned_head;
            if head == NONE_U32 || head == leaf_v {
                break;
            }
            let hi = head as usize;
            if i64::from(self.nodes_cold[hi].base_excess) + new_radius >= 0 {
                break;
            }
            let next = self.nodes_cold[hi].vert_next;
            self.regions_cold[ri].owned_head = next;
            self.clear_node_ownership(hi);
        }
        self.regions_hot[ri].radius_offset = new_radius;
    }

    #[inline]
    fn maybe_compact_dead_blossoms(&mut self) {
        let dead_b = self.dead_blossoms as usize;
        if dead_b == 0 {
            return;
        }
        let dead_p = self.dead_pool_entries;
        let vert_b_floor = self.last_compact_verts >> 5;
        let vert_p_floor = self.last_compact_verts >> 3;
        let total_b = self.regions_hot.len().saturating_sub(self.num_defects as usize);
        debug_assert!(dead_b <= total_b);
        let live_b = total_b - dead_b;
        let blossom_thresh = live_b.max(64).max(vert_b_floor);
        let pool_thresh = self.live_pool_entries.max(256).max(vert_p_floor);
        if dead_b >= blossom_thresh || dead_p >= pool_thresh {
            self.compact_dead_blossoms();
        }
    }

    fn compact_dead_blossoms(&mut self) {
        let old_n = self.regions_hot.len();
        let n_def = self.num_defects as usize;
        if old_n <= n_def || self.dead_blossoms == 0 {
            return;
        }
        debug_assert_eq!(self.leaf_blossom_touched.len(), n_def);

        let n_old_blossoms = old_n - n_def;
        let mut remap = std::mem::take(&mut self.dfs_stack);
        remap.clear();
        remap.resize(n_old_blossoms, NONE_U32);
        let mut new_n = n_def;
        for (off, slot) in remap.iter_mut().enumerate() {
            let r = n_def + off;
            if self.regions_hot[r].state() != STATE_DEAD {
                *slot = new_n as u32;
                new_n += 1;
            } else {
                debug_assert_eq!(self.regions_cold[r].owned_head, NONE_U32);
            }
        }
        debug_assert_eq!(self.dead_blossoms as usize, old_n - new_n);

        let map_id = |id: u32, remap: &[u32]| -> u32 {
            let idx = id as usize;
            if idx < n_def {
                id
            } else {
                remap[idx - n_def]
            }
        };

        let mut pool_write = 0usize;
        for off in 0..n_old_blossoms {
            let new_r_u32 = remap[off];
            if new_r_u32 == NONE_U32 {
                continue;
            }
            let r = n_def + off;
            let new_r = new_r_u32 as usize;
            debug_assert!(new_r <= r);
            let old_rc = self.regions_cold[r];
            let old_pb = old_rc.parent_blossom;
            let new_pb = if old_pb == NONE_U32 {
                NONE_U32
            } else {
                let np = map_id(old_pb, &remap);
                debug_assert!(np != NONE_U32);
                np
            };
            let mut rh = self.regions_hot[r];
            if new_pb != NONE_U32 {
                rh.match_region = NONE_U32;
            } else if rh.match_region != NONE_U32 && rh.match_region != BOUNDARY_SENTINEL {
                let old_m = rh.match_region;
                let nm = map_id(old_m, &remap);
                debug_assert!(nm != NONE_U32);
                rh.match_region = nm;
                if (old_m as usize) < n_def {
                    self.regions_hot[old_m as usize].match_region = new_r_u32;
                }
            }
            rh.set_tree_id(NONE_TREE);
            self.regions_hot[new_r] = rh;

            let (old_start, len) = self.blossom_span(r as u32);
            let s = old_start as usize;
            let l = len as usize;
            let dst = pool_write;
            debug_assert!(dst <= s);
            for i in 0..l {
                let old_c = self.blossom_children_pool[s + i];
                let new_c = map_id(old_c, &remap);
                debug_assert!(new_c != NONE_U32);
                self.blossom_children_pool[dst + i] = new_c;
                if (new_c as usize) < n_def {
                    self.regions_cold[new_c as usize].parent_blossom = new_r_u32;
                }
            }
            if dst != s {
                for i in 0..l {
                    self.blossom_edges_pool[dst + i] = self.blossom_edges_pool[s + i];
                    self.blossom_edges_obs_pool[dst + i] = self.blossom_edges_obs_pool[s + i];
                }
            }
            self.blossom_spans[new_r - n_def] = (dst as u32, len);
            self.regions_cold[new_r] = RegionCold {
                sub_radius_sum: old_rc.sub_radius_sum,
                match_obs: old_rc.match_obs,
                parent_obs: 0,
                leaf_node: old_rc.leaf_node,
                parent_blossom: new_pb,
                uf_top: NONE_U32,
                uf_offset: 0,
                owned_head: old_rc.owned_head,
                match_my_leaf: old_rc.match_my_leaf,
                match_peer_leaf: old_rc.match_peer_leaf,
                tree_parent: NONE_U32,
                parent_my_leaf: NONE_U32,
                parent_peer_leaf: NONE_U32,
                tree_next: NONE_U32,
                in_tree_list: NONE_U32,
                shrink_gen: 0,
                lca_stamp: 0,
                peel_stamp: 0,
            };
            pool_write += l;
        }
        debug_assert_eq!(pool_write, self.live_pool_entries);

        let new_blossoms = new_n - n_def;
        self.regions_hot.truncate(new_n);
        self.regions_cold.truncate(new_n);
        self.blossom_spans.truncate(new_blossoms);
        self.blossom_children_pool.truncate(pool_write);
        self.blossom_edges_pool.truncate(pool_write);
        self.blossom_edges_obs_pool.truncate(pool_write);

        shrink_vec_hysteresis(&mut self.regions_hot, new_n);
        shrink_vec_hysteresis(&mut self.regions_cold, new_n);
        shrink_vec_hysteresis(&mut self.blossom_spans, new_blossoms);
        shrink_vec_hysteresis(&mut self.blossom_children_pool, pool_write);
        shrink_vec_hysteresis(&mut self.blossom_edges_pool, pool_write);
        shrink_vec_hysteresis(&mut self.blossom_edges_obs_pool, pool_write);

        self.dead_blossoms = 0;
        self.dead_pool_entries = 0;
        self.tree_head.clear();
        self.event_queue.clear();

        for r in &mut self.retained_mates {
            let nr = map_id(*r, &remap);
            debug_assert!(nr != NONE_U32);
            *r = nr;
        }

        let new_live_blossoms = new_n - n_def;
        remap.clear();
        if remap.capacity() > new_live_blossoms.max(4096).saturating_mul(4) {
            remap.shrink_to(new_live_blossoms.max(2048).saturating_mul(2));
        }
        self.dfs_stack = remap;

        let n_touched_leaves = self.blossom_touched_leaves.len();
        for idx in 0..n_touched_leaves {
            let l = self.blossom_touched_leaves[idx] as usize;
            let rc = &mut self.regions_cold[l];
            rc.uf_top = NONE_U32;
            rc.uf_offset = 0;
            if rc.parent_blossom != NONE_U32 {
                self.regions_hot[l].match_region = NONE_U32;
            }
        }

        let mut touched_verts = 0usize;
        for r in n_def..new_n {
            let mut v = self.regions_cold[r].owned_head;
            if v == NONE_U32 {
                continue;
            }
            let (top, reg_off) = self.resolve_region(r as u32);
            while v != NONE_U32 {
                let vi = v as usize;
                self.nodes_cold[vi].owner = r as u32;
                let fe = self.nodes_cold[vi].base_excess + reg_off;
                self.nodes_hot[vi] = NodeHot {
                    top_owner: top,
                    frozen_excess: fe,
                };
                touched_verts += 1;
                v = self.nodes_cold[vi].vert_next;
            }
        }

        let mut write_leaf = 0usize;
        for idx in 0..n_touched_leaves {
            let l_u32 = self.blossom_touched_leaves[idx];
            let l = l_u32 as usize;
            let mut v = self.regions_cold[l].owned_head;
            if v != NONE_U32 {
                let (top, reg_off) = self.resolve_region(l_u32);
                while v != NONE_U32 {
                    let vi = v as usize;
                    debug_assert_eq!(self.nodes_cold[vi].owner, l_u32);
                    let fe = self.nodes_cold[vi].base_excess + reg_off;
                    self.nodes_hot[vi] = NodeHot {
                        top_owner: top,
                        frozen_excess: fe,
                    };
                    touched_verts += 1;
                    v = self.nodes_cold[vi].vert_next;
                }
            }
            if self.regions_cold[l].parent_blossom != NONE_U32 {
                self.blossom_touched_leaves[write_leaf] = l_u32;
                write_leaf += 1;
            } else {
                self.leaf_blossom_touched[l] = 0;
            }
        }
        self.blossom_touched_leaves.truncate(write_leaf);
        self.last_compact_verts = touched_verts;

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(self.regions_hot.len(), self.regions_cold.len());
            for r in 0..new_n {
                debug_assert_ne!(self.regions_hot[r].state(), STATE_DEAD);
                let pb = self.regions_cold[r].parent_blossom;
                debug_assert!(pb == NONE_U32 || (pb as usize) < new_n);
                if pb == NONE_U32 {
                    let m = self.regions_hot[r].match_region;
                    debug_assert!(
                        m == NONE_U32 || m == BOUNDARY_SENTINEL || (m as usize) < new_n
                    );
                }
                let ut = self.regions_cold[r].uf_top;
                debug_assert!(
                    ut == NONE_U32
                        || ((ut as usize) < new_n
                            && self.regions_hot[ut as usize].state() < STATE_DEAD)
                );
                if r < n_def && pb != NONE_U32 {
                    debug_assert_eq!(self.leaf_blossom_touched[r], 1);
                }
            }
            for v in 0..self.nodes_hot.len() {
                let top = self.nodes_hot[v].top_owner;
                debug_assert!(
                    top == NONE_U32
                        || ((top as usize) < new_n
                            && self.regions_hot[top as usize].state() < STATE_DEAD)
                );
                let ow = self.nodes_cold[v].owner;
                debug_assert!(ow == NONE_U32 || (ow as usize) < new_n);
                if top != NONE_U32 {
                    let (real_top, reg_off) = self.resolve_region_readonly(ow);
                    debug_assert_eq!(top, real_top);
                    debug_assert_eq!(
                        self.nodes_hot[v].frozen_excess,
                        self.nodes_cold[v].base_excess + reg_off
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WeightUndoEntry {
    target: EdgeWeightTarget,
    old_w2x: i32,
    old_min_u: i32,
    old_min_v: i32,
    old_has_any_boundary: bool,
}

#[derive(Debug)]
pub struct CsrSolver {
    graph: CsrGraph,
    config: CsrSolverConfig,
    arena: CsrArena,
    weight_undo_log: Vec<WeightUndoEntry>,
    min_inc_dirty_nodes: Vec<u32>,
    min_inc_dirty_bits: Vec<u64>,
    defect_scratch: Vec<NodeId>,
    has_live_solution: bool,
}

impl CsrSolver {
    pub fn new(graph: CsrGraph, config: CsrSolverConfig) -> Self {
        let n = graph.num_nodes() as usize;
        Self {
            graph,
            config,
            arena: CsrArena::new(n),
            weight_undo_log: Vec::new(),
            min_inc_dirty_nodes: Vec::new(),
            min_inc_dirty_bits: Vec::new(),
            defect_scratch: Vec::new(),
            has_live_solution: false,
        }
    }

    #[inline]
    fn ensure_arena_matches_graph(&mut self) {
        let n = self.graph.num_nodes as usize;
        let scratch_mismatch = match self.arena.dijk_scratch.as_ref() {
            Some(s) => s.dist.len() != n,
            None => false,
        };
        if self.arena.nodes_hot.len() != n
            || self.arena.nodes_cold.len() != n
            || scratch_mismatch
        {
            self.arena = CsrArena::new(n);
            self.weight_undo_log.clear();
            self.min_inc_dirty_nodes.clear();
            self.min_inc_dirty_bits.clear();
            self.has_live_solution = false;
        } else if !self.min_inc_dirty_bits.is_empty()
            && self.min_inc_dirty_bits.len() != n.div_ceil(64)
        {
            self.min_inc_dirty_nodes.clear();
            self.min_inc_dirty_bits.clear();
        }
    }

    #[inline]
    fn mark_min_inc_dirty(&mut self, u: u32) {
        let words = (self.graph.num_nodes as usize).div_ceil(64);
        if self.min_inc_dirty_bits.len() != words {
            self.min_inc_dirty_bits.clear();
            self.min_inc_dirty_bits.resize(words, 0);
        }
        let ui = u as usize;
        let word = &mut self.min_inc_dirty_bits[ui >> 6];
        let mask = 1u64 << (ui & 63);
        if (*word & mask) == 0 {
            *word |= mask;
            self.min_inc_dirty_nodes.push(u);
        }
    }

    #[inline]
    fn flush_min_inc_dirty(&mut self) {
        for u in self.min_inc_dirty_nodes.drain(..) {
            let ui = u as usize;
            self.min_inc_dirty_bits[ui >> 6] &= !(1u64 << (ui & 63));
            self.graph.recompute_min_inc_w2x(u);
        }
    }

    #[inline]
    fn validate_updates(&self, updates: &[EdgeWeightUpdate]) -> Result<(), WarpError> {
        for &upd in updates {
            if upd.new_weight > MAX_CSR_WEIGHT {
                return Err(WarpError::WeightOverflow);
            }
            match upd.target {
                EdgeWeightTarget::Edge(eid) => {
                    if eid >= self.graph.num_edges {
                        return Err(WarpError::InvalidGraph);
                    }
                }
                EdgeWeightTarget::Boundary(u) => {
                    if u >= self.graph.num_nodes {
                        return Err(WarpError::OutOfBoundsNode);
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn apply_raw_weight_update_logged(&mut self, target: EdgeWeightTarget, new_w2x: i32) -> i32 {
        let old_has_any_boundary = self.graph.has_any_boundary;
        match target {
            EdgeWeightTarget::Edge(eid) => {
                let (su, _sv) = self.graph.edge_slots[eid as usize];
                let old_w2x = self.graph.adj[su as usize].w_2x;
                if new_w2x == old_w2x {
                    return old_w2x;
                }
                let (u, v) = self.graph.edge_endpoints[eid as usize];
                let old_min_u = self.graph.min_inc_w2x[u as usize];
                let old_min_v = self.graph.min_inc_w2x[v as usize];
                self.graph.set_edge_weight_raw_2x(eid, new_w2x);
                self.graph.mark_row_dirty(u);
                self.graph.mark_row_dirty(v);
                self.weight_undo_log.push(WeightUndoEntry {
                    target,
                    old_w2x,
                    old_min_u,
                    old_min_v,
                    old_has_any_boundary,
                });
                if new_w2x < old_min_u {
                    self.graph.min_inc_w2x[u as usize] = new_w2x;
                } else if old_w2x == old_min_u && new_w2x > old_w2x {
                    self.mark_min_inc_dirty(u);
                }
                if new_w2x < old_min_v {
                    self.graph.min_inc_w2x[v as usize] = new_w2x;
                } else if old_w2x == old_min_v && new_w2x > old_w2x {
                    self.mark_min_inc_dirty(v);
                }
                old_w2x
            }
            EdgeWeightTarget::Boundary(u) => {
                let old_w2x = self.graph.bnd_weight_2x[u as usize];
                if new_w2x == old_w2x {
                    return old_w2x;
                }
                let old_min_u = self.graph.min_inc_w2x[u as usize];
                self.graph.set_boundary_weight_raw_2x(u, new_w2x);
                self.weight_undo_log.push(WeightUndoEntry {
                    target,
                    old_w2x,
                    old_min_u,
                    old_min_v: NO_BOUNDARY_W2X,
                    old_has_any_boundary,
                });
                if new_w2x < old_min_u {
                    self.graph.min_inc_w2x[u as usize] = new_w2x;
                } else if old_w2x == old_min_u && new_w2x > old_w2x {
                    self.mark_min_inc_dirty(u);
                }
                old_w2x
            }
        }
    }

    pub fn commit_weights(&mut self) {
        self.ensure_arena_matches_graph();
        self.flush_min_inc_dirty();
        for entry in self.weight_undo_log.drain(..) {
            if let EdgeWeightTarget::Edge(eid) = entry.target {
                let (u, v) = self.graph.edge_endpoints[eid as usize];
                if self.graph.row_dirty_count[u as usize] > 0 {
                    self.graph.resort_row(u);
                }
                if self.graph.row_dirty_count[v as usize] > 0 {
                    self.graph.resort_row(v);
                }
            }
        }
        if self.graph.dirty_row_total > 0 {
            let n = self.graph.num_nodes;
            for u in 0..n {
                if self.graph.row_dirty_count[u as usize] > 0 {
                    self.graph.resort_row(u);
                }
            }
        }
    }

    #[inline]
    pub fn weight_undo_len(&self) -> usize {
        self.weight_undo_log.len()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_region_len(&self) -> usize {
        self.arena.regions_hot.len()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_region_capacity(&self) -> usize {
        self.arena
            .regions_hot
            .capacity()
            .min(self.arena.regions_cold.capacity())
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_regions_cold_capacity(&self) -> usize {
        self.arena.regions_cold.capacity()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_blossom_pool_len(&self) -> usize {
        self.arena.blossom_children_pool.len()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_blossom_pool_capacity(&self) -> usize {
        self.arena.blossom_children_pool.capacity()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_dfs_stack_capacity(&self) -> usize {
        self.arena.dfs_stack.capacity()
    }

    #[doc(hidden)]
    #[inline]
    pub fn arena_dead_blossoms(&self) -> u32 {
        self.arena.dead_blossoms
    }

    #[doc(hidden)]
    #[inline]
    pub fn has_dijkstra_scratch(&self) -> bool {
        self.arena.dijk_scratch.is_some()
    }

    #[inline]
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    #[inline]
    pub fn graph_mut(&mut self) -> &mut CsrGraph {
        self.commit_weights();
        self.min_inc_dirty_nodes.clear();
        self.min_inc_dirty_bits.clear();
        self.has_live_solution = false;
        &mut self.graph
    }

    #[inline]
    pub fn config(&self) -> &CsrSolverConfig {
        &self.config
    }

    pub fn apply_scoped_weight_updates(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<(), WarpError> {
        self.ensure_arena_matches_graph();
        self.validate_updates(updates)?;
        self.has_live_solution = false;
        for &upd in updates {
            let new_w2x = (upd.new_weight as i32) * 2;
            self.apply_raw_weight_update_logged(upd.target, new_w2x);
        }
        Ok(())
    }

    pub fn revert_weights(&mut self) {
        self.ensure_arena_matches_graph();
        while let Some(entry) = self.weight_undo_log.pop() {
            match entry.target {
                EdgeWeightTarget::Edge(eid) => {
                    self.graph.set_edge_weight_raw_2x(eid, entry.old_w2x);
                    let (u, v) = self.graph.edge_endpoints[eid as usize];
                    self.graph.unmark_row_dirty(u);
                    self.graph.unmark_row_dirty(v);
                    self.graph.min_inc_w2x[u as usize] = entry.old_min_u;
                    self.graph.min_inc_w2x[v as usize] = entry.old_min_v;
                }
                EdgeWeightTarget::Boundary(u) => {
                    self.graph.set_boundary_weight_raw_2x(u, entry.old_w2x);
                    self.graph.min_inc_w2x[u as usize] = entry.old_min_u;
                }
            }
            self.graph.has_any_boundary = entry.old_has_any_boundary;
        }
        for u in self.min_inc_dirty_nodes.drain(..) {
            let ui = u as usize;
            self.min_inc_dirty_bits[ui >> 6] &= !(1u64 << (ui & 63));
        }
        self.has_live_solution = false;
    }

    fn run_fresh_solve<const RECORD_TIMING: bool>(
        &mut self,
        defects: &[NodeId],
    ) -> Result<CsrSolveStats, WarpError> {
        self.ensure_arena_matches_graph();
        self.flush_min_inc_dirty();
        self.has_live_solution = false;
        let stats = run_fresh_solve_with_arena::<RECORD_TIMING>(
            &self.graph,
            &self.config,
            &mut self.arena,
            defects,
        )?;
        self.has_live_solution = true;
        Ok(stats)
    }

    pub fn solve(&mut self, defects: &[NodeId]) -> Result<CsrMatchingSolution, WarpError> {
        let stats = self.run_fresh_solve::<true>(defects)?;
        let (pairs, total_weight, obs_mask) = extract_matching(&mut self.arena)?;
        let dual_objective_2x = compute_dual_objective_2x(&self.arena);
        let sol = CsrMatchingSolution {
            total_weight,
            dual_objective_2x,
            obs_mask,
            pairs,
            stats,
        };
        if cfg!(debug_assertions) && self.config.verify_certificate_debug {
            let cert = build_csr_certificate(
                &self.arena,
                self.graph.num_nodes as usize,
                total_weight,
                dual_objective_2x,
            );
            verify_csr_primal_dual_certificate(&self.graph, defects, &sol, &cert)?;
        }
        Ok(sol)
    }

    pub fn solve_weight_and_obs(&mut self, defects: &[NodeId]) -> Result<(u64, u64), WarpError> {
        let _stats = self.run_fresh_solve::<false>(defects)?;
        extract_weight_and_obs(&mut self.arena)
    }

    #[doc(hidden)]
    #[inline]
    pub fn debug_defect_scratch_capacity(&self) -> usize {
        self.defect_scratch.capacity()
    }

    pub fn solve_weight_and_obs_dense_u8(
        &mut self,
        syndrome: &[u8],
    ) -> Result<(u64, u64), WarpError> {
        let n_nodes = self.graph.num_nodes as usize;
        let mut scratch = std::mem::take(&mut self.defect_scratch);
        let extract_res = extract_dense_u8_defects(n_nodes, syndrome, &mut scratch);
        if let Err(e) = extract_res {
            maybe_trim_defect_scratch(&mut scratch);
            self.defect_scratch = scratch;
            return Err(e);
        }
        let res = self.solve_weight_and_obs(&scratch);
        maybe_trim_defect_scratch(&mut scratch);
        self.defect_scratch = scratch;
        res
    }

    pub fn solve_weight_and_obs_bitpacked(
        &mut self,
        packed: &[u8],
    ) -> Result<(u64, u64), WarpError> {
        let n_nodes = self.graph.num_nodes as usize;
        let mut scratch = std::mem::take(&mut self.defect_scratch);
        let extract_res = extract_bitpacked_defects(n_nodes, packed, &mut scratch);
        if let Err(e) = extract_res {
            maybe_trim_defect_scratch(&mut scratch);
            self.defect_scratch = scratch;
            return Err(e);
        }
        let res = self.solve_weight_and_obs(&scratch);
        maybe_trim_defect_scratch(&mut scratch);
        self.defect_scratch = scratch;
        res
    }

    pub fn solve_with_certificate(
        &mut self,
        defects: &[NodeId],
    ) -> Result<(CsrMatchingSolution, CsrDualCertificate), WarpError> {
        let stats = self.run_fresh_solve::<true>(defects)?;
        let (pairs, total_weight, obs_mask) = extract_matching(&mut self.arena)?;
        let dual_objective_2x = compute_dual_objective_2x(&self.arena);
        let sol = CsrMatchingSolution {
            total_weight,
            dual_objective_2x,
            obs_mask,
            pairs,
            stats,
        };
        let cert = build_csr_certificate(
            &self.arena,
            self.graph.num_nodes as usize,
            total_weight,
            dual_objective_2x,
        );
        verify_csr_primal_dual_certificate(&self.graph, defects, &sol, &cert)?;
        Ok((sol, cert))
    }

    pub fn decode_to_edges(
        &mut self,
        defects: &[NodeId],
    ) -> Result<(CsrMatchingSolution, Vec<CsrMatchedEdge>), WarpError> {
        let sol = self.solve(defects)?;
        let mut out_edges = Vec::with_capacity(sol.pairs.len() * 2);
        for pair in &sol.pairs {
            extract_pair_edges(
                &self.graph,
                &mut self.arena,
                pair.u.0,
                pair.v.map(|x| x.0),
                pair.weight,
                pair.obs_mask,
                &mut out_edges,
            )?;
        }
        Ok((sol, out_edges))
    }

    pub fn extract_current_matched_edges(&mut self) -> Result<Vec<CsrMatchedEdge>, WarpError> {
        self.ensure_arena_matches_graph();
        if !self.has_live_solution {
            return Err(WarpError::NoLiveSolution);
        }
        let (pairs, _tw, _obs) = extract_matching(&mut self.arena)?;
        let mut out_edges = Vec::with_capacity(pairs.len() * 2);
        for pair in &pairs {
            extract_pair_edges(
                &self.graph,
                &mut self.arena,
                pair.u.0,
                pair.v.map(|x| x.0),
                pair.weight,
                pair.obs_mask,
                &mut out_edges,
            )?;
        }
        Ok(out_edges)
    }

    fn run_repair_in_place(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<CsrWarmStats, WarpError> {
        self.ensure_arena_matches_graph();
        if !self.has_live_solution {
            return Err(WarpError::NoLiveSolution);
        }
        self.validate_updates(updates)?;
        self.run_repair_in_place_validated(updates)
    }

    fn run_repair_in_place_validated(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<CsrWarmStats, WarpError> {
        let start_instant = Instant::now();
        let n_def = self.arena.num_defects;
        let mut wstats = CsrWarmStats {
            num_updates: updates.len() as u32,
            retained_defects: n_def,
            ..CsrWarmStats::default()
        };

        if updates.is_empty() {
            wstats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
            return Ok(wstats);
        }

        self.has_live_solution = false;
        let epoch = self.arena.next_peel_epoch();
        self.arena.peel_list.clear();
        self.arena.kept_mates.clear();
        self.arena.retained_mates.clear();
        self.arena.released_leaves.clear();

        for &upd in updates {
            let new_w2x = (upd.new_weight as i32) * 2;
            let new_w2x_i64 = i64::from(new_w2x);
            match upd.target {
                EdgeWeightTarget::Edge(eid) => {
                    let old_w2x = self.apply_raw_weight_update_logged(upd.target, new_w2x);
                    if new_w2x == old_w2x {
                        continue;
                    }
                    let old_w2x_i64 = i64::from(old_w2x);
                    let (u, v) = self.graph.edge_endpoints[eid as usize];
                    let (ru, fe_u) = self.arena.resolve_vertex(u);
                    let (rv, fe_v) = self.arena.resolve_vertex(v);
                    if new_w2x < old_w2x {
                        if ru == NONE_U32 && rv == NONE_U32 {
                            continue;
                        }
                        let ex_u = self.arena.resolved_vertex_excess(ru, fe_u, 0);
                        let ex_v = self.arena.resolved_vertex_excess(rv, fe_v, 0);
                        if ru != rv {
                            if ex_u + ex_v > new_w2x_i64 {
                                if ru != NONE_U32
                                    && rv != NONE_U32
                                    && ru < n_def
                                    && rv < n_def
                                    && self.arena.regions_hot[ru as usize].match_region == rv
                                    && self.arena.regions_cold[ru as usize].leaf_node == u
                                    && self.arena.regions_cold[rv as usize].leaf_node == v
                                    && self.arena.regions_cold[ru as usize].peel_stamp != epoch
                                    && self.arena.regions_cold[rv as usize].peel_stamp != epoch
                                {
                                    let half = new_w2x_i64 >> 1;
                                    let (new_ru, new_rv) = if half <= ex_u && half <= ex_v {
                                        (half, half)
                                    } else if ex_u < half {
                                        (ex_u, new_w2x_i64 - ex_u)
                                    } else {
                                        (new_w2x_i64 - ex_v, ex_v)
                                    };
                                    self.arena.shrink_frozen_leaf_radius_in_place(ru, new_ru);
                                    self.arena.shrink_frozen_leaf_radius_in_place(rv, new_rv);
                                    let obs = self.graph.edge_obs_at(eid as usize);
                                    self.arena.regions_cold[ru as usize].match_obs = obs;
                                    self.arena.regions_cold[rv as usize].match_obs = obs;
                                    wstats.in_place_shrunk_pairs += 1;
                                } else {
                                    let transferred = if rv == NONE_U32 {
                                        try_dual_transfer_leaf(
                                            &self.graph,
                                            &mut self.arena,
                                            ru,
                                            u,
                                            new_w2x_i64,
                                            epoch,
                                        )
                                    } else if ru == NONE_U32 {
                                        try_dual_transfer_leaf(
                                            &self.graph,
                                            &mut self.arena,
                                            rv,
                                            v,
                                            new_w2x_i64,
                                            epoch,
                                        )
                                    } else if ex_u > (new_w2x_i64 >> 1)
                                        && ex_v <= (new_w2x_i64 >> 1)
                                    {
                                        try_dual_transfer_leaf(
                                            &self.graph,
                                            &mut self.arena,
                                            ru,
                                            u,
                                            new_w2x_i64 - ex_v,
                                            epoch,
                                        )
                                    } else if ex_v > (new_w2x_i64 >> 1)
                                        && ex_u <= (new_w2x_i64 >> 1)
                                    {
                                        try_dual_transfer_leaf(
                                            &self.graph,
                                            &mut self.arena,
                                            rv,
                                            v,
                                            new_w2x_i64 - ex_u,
                                            epoch,
                                        )
                                    } else {
                                        false
                                    };
                                    if transferred {
                                        wstats.in_place_shrunk_pairs += 1;
                                    } else {
                                        wstats.violated_updates += 1;
                                        if ru != NONE_U32 {
                                            mark_peel_region(&mut self.arena, ru, epoch);
                                        }
                                        if rv != NONE_U32 {
                                            mark_peel_region(&mut self.arena, rv, epoch);
                                        }
                                    }
                                }
                            }
                        } else if ru >= n_def || (ex_u - ex_v).abs() > new_w2x_i64 {
                            wstats.violated_updates += 1;
                            mark_peel_region(&mut self.arena, ru, epoch);
                        }
                    } else if ru != NONE_U32 && rv != NONE_U32 {
                        if ru == rv {
                            wstats.violated_updates += 1;
                            mark_peel_region(&mut self.arena, ru, epoch);
                        } else {
                            let ex_u = self.arena.resolved_vertex_excess(ru, fe_u, 0);
                            let ex_v = self.arena.resolved_vertex_excess(rv, fe_v, 0);
                            if ex_u + ex_v >= old_w2x_i64 {
                                wstats.violated_updates += 1;
                                mark_peel_region(&mut self.arena, ru, epoch);
                                mark_peel_region(&mut self.arena, rv, epoch);
                            }
                        }
                    } else if ru != NONE_U32 {
                        let ex_u = self.arena.resolved_vertex_excess(ru, fe_u, 0);
                        if ex_u >= old_w2x_i64 {
                            wstats.violated_updates += 1;
                            mark_peel_region(&mut self.arena, ru, epoch);
                        }
                    } else if rv != NONE_U32 {
                        let ex_v = self.arena.resolved_vertex_excess(rv, fe_v, 0);
                        if ex_v >= old_w2x_i64 {
                            wstats.violated_updates += 1;
                            mark_peel_region(&mut self.arena, rv, epoch);
                        }
                    }
                }
                EdgeWeightTarget::Boundary(u) => {
                    let old_w2x = self.apply_raw_weight_update_logged(upd.target, new_w2x);
                    if new_w2x == old_w2x {
                        continue;
                    }
                    let old_w2x_i64 = i64::from(old_w2x);
                    let (ru, fe_u) = self.arena.resolve_vertex(u);
                    if ru == NONE_U32 {
                        continue;
                    }
                    let ex_u = self.arena.resolved_vertex_excess(ru, fe_u, 0);
                    if new_w2x < old_w2x {
                        if ex_u > new_w2x_i64 {
                            if ru < n_def
                                && self.arena.regions_hot[ru as usize].match_region
                                    == BOUNDARY_SENTINEL
                                && self.arena.regions_cold[ru as usize].leaf_node == u
                                && self.arena.regions_cold[ru as usize].peel_stamp != epoch
                            {
                                self.arena
                                    .shrink_frozen_leaf_radius_in_place(ru, new_w2x_i64);
                                self.arena.regions_cold[ru as usize].match_obs =
                                    self.graph.bnd_obs[u as usize];
                                wstats.in_place_shrunk_pairs += 1;
                            } else if try_dual_transfer_leaf(
                                &self.graph,
                                &mut self.arena,
                                ru,
                                u,
                                new_w2x_i64,
                                epoch,
                            ) {
                                wstats.in_place_shrunk_pairs += 1;
                            } else {
                                wstats.violated_updates += 1;
                                mark_peel_region(&mut self.arena, ru, epoch);
                            }
                        }
                    } else if ex_u >= old_w2x_i64 {
                        wstats.violated_updates += 1;
                        mark_peel_region(&mut self.arena, ru, epoch);
                    }
                }
            }
        }

        if self.arena.peel_list.is_empty() {
            self.has_live_solution = true;
            wstats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
            return Ok(wstats);
        }

        let n_peel = self.arena.peel_list.len();
        for idx in 0..n_peel {
            let r = self.arena.peel_list[idx];
            let m = self.arena.regions_hot[r as usize].match_region;
            if m != NONE_U32
                && m != BOUNDARY_SENTINEL
                && self.arena.regions_cold[m as usize].peel_stamp != epoch
            {
                self.arena.kept_mates.push(m);
            }
        }

        let mut dissolved_regions = 0u32;
        for idx in 0..n_peel {
            let r = self.arena.peel_list[idx];
            dissolve_top_region(&mut self.arena, r);
            dissolved_regions += 1;
        }

        let n_mates = self.arena.kept_mates.len();
        for idx in 0..n_mates {
            let m = self.arena.kept_mates[idx];
            let mi = m as usize;
            if self.arena.regions_hot[mi].state() == STATE_DEAD
                || self.arena.regions_hot[mi].match_region == NONE_U32
            {
                continue;
            }
            self.arena.regions_hot[mi].match_region = NONE_U32;
            self.arena.regions_hot[mi].set_tree_id(NONE_TREE);
            {
                let rc = &mut self.arena.regions_cold[mi];
                rc.match_my_leaf = NONE_U32;
                rc.match_peer_leaf = NONE_U32;
                rc.match_obs = 0;
                rc.tree_parent = NONE_U32;
            }

            let sample_v = self.arena.region_sample_leaf_node(m);
            let parity = self.arena.vertex_excess(sample_v, 0) & 1;
            if parity != 0 {
                if self.arena.regions_hot[mi].radius_offset >= 1 {
                    let leaf_v = self.arena.regions_cold[mi].leaf_node;
                    let cur_rad = self.arena.regions_hot[mi].radius_offset;
                    loop {
                        let head = self.arena.regions_cold[mi].owned_head;
                        if head == NONE_U32
                            || head == leaf_v
                            || i64::from(self.arena.nodes_cold[head as usize].base_excess)
                                + cur_rad
                                != 0
                        {
                            break;
                        }
                        let hi = head as usize;
                        self.arena.regions_cold[mi].owned_head = self.arena.nodes_cold[hi].vert_next;
                        self.arena.clear_node_ownership(hi);
                    }
                    self.arena.regions_hot[mi].radius_offset -= 1;
                    self.arena.set_region_state(m, STATE_PLUS, 0);
                    self.arena.retained_mates.push(m);
                } else {
                    dissolve_top_region(&mut self.arena, m);
                    dissolved_regions += 1;
                }
            } else {
                self.arena.set_region_state(m, STATE_PLUS, 0);
                self.arena.retained_mates.push(m);
            }
        }

        let n_rel = self.arena.released_leaves.len();
        for idx in 0..n_rel {
            let leaf = self.arena.released_leaves[idx];
            let li = leaf as usize;
            let d = self.arena.regions_cold[li].leaf_node;
            let di = d as usize;
            self.arena.regions_hot[li] = RegionHot::new(STATE_PLUS, 0, NONE_TREE);
            {
                let rc = &mut self.arena.regions_cold[li];
                rc.parent_blossom = NONE_U32;
                rc.uf_top = NONE_U32;
                rc.uf_offset = 0;
                rc.sub_radius_sum = 0;
                rc.owned_head = d;
                rc.match_my_leaf = NONE_U32;
                rc.match_peer_leaf = NONE_U32;
                rc.match_obs = 0;
                rc.tree_parent = NONE_U32;
                rc.in_tree_list = NONE_U32;
                rc.tree_next = NONE_U32;
            }
            self.arena.nodes_hot[di] = NodeHot {
                top_owner: leaf,
                frozen_excess: 0,
            };
            let cold = &mut self.arena.nodes_cold[di];
            cold.owner = leaf;
            cold.base_excess = 0;
            cold.source_leaf = leaf;
            cold.vert_next = NONE_U32;
            cold.pred_obs = 0;
            cold.next_adj_slot = NONE_U32;
        }

        if self.config.enable_min_edge_prematch && n_rel >= 2 {
            prematch_released_leaves(&self.graph, &mut self.arena, n_rel);
        }

        self.arena.maybe_compact_dead_blossoms();
        self.arena.event_queue.clear();
        self.arena.tree_head.clear();

        let mut unmatched_trees = 0u32;
        for idx in 0..n_rel {
            let root = self.arena.released_leaves[idx];
            if self.arena.regions_hot[root as usize].match_region != NONE_U32 {
                continue;
            }
            let tid = self.arena.tree_head.len() as u32;
            self.arena.tree_head.push(NONE_U32);
            self.arena.regions_hot[root as usize].set_tree_id(tid);
            self.arena.add_to_tree_list(tid, root);
            unmatched_trees += 1;
        }
        let n_ret_mates = self.arena.retained_mates.len();
        for idx in 0..n_ret_mates {
            let root = self.arena.retained_mates[idx];
            if self.arena.regions_hot[root as usize].match_region != NONE_U32 {
                continue;
            }
            let tid = self.arena.tree_head.len() as u32;
            self.arena.tree_head.push(NONE_U32);
            self.arena.regions_hot[root as usize].set_tree_id(tid);
            self.arena.add_to_tree_list(tid, root);
            unmatched_trees += 1;
        }

        for idx in 0..n_rel {
            let root = self.arena.released_leaves[idx];
            if self.arena.regions_hot[root as usize].state() != STATE_PLUS {
                continue;
            }
            let u = self.arena.regions_cold[root as usize].leaf_node;
            schedule_outgoing_vertex(&self.graph, &mut self.arena, u, 0);
        }
        for idx in 0..n_ret_mates {
            let root = self.arena.retained_mates[idx];
            if self.arena.regions_hot[root as usize].state() != STATE_PLUS {
                continue;
            }
            schedule_region_as_plus(&self.graph, &mut self.arena, root, 0);
        }

        self.arena.retained_mates.clear();
        self.arena.released_leaves.clear();
        let mut repair_stats = CsrSolveStats::default();
        run_blossom_loop(
            &self.graph,
            &mut self.arena,
            unmatched_trees,
            &mut repair_stats,
        )?;
        self.arena.maybe_compact_dead_blossoms();
        self.has_live_solution = true;

        wstats.peeled_regions = dissolved_regions;
        wstats.peeled_defects = n_rel as u32;
        wstats.retained_defects = n_def.saturating_sub(n_rel as u32);
        wstats.unmatched_mates_kept = n_ret_mates as u32;
        wstats.repair_augmentations = repair_stats.augmentations;
        wstats.repair_blossoms_created = repair_stats.blossoms_created;
        wstats.repair_blossoms_expanded = repair_stats.blossoms_expanded;
        wstats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
        Ok(wstats)
    }

    fn build_repair_solution(&mut self, wstats: CsrWarmStats) -> Result<CsrMatchingSolution, WarpError> {
        let (pairs, total_weight, obs_mask) = extract_matching(&mut self.arena)?;
        let dual_objective_2x = compute_dual_objective_2x(&self.arena);
        let stats = CsrSolveStats {
            num_nodes: self.graph.num_nodes,
            num_defects: self.arena.num_defects,
            prematched_pairs: 0,
            prematched_boundary: 0,
            blossoms_created: wstats.repair_blossoms_created,
            blossoms_expanded: wstats.repair_blossoms_expanded,
            augmentations: wstats.repair_augmentations,
            elapsed_ns: wstats.elapsed_ns,
        };
        Ok(CsrMatchingSolution {
            total_weight,
            dual_objective_2x,
            obs_mask,
            pairs,
            stats,
        })
    }

    pub fn reweight_and_repair_in_place(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<(CsrMatchingSolution, CsrWarmStats), WarpError> {
        let wstats = self.run_repair_in_place(updates)?;
        let sol = self.build_repair_solution(wstats)?;
        Ok((sol, wstats))
    }

    pub fn reweight_and_repair_obs_in_place(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<(u64, u64, CsrWarmStats), WarpError> {
        let wstats = self.run_repair_in_place(updates)?;
        let (total_weight, obs_mask) = extract_weight_and_obs(&mut self.arena)?;
        Ok((total_weight, obs_mask, wstats))
    }

    fn validate_defects_match_arena(&self, defects: &[NodeId]) -> Result<(), WarpError> {
        let n_nodes = self.graph.num_nodes;
        if !self.graph.has_any_boundary && (defects.len() & 1) != 0 {
            return Err(WarpError::OddDefectCount);
        }
        let n_def = self.arena.num_defects as usize;
        let fast_match = defects.len() == n_def
            && defects
                .iter()
                .enumerate()
                .all(|(i, &d)| d.0 < n_nodes && self.arena.regions_cold[i].leaf_node == d.0);
        if fast_match {
            return Ok(());
        }
        let mut seen = vec![0u64; (n_nodes as usize).div_ceil(64)];
        for &d in defects {
            if d.0 >= n_nodes {
                return Err(WarpError::OutOfBoundsNode);
            }
            let di = d.0 as usize;
            let word = di >> 6;
            let mask = 1u64 << (di & 63);
            if (seen[word] & mask) != 0 {
                return Err(WarpError::DuplicateDefect);
            }
            seen[word] |= mask;
        }
        if defects.len() != n_def {
            return Err(WarpError::CertificateInvalid);
        }
        for &d in defects {
            if self.arena.nodes_cold[d.0 as usize].defect_region == NONE_U32 {
                return Err(WarpError::CertificateInvalid);
            }
        }
        Ok(())
    }

    pub fn reweight_and_repair_with_certificate(
        &mut self,
        defects: &[NodeId],
        updates: &[EdgeWeightUpdate],
    ) -> Result<(CsrMatchingSolution, CsrWarmStats, CsrDualCertificate), WarpError> {
        self.ensure_arena_matches_graph();
        if !self.has_live_solution {
            return Err(WarpError::NoLiveSolution);
        }
        self.validate_defects_match_arena(defects)?;
        self.validate_updates(updates)?;
        let wstats = self.run_repair_in_place_validated(updates)?;
        let sol = self.build_repair_solution(wstats)?;
        let cert = build_csr_certificate(
            &self.arena,
            self.graph.num_nodes as usize,
            sol.total_weight,
            sol.dual_objective_2x,
        );
        verify_csr_primal_dual_certificate(&self.graph, defects, &sol, &cert)?;
        Ok((sol, wstats, cert))
    }
}

#[inline]
fn extract_dense_u8_defects(
    n_nodes: usize,
    syndrome: &[u8],
    scratch: &mut Vec<NodeId>,
) -> Result<(), WarpError> {
    scratch.clear();
    if syndrome.len() > n_nodes {
        return Err(WarpError::OutOfBoundsNode);
    }
    let mut base = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_u8, vmaxvq_u8};
        let chunks16 = syndrome.chunks_exact(16);
        let rem16 = chunks16.remainder();
        for chunk in chunks16 {
            let max_lane = unsafe { vmaxvq_u8(vld1q_u8(chunk.as_ptr())) };
            if max_lane != 0 {
                let mut lo = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                while lo != 0 {
                    let tz = (lo.trailing_zeros() >> 3) as usize;
                    scratch.push(NodeId((base + tz) as u32));
                    lo &= !(0xFFu64 << (tz << 3));
                }
                let mut hi = u64::from_le_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                    chunk[15],
                ]);
                while hi != 0 {
                    let tz = (hi.trailing_zeros() >> 3) as usize;
                    scratch.push(NodeId((base + 8 + tz) as u32));
                    hi &= !(0xFFu64 << (tz << 3));
                }
            }
            base += 16;
        }
        for (off, &b) in rem16.iter().enumerate() {
            if b != 0 {
                scratch.push(NodeId((base + off) as u32));
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let chunks = syndrome.chunks_exact(8);
        let rem = chunks.remainder();
        for chunk in chunks {
            let mut w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            while w != 0 {
                let tz = (w.trailing_zeros() >> 3) as usize;
                scratch.push(NodeId((base + tz) as u32));
                w &= !(0xFFu64 << (tz << 3));
            }
            base += 8;
        }
        for (off, &b) in rem.iter().enumerate() {
            if b != 0 {
                scratch.push(NodeId((base + off) as u32));
            }
        }
    }

    Ok(())
}

#[inline]
fn extract_bitpacked_defects(
    n_nodes: usize,
    packed: &[u8],
    scratch: &mut Vec<NodeId>,
) -> Result<(), WarpError> {
    scratch.clear();
    let chunks = packed.chunks_exact(8);
    let rem = chunks.remainder();
    let mut base = 0usize;
    for chunk in chunks {
        let mut w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let idx = base + tz;
            if idx >= n_nodes {
                scratch.clear();
                return Err(WarpError::OutOfBoundsNode);
            }
            scratch.push(NodeId(idx as u32));
            w &= w - 1;
        }
        base += 64;
    }
    for &byte in rem {
        let mut b = byte;
        while b != 0 {
            let tz = b.trailing_zeros() as usize;
            let idx = base + tz;
            if idx >= n_nodes {
                scratch.clear();
                return Err(WarpError::OutOfBoundsNode);
            }
            scratch.push(NodeId(idx as u32));
            b &= b - 1;
        }
        base += 8;
    }
    Ok(())
}

fn run_fresh_solve_with_arena<const RECORD_TIMING: bool>(
    graph: &CsrGraph,
    config: &CsrSolverConfig,
    arena: &mut CsrArena,
    defects: &[NodeId],
) -> Result<CsrSolveStats, WarpError> {
    let start_instant = if RECORD_TIMING {
        Some(Instant::now())
    } else {
        None
    };
    arena.clear_previous_solve();

    let n_nodes = graph.num_nodes;
    let n_nodes_usize = n_nodes as usize;
    assert_eq!(arena.nodes_hot.len(), n_nodes_usize);
    assert_eq!(arena.nodes_cold.len(), n_nodes_usize);
    assert_eq!(graph.row_ptr.len(), n_nodes_usize + 1);
    assert_eq!(graph.bnd_weight_2x.len(), n_nodes_usize);
    assert_eq!(graph.bnd_obs.len(), n_nodes_usize);
    assert_eq!(graph.min_inc_w2x.len(), n_nodes_usize);
    assert_eq!(graph.row_dirty_count.len(), n_nodes_usize);
    if !graph.has_any_boundary && (defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    let n_def = defects.len();
    if n_def >= NONE_TREE as usize {
        return Err(WarpError::InvalidGraph);
    }
    let mut stats = CsrSolveStats {
        num_nodes: n_nodes,
        num_defects: n_def as u32,
        ..CsrSolveStats::default()
    };

    if n_def == 0 {
        if let Some(t0) = start_instant {
            stats.elapsed_ns = t0.elapsed().as_nanos() as u64;
        }
        return Ok(stats);
    }

    let reserve_def = n_def.min(n_nodes_usize);
    let region_cap = reserve_def.saturating_add(reserve_def / 8);
    arena.reserve_regions(region_cap);
    reserve_region_vec(&mut arena.leaf_blossom_touched, reserve_def);

    for (idx, &d) in defects.iter().enumerate() {
        if d.0 >= n_nodes {
            arena.clear_previous_solve();
            return Err(WarpError::OutOfBoundsNode);
        }
        let di = d.0 as usize;
        if arena.nodes_cold[di].defect_region != NONE_U32 {
            arena.clear_previous_solve();
            return Err(WarpError::DuplicateDefect);
        }
        let r = idx as u32;
        arena.push_region(d.0, STATE_PLUS, 0, d.0, NONE_TREE);
        arena.nodes_hot[di] = NodeHot {
            top_owner: r,
            frozen_excess: 0,
        };
        let cold = &mut arena.nodes_cold[di];
        cold.defect_region = r;
        cold.owner = r;
        cold.base_excess = 0;
        cold.source_leaf = r;
        cold.vert_next = NONE_U32;
        cold.pred_obs = 0;
        cold.next_adj_slot = NONE_U32;
        arena.num_defects = r + 1;
    }

    if config.enable_min_edge_prematch {
        let (p_pairs, p_bnd) = prematch_csr(graph, arena);
        stats.prematched_pairs = p_pairs;
        stats.prematched_boundary = p_bnd;
    }

    let unmatched_count = arena.regions_hot[..n_def]
        .iter()
        .filter(|rh| rh.match_region == NONE_U32)
        .count();
    reserve_region_vec(&mut arena.tree_head, unmatched_count);

    let mut unmatched_trees = 0u32;
    for r in 0..(n_def as u32) {
        if arena.regions_hot[r as usize].match_region == NONE_U32 {
            let tid = arena.tree_head.len() as u32;
            arena.tree_head.push(NONE_U32);
            arena.regions_hot[r as usize].set_tree_id(tid);
            arena.add_to_tree_list(tid, r);
            unmatched_trees += 1;
        }
    }

    for r in 0..(n_def as u32) {
        if arena.regions_hot[r as usize].state() == STATE_PLUS {
            let u = arena.regions_cold[r as usize].leaf_node;
            schedule_outgoing_vertex(graph, arena, u, 0);
        }
    }

    run_blossom_loop(graph, arena, unmatched_trees, &mut stats)?;
    if let Some(t0) = start_instant {
        stats.elapsed_ns = t0.elapsed().as_nanos() as u64;
    }
    Ok(stats)
}

#[inline]
fn solve_weight_and_obs_bitpacked_with_arena(
    graph: &CsrGraph,
    config: &CsrSolverConfig,
    arena: &mut CsrArena,
    scratch: &mut Vec<NodeId>,
    packed: &[u8],
) -> Result<(u64, u64), WarpError> {
    extract_bitpacked_defects(graph.num_nodes as usize, packed, scratch)?;
    let _stats = run_fresh_solve_with_arena::<false>(graph, config, arena, scratch)?;
    extract_weight_and_obs(arena)
}

#[inline]
fn mark_peel_region(arena: &mut CsrArena, r: u32, epoch: u32) {
    let ri = r as usize;
    if arena.regions_cold[ri].peel_stamp != epoch {
        arena.regions_cold[ri].peel_stamp = epoch;
        arena.peel_list.push(r);
    }
}

#[inline]
fn try_dual_transfer_leaf(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    ru: u32,
    u: u32,
    max_new_yu: i64,
    epoch: u32,
) -> bool {
    if ru >= arena.num_defects || max_new_yu < 0 {
        return false;
    }
    let rui = ru as usize;
    let ru_cold = arena.regions_cold[rui];
    if ru_cold.peel_stamp == epoch
        || ru_cold.leaf_node != u
        || ru_cold.owned_head != u
        || arena.nodes_cold[u as usize].vert_next != NONE_U32
    {
        return false;
    }
    let mate = arena.regions_hot[rui].match_region;
    if mate == NONE_U32 || mate == BOUNDARY_SENTINEL || mate >= arena.num_defects {
        return false;
    }
    let mi = mate as usize;
    let m_cold = arena.regions_cold[mi];
    let m_node = m_cold.leaf_node;
    if m_cold.peel_stamp == epoch
        || m_cold.owned_head != m_node
        || arena.nodes_cold[m_node as usize].vert_next != NONE_U32
    {
        return false;
    }
    let old_yu = arena.regions_hot[rui].radius_offset;
    if max_new_yu >= old_yu {
        return true;
    }
    let delta = old_yu - max_new_yu;
    let new_ym = arena.regions_hot[mi].radius_offset + delta;
    let mni = m_node as usize;
    if new_ym > i64::from(graph.bnd_weight_2x[mni]) || new_ym > i64::from(i32::MAX) {
        return false;
    }
    let lo = graph.row_ptr[mni] as usize;
    let hi = graph.row_ptr[mni + 1] as usize;
    for e in &graph.adj[lo..hi] {
        let to = e.to();
        if to == u {
            continue;
        }
        let ez = arena.vertex_excess(to, 0);
        if new_ym + ez > i64::from(e.w_2x) {
            return false;
        }
    }
    arena.regions_hot[rui].radius_offset = max_new_yu;
    arena.regions_hot[mi].radius_offset = new_ym;
    true
}

fn can_prematch_released_pair(
    graph: &CsrGraph,
    arena: &CsrArena,
    u: u32,
    v: u32,
    half_w: i64,
) -> bool {
    let ui = u as usize;
    let vi = v as usize;
    if half_w > i64::from(graph.bnd_weight_2x[ui]) || half_w > i64::from(graph.bnd_weight_2x[vi]) {
        return false;
    }
    let lo_u = graph.row_ptr[ui] as usize;
    let hi_u = graph.row_ptr[ui + 1] as usize;
    for e in &graph.adj[lo_u..hi_u] {
        let to = e.to();
        if to == v {
            continue;
        }
        if half_w + arena.vertex_excess(to, 0) > i64::from(e.w_2x) {
            return false;
        }
    }
    let lo_v = graph.row_ptr[vi] as usize;
    let hi_v = graph.row_ptr[vi + 1] as usize;
    for e in &graph.adj[lo_v..hi_v] {
        let to = e.to();
        if to == u {
            continue;
        }
        if half_w + arena.vertex_excess(to, 0) > i64::from(e.w_2x) {
            return false;
        }
    }
    true
}

fn prematch_released_leaves(graph: &CsrGraph, arena: &mut CsrArena, n_rel: usize) {
    for idx in 0..n_rel {
        let r = arena.released_leaves[idx];
        if arena.regions_hot[r as usize].match_region != NONE_U32 {
            continue;
        }
        let u = arena.regions_cold[r as usize].leaf_node;
        let ui = u as usize;
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        let mut best_vr = NONE_U32;
        let mut best_v = 0u32;
        let mut best_w2 = i32::MAX;
        let mut best_entry = AdjEntry {
            to_packed: 0,
            w_2x: 0,
        };
        let mut best_slot = 0usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let to = e.to();
            let ti = to as usize;
            let vr = arena.nodes_cold[ti].defect_region;
            if vr != NONE_U32
                && vr != r
                && arena.regions_cold[vr as usize].parent_blossom == NONE_U32
            {
                let rh = arena.regions_hot[vr as usize];
                if arena.nodes_cold[ti].owner == vr
                    && rh.state() == STATE_PLUS
                    && rh.match_region == NONE_U32
                    && rh.radius_offset == 0
                    && arena.regions_cold[vr as usize].owned_head == to
                    && arena.nodes_cold[ti].vert_next == NONE_U32
                    && e.w_2x < best_w2
                {
                    best_w2 = e.w_2x;
                    best_vr = vr;
                    best_v = to;
                    best_entry = e;
                    best_slot = lo + off;
                }
            }
        }
        if best_vr != NONE_U32 {
            let half_w = i64::from(best_w2 >> 1);
            if can_prematch_released_pair(graph, arena, u, best_v, half_w) {
                let obs = graph.slot_obs(best_entry, best_slot);
                freeze_prematched_pair(arena, r, best_vr, half_w, obs);
            }
        }
    }
}

fn dissolve_top_region(arena: &mut CsrArena, root_r: u32) {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(sub) = arena.dfs_stack.pop() {
        let si = sub as usize;
        let mut v = arena.regions_cold[si].owned_head;
        while v != NONE_U32 {
            let vi = v as usize;
            let next = arena.nodes_cold[vi].vert_next;
            arena.clear_node_ownership(vi);
            v = next;
        }
        arena.regions_cold[si].owned_head = NONE_U32;
        if sub >= arena.num_defects {
            let (start, len) = arena.blossom_span(sub);
            if arena.regions_hot[si].state() != STATE_DEAD {
                let span_len = len as usize;
                arena.dead_blossoms += 1;
                arena.dead_pool_entries += span_len;
                arena.live_pool_entries = arena.live_pool_entries.saturating_sub(span_len);
            }
            arena.regions_hot[si] = RegionHot::new(STATE_DEAD, 0, NONE_TREE);
            {
                let rc = &mut arena.regions_cold[si];
                rc.parent_blossom = NONE_U32;
                rc.uf_top = NONE_U32;
                rc.uf_offset = 0;
                rc.sub_radius_sum = 0;
                rc.match_my_leaf = NONE_U32;
                rc.match_peer_leaf = NONE_U32;
                rc.match_obs = 0;
                rc.tree_parent = NONE_U32;
            }
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        } else {
            arena.released_leaves.push(sub);
        }
    }
}

#[inline]
fn can_prematch_pair_dual_feasible(
    graph: &CsrGraph,
    arena: &CsrArena,
    u: u32,
    v: u32,
    half_w: i64,
    check_u_neighbors: bool,
) -> bool {
    let ui = u as usize;
    let vi = v as usize;
    let min_u = unsafe { *graph.min_inc_w2x.get_unchecked(ui) };
    let min_v = unsafe { *graph.min_inc_w2x.get_unchecked(vi) };
    if half_w > i64::from(min_u) || half_w > i64::from(min_v) {
        return false;
    }
    let w_2x_pair = half_w << 1;
    if check_u_neighbors {
        let lo_u = unsafe { *graph.row_ptr.get_unchecked(ui) } as usize;
        let hi_u = unsafe { *graph.row_ptr.get_unchecked(ui + 1) } as usize;
        for slot in lo_u..hi_u {
            let e = unsafe { *graph.adj.get_unchecked(slot) };
            let to = e.to();
            if to == v {
                if w_2x_pair > i64::from(e.w_2x) {
                    return false;
                }
                continue;
            }
            let rx = unsafe { arena.nodes_hot.get_unchecked(to as usize).top_owner };
            debug_assert_eq!(rx, arena.nodes_cold[to as usize].defect_region);
            if rx != NONE_U32 {
                let rh = unsafe { *arena.regions_hot.get_unchecked(rx as usize) };
                if rh.state() == STATE_FROZEN && half_w + rh.radius_offset > i64::from(e.w_2x) {
                    return false;
                }
            }
        }
    }
    let lo_v = unsafe { *graph.row_ptr.get_unchecked(vi) } as usize;
    let hi_v = unsafe { *graph.row_ptr.get_unchecked(vi + 1) } as usize;
    for slot in lo_v..hi_v {
        let e = unsafe { *graph.adj.get_unchecked(slot) };
        let to = e.to();
        if to == u {
            if w_2x_pair > i64::from(e.w_2x) {
                return false;
            }
            continue;
        }
        let rx = unsafe { arena.nodes_hot.get_unchecked(to as usize).top_owner };
        debug_assert_eq!(rx, arena.nodes_cold[to as usize].defect_region);
        if rx != NONE_U32 {
            let rh = unsafe { *arena.regions_hot.get_unchecked(rx as usize) };
            if rh.state() == STATE_FROZEN && half_w + rh.radius_offset > i64::from(e.w_2x) {
                return false;
            }
        }
    }
    true
}

fn prematch_csr(graph: &CsrGraph, arena: &mut CsrArena) -> (u32, u32) {
    let n_def = arena.num_defects as usize;
    let mut paired = 0u32;
    let mut bnd_paired = 0u32;
    arena.requeue_regions.clear();

    for r in 0..n_def {
        if unsafe { arena.regions_hot.get_unchecked(r).match_region } != NONE_U32 {
            continue;
        }
        let u = unsafe { arena.regions_cold.get_unchecked(r).leaf_node };
        let ui = u as usize;
        let lo = unsafe { *graph.row_ptr.get_unchecked(ui) } as usize;
        let hi = unsafe { *graph.row_ptr.get_unchecked(ui + 1) } as usize;
        let mut def_deg = 0u32;
        let mut best_vr = NONE_U32;
        let mut best_v = 0u32;
        let mut best_w2 = i32::MAX;
        let mut best_entry = AdjEntry {
            to_packed: 0,
            w_2x: 0,
        };
        let mut best_slot = 0usize;

        for slot in lo..hi {
            let e = unsafe { *graph.adj.get_unchecked(slot) };
            let to = e.to();
            let vr = unsafe { arena.nodes_hot.get_unchecked(to as usize).top_owner };
            debug_assert_eq!(vr, arena.nodes_cold[to as usize].defect_region);
            if vr != NONE_U32 {
                def_deg += 1;
                if unsafe { arena.regions_hot.get_unchecked(vr as usize).match_region } == NONE_U32
                    && e.w_2x < best_w2
                {
                    best_w2 = e.w_2x;
                    best_vr = vr;
                    best_v = to;
                    best_entry = e;
                    best_slot = slot;
                }
            }
        }

        if def_deg == 0 {
            let bw2 = unsafe { *graph.bnd_weight_2x.get_unchecked(ui) };
            if bw2 != NO_BOUNDARY_W2X && bw2 == unsafe { *graph.min_inc_w2x.get_unchecked(ui) } {
                let rh = &mut arena.regions_hot[r];
                rh.set_state(STATE_FROZEN);
                rh.radius_offset = i64::from(bw2);
                rh.match_region = BOUNDARY_SENTINEL;
                rh.set_tree_id(NONE_TREE);
                let rc = &mut arena.regions_cold[r];
                rc.match_my_leaf = r as u32;
                rc.match_peer_leaf = NONE_U32;
                rc.match_obs = graph.bnd_obs[ui];
                bnd_paired += 1;
            }
        } else if def_deg == 1 {
            if best_vr != NONE_U32 {
                let half_w = i64::from(best_w2 >> 1);
                if can_prematch_pair_dual_feasible(graph, arena, u, best_v, half_w, false) {
                    let obs = graph.slot_obs(best_entry, best_slot);
                    freeze_prematched_pair(arena, r as u32, best_vr, half_w, obs);
                    paired += 1;
                }
            }
        } else if best_vr != NONE_U32 {
            arena.requeue_regions.push(r as u32);
        }
    }

    let n_pass2 = arena.requeue_regions.len();
    for idx in 0..n_pass2 {
        let r = unsafe { *arena.requeue_regions.get_unchecked(idx) } as usize;
        if unsafe { arena.regions_hot.get_unchecked(r).match_region } != NONE_U32 {
            continue;
        }
        let u = unsafe { arena.regions_cold.get_unchecked(r).leaf_node };
        let ui = u as usize;
        let lo = unsafe { *graph.row_ptr.get_unchecked(ui) } as usize;
        let hi = unsafe { *graph.row_ptr.get_unchecked(ui + 1) } as usize;
        let mut u_max_half = i64::from(unsafe { *graph.min_inc_w2x.get_unchecked(ui) });
        for slot in lo..hi {
            let e = unsafe { *graph.adj.get_unchecked(slot) };
            let to = e.to();
            let rx = unsafe { arena.nodes_hot.get_unchecked(to as usize).top_owner };
            debug_assert_eq!(rx, arena.nodes_cold[to as usize].defect_region);
            if rx != NONE_U32 {
                let rh = unsafe { *arena.regions_hot.get_unchecked(rx as usize) };
                if rh.state() == STATE_FROZEN {
                    let cap = i64::from(e.w_2x) - rh.radius_offset;
                    if cap < u_max_half {
                        u_max_half = cap;
                    }
                }
            }
        }
        if u_max_half < 0 {
            continue;
        }
        for slot in lo..hi {
            let e = unsafe { *graph.adj.get_unchecked(slot) };
            let to = e.to();
            let vr = unsafe { arena.nodes_hot.get_unchecked(to as usize).top_owner };
            debug_assert_eq!(vr, arena.nodes_cold[to as usize].defect_region);
            if vr != NONE_U32
                && unsafe { arena.regions_hot.get_unchecked(vr as usize).match_region } == NONE_U32
            {
                let half_w = i64::from(e.w_2x >> 1);
                if half_w > u_max_half {
                    if graph.is_row_sorted(ui) {
                        break;
                    }
                    continue;
                }
                if can_prematch_pair_dual_feasible(graph, arena, u, to, half_w, false) {
                    let obs = graph.slot_obs(e, slot);
                    freeze_prematched_pair(arena, r as u32, vr, half_w, obs);
                    paired += 1;
                    break;
                }
            }
        }
    }
    arena.requeue_regions.clear();

    (paired, bnd_paired)
}

#[inline]
fn freeze_prematched_pair(arena: &mut CsrArena, r1: u32, r2: u32, half_w: i64, obs: u64) {
    let i1 = r1 as usize;
    let i2 = r2 as usize;
    arena.regions_hot[i1] = RegionHot {
        radius_offset: half_w,
        match_region: r2,
        tree_and_state: ((STATE_FROZEN as u32) << STATE_SHIFT) | NONE_TREE,
    };
    arena.regions_hot[i2] = RegionHot {
        radius_offset: half_w,
        match_region: r1,
        tree_and_state: ((STATE_FROZEN as u32) << STATE_SHIFT) | NONE_TREE,
    };
    {
        let rc1 = &mut arena.regions_cold[i1];
        rc1.match_my_leaf = r1;
        rc1.match_peer_leaf = r2;
        rc1.match_obs = obs;
    }
    {
        let rc2 = &mut arena.regions_cold[i2];
        rc2.match_my_leaf = r2;
        rc2.match_peer_leaf = r1;
        rc2.match_obs = obs;
    }
}

fn run_blossom_loop(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    mut unmatched_trees: u32,
    stats: &mut CsrSolveStats,
) -> Result<(), WarpError> {
    while unmatched_trees > 0 {
        let Some((t_u64, is_shrink, payload)) = arena.event_queue.pop_min() else {
            return Err(WarpError::InfeasibleMatching);
        };
        if t_u64 > i64::MAX as u64 {
            return Err(WarpError::WeightOverflow);
        }
        let time = t_u64 as i64;
        if is_shrink {
            handle_shrink_event(graph, arena, payload, time, stats)?;
        } else {
            handle_edge_event(graph, arena, payload, time, &mut unmatched_trees, stats)?;
        }
    }
    for &rh in &arena.regions_hot {
        if rh.state() != STATE_DEAD
            && (rh.radius_offset < 0 || rh.radius_offset > i64::from(i32::MAX))
        {
            return Err(WarpError::WeightOverflow);
        }
    }
    Ok(())
}

#[inline]
fn schedule_outgoing_vertex(graph: &CsrGraph, arena: &mut CsrArena, u: u32, time: i64) {
    let ui = u as usize;
    let (ru, fe_u) = arena.resolve_vertex(u);
    debug_assert!(ru != NONE_U32 && arena.regions_hot[ru as usize].state() == STATE_PLUS);
    let ru_rad = unsafe { arena.regions_hot.get_unchecked(ru as usize).radius_offset };
    let ex_u = i64::from(fe_u) + ru_rad + time;

    let lo = unsafe { *graph.row_ptr.get_unchecked(ui) } as usize;
    let hi = unsafe { *graph.row_ptr.get_unchecked(ui + 1) } as usize;
    let bw_2x = unsafe { *graph.bnd_weight_2x.get_unchecked(ui) };
    let sorted = graph.is_row_sorted(ui);
    let mut cursor_set = false;
    let mut next_slot = if sorted { hi as u32 } else { NONE_U32 };

    for slot in lo..hi {
        let e = unsafe { *graph.adj.get_unchecked(slot) };
        let v = e.to();
        let (rv, fe_v) = arena.resolve_vertex(v);
        if rv == ru {
            continue;
        }
        if rv == NONE_U32 {
            if e.w_2x <= bw_2x {
                if sorted {
                    if !cursor_set {
                        let dt = i64::from(e.w_2x) - ex_u;
                        debug_assert!(dt >= 0);
                        arena
                            .event_queue
                            .push_edge((time + dt) as u64, pack_edge_event(u, slot as u32));
                        next_slot = (slot + 1) as u32;
                        cursor_set = true;
                    }
                } else {
                    let dt = i64::from(e.w_2x) - ex_u;
                    debug_assert!(dt >= 0);
                    arena
                        .event_queue
                        .push_edge((time + dt) as u64, pack_edge_event(u, slot as u32));
                }
            }
        } else {
            let rv_rh = unsafe { *arena.regions_hot.get_unchecked(rv as usize) };
            let sv = rv_rh.state();
            if sv == STATE_FROZEN {
                let ex_v = i64::from(fe_v) + rv_rh.radius_offset;
                let dt = i64::from(e.w_2x) - ex_u - ex_v;
                debug_assert!(dt >= 0);
                arena
                    .event_queue
                    .push_edge((time + dt) as u64, pack_edge_event(u, slot as u32));
            } else if sv == STATE_PLUS {
                let ex_v = i64::from(fe_v) + rv_rh.radius_offset + time;
                let slack = i64::from(e.w_2x) - ex_u - ex_v;
                debug_assert!(slack >= 0 && (slack & 1) == 0);
                arena
                    .event_queue
                    .push_edge((time + (slack >> 1)) as u64, pack_edge_event(u, slot as u32));
            }
        }
    }

    unsafe {
        arena.nodes_cold.get_unchecked_mut(ui).next_adj_slot = next_slot;
    }

    if bw_2x != NO_BOUNDARY_W2X {
        let dt = i64::from(bw_2x) - ex_u;
        debug_assert!(dt >= 0);
        arena
            .event_queue
            .push_edge((time + dt) as u64, pack_edge_event(u, BOUNDARY_SLOT));
    }
}

#[inline]
fn advance_vertex_cursor(graph: &CsrGraph, arena: &mut CsrArena, u: u32, ex_u: i64, time: i64) {
    let ui = u as usize;
    let cur = unsafe { arena.nodes_cold.get_unchecked(ui).next_adj_slot } as usize;
    let hi = unsafe { *graph.row_ptr.get_unchecked(ui + 1) } as usize;
    if cur >= hi {
        return;
    }
    let bw_2x = unsafe { *graph.bnd_weight_2x.get_unchecked(ui) };
    let mut s = cur;
    while s < hi {
        let e = unsafe { *graph.adj.get_unchecked(s) };
        if e.w_2x > bw_2x {
            break;
        }
        let v = e.to();
        if unsafe { arena.nodes_hot.get_unchecked(v as usize).top_owner } == NONE_U32 {
            let dt = i64::from(e.w_2x) - ex_u;
            debug_assert!(dt >= 0);
            arena
                .event_queue
                .push_edge((time + dt) as u64, pack_edge_event(u, s as u32));
            unsafe {
                arena.nodes_cold.get_unchecked_mut(ui).next_adj_slot = (s + 1) as u32;
            }
            return;
        }
        s += 1;
    }
    unsafe {
        arena.nodes_cold.get_unchecked_mut(ui).next_adj_slot = hi as u32;
    }
}

fn schedule_region_as_plus(graph: &CsrGraph, arena: &mut CsrArena, root_r: u32, time: i64) {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.regions_cold[r as usize].owned_head;
        while v != NONE_U32 {
            schedule_outgoing_vertex(graph, arena, v, time);
            v = arena.nodes_cold[v as usize].vert_next;
        }
        if r >= arena.num_defects {
            let (start, len) = arena.blossom_span(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
}

fn notify_plus_neighbors_of_frozen_region(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    root_r: u32,
    time: i64,
) {
    let root_rad = arena.regions_hot[root_r as usize].radius_offset;
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.regions_cold[r as usize].owned_head;
        while v != NONE_U32 {
            let vi = v as usize;
            let (_rv, fe_v) = arena.resolve_vertex(v);
            let ex_v = i64::from(fe_v) + root_rad;
            let lo = unsafe { *graph.row_ptr.get_unchecked(vi) } as usize;
            let hi = unsafe { *graph.row_ptr.get_unchecked(vi + 1) } as usize;
            for slot in lo..hi {
                let e = unsafe { *graph.adj.get_unchecked(slot) };
                let u = e.to();
                let (ru, fe_u) = arena.resolve_vertex(u);
                if ru != NONE_U32 {
                    let ru_rh = unsafe { *arena.regions_hot.get_unchecked(ru as usize) };
                    if ru_rh.state() == STATE_PLUS {
                        let ex_u = i64::from(fe_u) + ru_rh.radius_offset + time;
                        let dt = i64::from(e.w_2x) - ex_u - ex_v;
                        debug_assert!(dt >= 0);
                        let rev_slot = unsafe { *graph.adj_rev_slot.get_unchecked(slot) };
                        arena
                            .event_queue
                            .push_edge((time + dt) as u64, pack_edge_event(u, rev_slot));
                    }
                }
            }
            v = arena.nodes_cold[vi].vert_next;
        }
        if r >= arena.num_defects {
            let (start, len) = arena.blossom_span(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
}

#[inline]
fn schedule_shrink_event(arena: &mut CsrArena, r: u32, time: i64) {
    let ri = r as usize;
    debug_assert_eq!(arena.regions_hot[ri].state(), STATE_MINUS);
    let rc = arena.regions_cold[ri];
    let head = rc.owned_head;
    let cur_r = arena.current_radius(r, time);
    let dt = if head != NONE_U32 && head != rc.leaf_node {
        i64::from(arena.nodes_cold[head as usize].base_excess) + cur_r
    } else {
        cur_r
    };
    debug_assert!(dt >= 0);
    let gen = rc.shrink_gen;
    arena
        .event_queue
        .push_shrink((time + dt) as u64, pack_shrink_event(r, gen));
}

fn handle_shrink_event(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    packed: u64,
    time: i64,
    stats: &mut CsrSolveStats,
) -> Result<(), WarpError> {
    let (r, gen) = unpack_shrink_event(packed);
    let ri = r as usize;
    let rc = arena.regions_cold[ri];
    if rc.shrink_gen != gen
        || arena.regions_hot[ri].state() != STATE_MINUS
        || rc.parent_blossom != NONE_U32
    {
        return Ok(());
    }

    let head = rc.owned_head;
    if head != NONE_U32 && head != rc.leaf_node {
        let hi = head as usize;
        debug_assert_eq!(
            i64::from(arena.nodes_cold[hi].base_excess) + arena.current_radius(r, time),
            0
        );
        arena.regions_cold[ri].owned_head = arena.nodes_cold[hi].vert_next;
        arena.clear_node_ownership(hi);

        let lo = unsafe { *graph.row_ptr.get_unchecked(hi) } as usize;
        let hi_s = unsafe { *graph.row_ptr.get_unchecked(hi + 1) } as usize;
        for slot in lo..hi_s {
            let e = unsafe { *graph.adj.get_unchecked(slot) };
            let u = e.to();
            let (ru, fe_u) = arena.resolve_vertex(u);
            if ru != NONE_U32 {
                let ru_rh = unsafe { *arena.regions_hot.get_unchecked(ru as usize) };
                if ru_rh.state() == STATE_PLUS {
                    let ex_u = i64::from(fe_u) + ru_rh.radius_offset + time;
                    let dt = i64::from(e.w_2x) - ex_u;
                    debug_assert!(dt >= 0);
                    let rev_slot = unsafe { *graph.adj_rev_slot.get_unchecked(slot) };
                    arena
                        .event_queue
                        .push_edge((time + dt) as u64, pack_edge_event(u, rev_slot));
                }
            }
        }

        let rc_mut = &mut arena.regions_cold[ri];
        rc_mut.shrink_gen = (rc_mut.shrink_gen.wrapping_add(1)) & GEN_MASK;
        schedule_shrink_event(arena, r, time);
        return Ok(());
    }

    debug_assert_eq!(arena.current_radius(r, time), 0);
    if r >= arena.num_defects {
        expand_blossom(graph, arena, r, time)?;
        stats.blossoms_expanded += 1;
    } else {
        let u_reg = arena.regions_hot[ri].match_region;
        let w_reg = arena.tree_parent_top(r);
        let leaf_u = rc.match_peer_leaf;
        let leaf_w = rc.parent_peer_leaf;
        let closing_obs = rc.match_obs ^ rc.parent_obs;
        shrink_blossom(graph, arena, u_reg, w_reg, leaf_u, leaf_w, closing_obs, time)?;
        stats.blossoms_created += 1;
    }
    Ok(())
}

fn handle_edge_event(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    packed: u64,
    time: i64,
    unmatched_trees: &mut u32,
    stats: &mut CsrSolveStats,
) -> Result<(), WarpError> {
    let (u, slot) = unpack_edge_event(packed);
    let ui = u as usize;
    let (ru, fe_u) = arena.resolve_vertex(u);
    if ru == NONE_U32 {
        return Ok(());
    }
    let ru_rh = unsafe { *arena.regions_hot.get_unchecked(ru as usize) };
    if ru_rh.state() != STATE_PLUS {
        return Ok(());
    }

    let ex_u = i64::from(fe_u) + ru_rh.radius_offset + time;

    if slot == BOUNDARY_SLOT {
        let bw_2x = unsafe { *graph.bnd_weight_2x.get_unchecked(ui) };
        if bw_2x == NO_BOUNDARY_W2X {
            return Ok(());
        }
        let bw_2x_i64 = i64::from(bw_2x);
        if ex_u < bw_2x_i64 {
            arena
                .event_queue
                .push_edge((time + (bw_2x_i64 - ex_u)) as u64, packed);
            return Ok(());
        }
        debug_assert_eq!(ex_u, bw_2x_i64);
        let u_cold = unsafe { *arena.nodes_cold.get_unchecked(ui) };
        let leaf_u = u_cold.source_leaf;
        let obs = u_cold.pred_obs ^ unsafe { *graph.bnd_obs.get_unchecked(ui) };
        *unmatched_trees -= 1;
        augment_to_boundary(graph, arena, ru, leaf_u, obs, time, *unmatched_trees > 0);
        stats.augmentations += 1;
        return Ok(());
    }

    let e = unsafe { *graph.adj.get_unchecked(slot as usize) };
    let v = e.to();
    let vi = v as usize;
    let (rv, fe_v) = arena.resolve_vertex(v);
    let is_cursor_slot = unsafe { arena.nodes_cold.get_unchecked(ui).next_adj_slot } == slot + 1;
    if rv == ru {
        if is_cursor_slot {
            advance_vertex_cursor(graph, arena, u, ex_u, time);
        }
        return Ok(());
    }

    let w_2x = i64::from(e.w_2x);
    if rv == NONE_U32 {
        if ex_u < w_2x {
            arena
                .event_queue
                .push_edge((time + (w_2x - ex_u)) as u64, packed);
            return Ok(());
        }
        debug_assert_eq!(ex_u, w_2x);
        let cur_r = ru_rh.radius_offset + time;
        if cur_r > i64::from(i32::MAX) {
            return Err(WarpError::WeightOverflow);
        }
        let obs = graph.slot_obs(e, slot as usize);
        let u_cold = unsafe { *arena.nodes_cold.get_unchecked(ui) };
        let neg_cur_r = -(cur_r as i32);
        unsafe {
            *arena.nodes_hot.get_unchecked_mut(vi) = NodeHot {
                top_owner: ru,
                frozen_excess: neg_cur_r,
            };
            let vc = arena.nodes_cold.get_unchecked_mut(vi);
            vc.owner = ru;
            vc.base_excess = neg_cur_r;
            vc.source_leaf = u_cold.source_leaf;
            vc.pred_obs = u_cold.pred_obs ^ obs;
            vc.vert_next = arena.regions_cold[ru as usize].owned_head;
            vc.next_adj_slot = NONE_U32;
        }
        arena.regions_cold[ru as usize].owned_head = v;
        schedule_outgoing_vertex(graph, arena, v, time);
        if is_cursor_slot {
            advance_vertex_cursor(graph, arena, u, ex_u, time);
        }
        return Ok(());
    }

    let rv_rh = unsafe { *arena.regions_hot.get_unchecked(rv as usize) };
    let sv = rv_rh.state();
    if sv == STATE_MINUS {
        if is_cursor_slot {
            advance_vertex_cursor(graph, arena, u, ex_u, time);
        }
        return Ok(());
    }

    let ex_v = if sv == STATE_FROZEN {
        i64::from(fe_v) + rv_rh.radius_offset
    } else {
        i64::from(fe_v) + rv_rh.radius_offset + time
    };
    let slack = w_2x - ex_u - ex_v;
    if slack > 0 {
        if sv == STATE_FROZEN {
            arena.event_queue.push_edge((time + slack) as u64, packed);
        } else {
            debug_assert_eq!(slack & 1, 0);
            arena
                .event_queue
                .push_edge((time + (slack >> 1)) as u64, packed);
        }
        return Ok(());
    }
    debug_assert_eq!(slack, 0);

    let u_cold = unsafe { *arena.nodes_cold.get_unchecked(ui) };
    let v_cold = unsafe { *arena.nodes_cold.get_unchecked(vi) };
    let leaf_u = u_cold.source_leaf;
    let leaf_v = v_cold.source_leaf;
    let obs = graph.slot_obs(e, slot as usize);
    let bridge_obs = u_cold.pred_obs ^ obs ^ v_cold.pred_obs;

    if sv == STATE_FROZEN {
        if rv_rh.match_region == BOUNDARY_SENTINEL {
            *unmatched_trees -= 1;
            augment_into_boundary_matched(
                graph,
                arena,
                ru,
                leaf_u,
                rv,
                leaf_v,
                bridge_obs,
                time,
                *unmatched_trees > 0,
            );
            stats.augmentations += 1;
        } else {
            grow_tree(graph, arena, ru, leaf_u, rv, leaf_v, bridge_obs, time);
            if is_cursor_slot {
                advance_vertex_cursor(graph, arena, u, ex_u, time);
            }
        }
    } else {
        let tid_u = ru_rh.tree_id();
        let tid_v = rv_rh.tree_id();
        if tid_u != tid_v {
            *unmatched_trees -= 2;
            augment_two_trees(
                graph,
                arena,
                ru,
                leaf_u,
                rv,
                leaf_v,
                bridge_obs,
                time,
                *unmatched_trees > 0,
            );
            stats.augmentations += 1;
        } else {
            shrink_blossom(graph, arena, ru, rv, leaf_u, leaf_v, bridge_obs, time)?;
            stats.blossoms_created += 1;
            if is_cursor_slot {
                advance_vertex_cursor(graph, arena, u, ex_u, time);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grow_tree(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    plus_r: u32,
    plus_leaf: u32,
    frozen_r: u32,
    frozen_leaf: u32,
    bridge_obs: u64,
    time: i64,
) {
    let tid = arena.regions_hot[plus_r as usize].tree_id();
    let fi = frozen_r as usize;
    let mate_r = arena.regions_hot[fi].match_region;
    debug_assert!(mate_r != NONE_U32 && mate_r != BOUNDARY_SENTINEL);
    let mi = mate_r as usize;

    arena.regions_hot[fi].set_tree_id(tid);
    {
        let rc = &mut arena.regions_cold[fi];
        rc.tree_parent = plus_r;
        rc.parent_my_leaf = frozen_leaf;
        rc.parent_peer_leaf = plus_leaf;
        rc.parent_obs = bridge_obs;
    }
    arena.set_region_state(frozen_r, STATE_MINUS, time);
    arena.add_to_tree_list(tid, frozen_r);
    schedule_shrink_event(arena, frozen_r, time);

    arena.regions_hot[mi].set_tree_id(tid);
    {
        let rc = &mut arena.regions_cold[mi];
        rc.tree_parent = frozen_r;
        rc.parent_my_leaf = rc.match_my_leaf;
        rc.parent_peer_leaf = rc.match_peer_leaf;
        rc.parent_obs = rc.match_obs;
    }
    arena.set_region_state(mate_r, STATE_PLUS, time);
    arena.add_to_tree_list(tid, mate_r);
    schedule_region_as_plus(graph, arena, mate_r, time);
}

fn rebase_blossom(arena: &mut CsrArena, root_b: u32, root_leaf: u32) {
    arena.rebase_stack.clear();
    arena.rebase_stack.push((root_b, root_leaf));

    while let Some((b, new_base_leaf)) = arena.rebase_stack.pop() {
        if b < arena.num_defects {
            continue;
        }
        let target_child = arena.direct_child_containing(b, new_base_leaf);
        let (start, len) = arena.blossom_span(b);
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
            arena.blossom_edges_obs_pool[s..s + l].rotate_left(j);
            let mut i = 1usize;
            while i < l {
                let c1 = arena.blossom_children_pool[s + i];
                let c2 = arena.blossom_children_pool[s + i + 1];
                let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
                if c1 >= arena.num_defects {
                    arena.rebase_stack.push((c1, u_leaf));
                }
                if c2 >= arena.num_defects {
                    arena.rebase_stack.push((c2, v_leaf));
                }
                i += 2;
            }
        }
        let base_c = arena.blossom_children_pool[s];
        if base_c >= arena.num_defects {
            arena.rebase_stack.push((base_c, new_base_leaf));
        }
    }
}

fn augment_tree_path(
    arena: &mut CsrArena,
    start_plus: u32,
    init_mate: u32,
    init_my_leaf: u32,
    init_peer_leaf: u32,
    init_obs: u64,
) {
    let mut cur = start_plus;
    let mut new_mate = init_mate;
    let mut my_leaf = init_my_leaf;
    let mut peer_leaf = init_peer_leaf;
    let mut obs = init_obs;

    loop {
        let ci = cur as usize;
        let old_mate = arena.regions_hot[ci].match_region;
        arena.regions_hot[ci].match_region = new_mate;
        {
            let rc = &mut arena.regions_cold[ci];
            rc.match_my_leaf = my_leaf;
            rc.match_peer_leaf = peer_leaf;
            rc.match_obs = obs;
        }
        rebase_blossom(arena, cur, my_leaf);

        if old_mate == NONE_U32 {
            break;
        }
        let oi = old_mate as usize;
        let next_plus = arena.tree_parent_top(old_mate);
        let (om_leaf, np_leaf, om_obs) = {
            let rc = &mut arena.regions_cold[oi];
            let om_leaf = rc.parent_my_leaf;
            let np_leaf = rc.parent_peer_leaf;
            let om_obs = rc.parent_obs;
            rc.match_my_leaf = om_leaf;
            rc.match_peer_leaf = np_leaf;
            rc.match_obs = om_obs;
            (om_leaf, np_leaf, om_obs)
        };
        arena.regions_hot[oi].match_region = next_plus;
        rebase_blossom(arena, old_mate, om_leaf);

        new_mate = old_mate;
        my_leaf = np_leaf;
        peer_leaf = om_leaf;
        obs = om_obs;
        cur = next_plus;
    }
}

fn freeze_tree_regions(arena: &mut CsrArena, tid: u32, time: i64, collect_requeue: bool) {
    let ti = tid as usize;
    let mut cur = arena.tree_head[ti];
    arena.tree_head[ti] = NONE_U32;

    while cur != NONE_U32 {
        let ci = cur as usize;
        let (next, pb) = {
            let rc = &mut arena.regions_cold[ci];
            let next = rc.tree_next;
            rc.tree_next = NONE_U32;
            rc.in_tree_list = NONE_U32;
            rc.tree_parent = NONE_U32;
            (next, rc.parent_blossom)
        };
        arena.regions_hot[ci].set_tree_id(NONE_TREE);
        if pb == NONE_U32 && arena.regions_hot[ci].state() != STATE_DEAD {
            arena.set_region_state(cur, STATE_FROZEN, time);
            if collect_requeue {
                arena.requeue_regions.push(cur);
            }
        }
        cur = next;
    }
}

fn notify_requeued_frozen(graph: &CsrGraph, arena: &mut CsrArena, time: i64) {
    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let r = arena.requeue_regions[idx];
        notify_plus_neighbors_of_frozen_region(graph, arena, r, time);
    }
}

#[allow(clippy::too_many_arguments)]
fn augment_two_trees(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    r1: u32,
    leaf1: u32,
    r2: u32,
    leaf2: u32,
    bridge_obs: u64,
    time: i64,
    has_remaining_trees: bool,
) {
    let tid1 = arena.regions_hot[r1 as usize].tree_id();
    let tid2 = arena.regions_hot[r2 as usize].tree_id();
    augment_tree_path(arena, r1, r2, leaf1, leaf2, bridge_obs);
    augment_tree_path(arena, r2, r1, leaf2, leaf1, bridge_obs);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, tid1, time, has_remaining_trees);
    freeze_tree_regions(arena, tid2, time, has_remaining_trees);
    if has_remaining_trees {
        notify_requeued_frozen(graph, arena, time);
    }
}

fn augment_to_boundary(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    r1: u32,
    leaf1: u32,
    obs: u64,
    time: i64,
    has_remaining_trees: bool,
) {
    let tid1 = arena.regions_hot[r1 as usize].tree_id();
    augment_tree_path(arena, r1, BOUNDARY_SENTINEL, leaf1, NONE_U32, obs);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, tid1, time, has_remaining_trees);
    if has_remaining_trees {
        notify_requeued_frozen(graph, arena, time);
    }
}

#[allow(clippy::too_many_arguments)]
fn augment_into_boundary_matched(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    r1: u32,
    leaf1: u32,
    rv: u32,
    leaf_v: u32,
    bridge_obs: u64,
    time: i64,
    has_remaining_trees: bool,
) {
    let tid1 = arena.regions_hot[r1 as usize].tree_id();
    let vi = rv as usize;
    arena.regions_hot[vi].match_region = r1;
    {
        let rc = &mut arena.regions_cold[vi];
        rc.match_my_leaf = leaf_v;
        rc.match_peer_leaf = leaf1;
        rc.match_obs = bridge_obs;
    }
    rebase_blossom(arena, rv, leaf_v);
    augment_tree_path(arena, r1, rv, leaf1, leaf_v, bridge_obs);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, tid1, time, has_remaining_trees);
    if has_remaining_trees {
        notify_requeued_frozen(graph, arena, time);
    }
}

#[allow(clippy::too_many_arguments)]
fn shrink_blossom(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    r1: u32,
    r2: u32,
    leaf1: u32,
    leaf2: u32,
    closing_obs: u64,
    time: i64,
) -> Result<(), WarpError> {
    let tid = arena.regions_hot[r1 as usize].tree_id();
    debug_assert_eq!(tid, arena.regions_hot[r2 as usize].tree_id());

    let (epoch_a, epoch_b) = arena.next_lca_epoch_pair();
    let mut cur_a = r1;
    let mut cur_b = r2;
    let lca = loop {
        if cur_a != NONE_U32 {
            let ai = cur_a as usize;
            if arena.regions_cold[ai].lca_stamp == epoch_b {
                break cur_a;
            }
            arena.regions_cold[ai].lca_stamp = epoch_a;
            cur_a = arena.tree_parent_top(cur_a);
        }
        if cur_b != NONE_U32 {
            let bi = cur_b as usize;
            if arena.regions_cold[bi].lca_stamp == epoch_a {
                break cur_b;
            }
            arena.regions_cold[bi].lca_stamp = epoch_b;
            cur_b = arena.tree_parent_top(cur_b);
        }
        debug_assert!(cur_a != NONE_U32 || cur_b != NONE_U32);
    };

    arena.path_a.clear();
    let mut cur = r1;
    while cur != lca {
        arena.path_a.push(cur);
        cur = arena.tree_parent_top(cur);
    }
    arena.path_a.push(lca);
    arena.path_a.reverse();

    arena.path_b.clear();
    let mut cur = r2;
    while cur != lca {
        arena.path_b.push(cur);
        cur = arena.tree_parent_top(cur);
    }

    arena.new_children.clear();
    arena.new_edges.clear();
    arena.new_edges_obs.clear();
    let pa_len = arena.path_a.len();
    for i in 0..pa_len {
        let c = arena.path_a[i];
        arena.new_children.push(c);
        if i + 1 < pa_len {
            let next_rc = arena.regions_cold[arena.path_a[i + 1] as usize];
            arena
                .new_edges
                .push((next_rc.parent_peer_leaf, next_rc.parent_my_leaf));
            arena.new_edges_obs.push(next_rc.parent_obs);
        } else {
            arena.new_edges.push((leaf1, leaf2));
            arena.new_edges_obs.push(closing_obs);
        }
    }
    let pb_len = arena.path_b.len();
    for i in 0..pb_len {
        let c = arena.path_b[i];
        let rc = arena.regions_cold[c as usize];
        arena.new_children.push(c);
        arena
            .new_edges
            .push((rc.parent_my_leaf, rc.parent_peer_leaf));
        arena.new_edges_obs.push(rc.parent_obs);
    }

    let cycle_len = arena.new_children.len();
    debug_assert!(cycle_len >= 3 && (cycle_len & 1) == 1);

    let mut max_sub = 0i64;
    for i in 0..cycle_len {
        let c = arena.new_children[i];
        let ci = c as usize;
        let r_c = arena.current_radius(c, time);
        let sub_c = i64::from(arena.regions_cold[ci].sub_radius_sum) + r_c;
        if sub_c < 0 || sub_c > i64::from(i32::MAX) {
            return Err(WarpError::WeightOverflow);
        }
        if sub_c > max_sub {
            max_sub = sub_c;
        }
    }

    let b = arena.push_region(NONE_U32, STATE_PLUS, -time, NONE_U32, tid);
    let bi = b as usize;

    let pool_start = arena.blossom_children_pool.len() as u32;
    ensure_bounded_push_cap(&mut arena.blossom_children_pool, cycle_len);
    ensure_bounded_push_cap(&mut arena.blossom_edges_pool, cycle_len);
    ensure_bounded_push_cap(&mut arena.blossom_edges_obs_pool, cycle_len);
    for i in 0..cycle_len {
        arena.blossom_children_pool.push(arena.new_children[i]);
        arena.blossom_edges_pool.push(arena.new_edges[i]);
        arena.blossom_edges_obs_pool.push(arena.new_edges_obs[i]);
    }
    arena.live_pool_entries += cycle_len;

    let li = lca as usize;
    let lca_parent = arena.tree_parent_top(lca);
    let lca_rc = arena.regions_cold[li];
    arena.set_blossom_span(b, (pool_start, cycle_len as u32));
    {
        let b_rc = &mut arena.regions_cold[bi];
        b_rc.sub_radius_sum = max_sub as i32;
        b_rc.tree_parent = lca_parent;
        b_rc.parent_my_leaf = lca_rc.parent_my_leaf;
        b_rc.parent_peer_leaf = lca_rc.parent_peer_leaf;
        b_rc.parent_obs = lca_rc.parent_obs;
        b_rc.match_my_leaf = lca_rc.match_my_leaf;
        b_rc.match_peer_leaf = lca_rc.match_peer_leaf;
        b_rc.match_obs = lca_rc.match_obs;
    }
    let b_match = arena.regions_hot[li].match_region;
    arena.regions_hot[bi].match_region = b_match;
    if b_match != NONE_U32 && b_match != BOUNDARY_SENTINEL {
        arena.regions_hot[b_match as usize].match_region = b;
    }
    arena.add_to_tree_list(tid, b);

    arena.requeue_regions.clear();
    let s = pool_start as usize;
    for i in 0..cycle_len {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        if c < arena.num_defects && arena.leaf_blossom_touched[ci] == 0 {
            arena.leaf_blossom_touched[ci] = 1;
            arena.blossom_touched_leaves.push(c);
        }
        if arena.regions_hot[ci].state() == STATE_MINUS {
            arena.requeue_regions.push(c);
        }
        let r_c = arena.current_radius(c, time);
        arena.set_region_state(c, STATE_ABSORBED, time);
        let c_rc = &mut arena.regions_cold[ci];
        c_rc.parent_blossom = b;
        c_rc.uf_top = b;
        c_rc.uf_offset = r_c as i32;
    }

    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let c = arena.requeue_regions[idx];
        schedule_region_as_plus(graph, arena, c, time);
    }
    Ok(())
}

fn expand_blossom(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    b: u32,
    time: i64,
) -> Result<(), WarpError> {
    let bi = b as usize;
    let tid = arena.regions_hot[bi].tree_id();
    let par = arena.tree_parent_top(b);
    let b_rc = arena.regions_cold[bi];
    let par_my_leaf = b_rc.parent_my_leaf;
    let par_peer_leaf = b_rc.parent_peer_leaf;
    let par_obs = b_rc.parent_obs;
    let mate = arena.regions_hot[bi].match_region;
    let mate_my_leaf = b_rc.match_my_leaf;
    let mate_peer_leaf = b_rc.match_peer_leaf;
    let mate_obs = b_rc.match_obs;

    let (start, len) = arena.blossom_span(b);
    if arena.regions_hot[bi].state() != STATE_DEAD {
        let span_len = len as usize;
        arena.dead_blossoms += 1;
        arena.dead_pool_entries += span_len;
        arena.live_pool_entries = arena.live_pool_entries.saturating_sub(span_len);
    }
    arena.set_region_state(b, STATE_DEAD, time);

    let s = start as usize;
    let m = len as usize;

    for i in 0..m {
        let c = arena.blossom_children_pool[s + i];
        let c_rc = &mut arena.regions_cold[c as usize];
        c_rc.parent_blossom = NONE_U32;
        c_rc.uf_top = NONE_U32;
        c_rc.uf_offset = 0;
    }

    let mut entry_c = par_my_leaf;
    while arena.regions_cold[entry_c as usize].parent_blossom != NONE_U32 {
        entry_c = arena.regions_cold[entry_c as usize].parent_blossom;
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
    arena.regions_cold[mi].tree_parent = c0;
    arena.regions_hot[mi].match_region = c0;

    arena.requeue_plus.clear();
    arena.requeue_frozen.clear();

    if j == 0 {
        let c0i = c0 as usize;
        arena.regions_hot[c0i].set_tree_id(tid);
        arena.regions_hot[c0i].match_region = mate;
        {
            let rc = &mut arena.regions_cold[c0i];
            rc.tree_parent = par;
            rc.parent_my_leaf = par_my_leaf;
            rc.parent_peer_leaf = par_peer_leaf;
            rc.parent_obs = par_obs;
            rc.match_my_leaf = mate_my_leaf;
            rc.match_peer_leaf = mate_peer_leaf;
            rc.match_obs = mate_obs;
        }
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, c0, time);

        let mut i = 1usize;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            let e_obs = arena.blossom_edges_obs_pool[s + i];
            freeze_expanded_pair(arena, c1, c2, u_leaf, v_leaf, e_obs, time);
            arena.requeue_frozen.push(c1);
            arena.requeue_frozen.push(c2);
            i += 2;
        }
    } else if (j & 1) == 0 {
        let mut k = j;
        while k >= 2 {
            let minus_c = arena.blossom_children_pool[s + k];
            let plus_c = arena.blossom_children_pool[s + k - 1];
            let (p_leaf, m_leaf) = arena.blossom_edges_pool[s + k - 1];
            let pm_obs = arena.blossom_edges_obs_pool[s + k - 1];

            let mci = minus_c as usize;
            let pci = plus_c as usize;

            arena.regions_hot[mci].set_tree_id(tid);
            arena.regions_hot[mci].match_region = plus_c;
            {
                let rc = &mut arena.regions_cold[mci];
                if k == j {
                    rc.tree_parent = par;
                    rc.parent_my_leaf = par_my_leaf;
                    rc.parent_peer_leaf = par_peer_leaf;
                    rc.parent_obs = par_obs;
                } else {
                    let prev_plus = arena.blossom_children_pool[s + k + 1];
                    let (u_prev, v_prev) = arena.blossom_edges_pool[s + k];
                    let prev_obs = arena.blossom_edges_obs_pool[s + k];
                    rc.tree_parent = prev_plus;
                    rc.parent_my_leaf = u_prev;
                    rc.parent_peer_leaf = v_prev;
                    rc.parent_obs = prev_obs;
                }
                rc.match_my_leaf = m_leaf;
                rc.match_peer_leaf = p_leaf;
                rc.match_obs = pm_obs;
            }
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, minus_c, time);

            arena.regions_hot[pci].set_tree_id(tid);
            arena.regions_hot[pci].match_region = minus_c;
            {
                let rc = &mut arena.regions_cold[pci];
                rc.tree_parent = minus_c;
                rc.parent_my_leaf = p_leaf;
                rc.parent_peer_leaf = m_leaf;
                rc.parent_obs = pm_obs;
                rc.match_my_leaf = p_leaf;
                rc.match_peer_leaf = m_leaf;
                rc.match_obs = pm_obs;
            }
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            arena.requeue_plus.push(plus_c);

            k -= 2;
        }

        let c0i = c0 as usize;
        let c1 = arena.blossom_children_pool[s + 1];
        let (u0, v1) = arena.blossom_edges_pool[s];
        let obs0 = arena.blossom_edges_obs_pool[s];
        arena.regions_hot[c0i].set_tree_id(tid);
        arena.regions_hot[c0i].match_region = mate;
        {
            let rc = &mut arena.regions_cold[c0i];
            rc.tree_parent = c1;
            rc.parent_my_leaf = u0;
            rc.parent_peer_leaf = v1;
            rc.parent_obs = obs0;
            rc.match_my_leaf = mate_my_leaf;
            rc.match_peer_leaf = mate_peer_leaf;
            rc.match_obs = mate_obs;
        }
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, c0, time);

        let mut i = j + 1;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            let e_obs = arena.blossom_edges_obs_pool[s + i];
            freeze_expanded_pair(arena, c1, c2, u_leaf, v_leaf, e_obs, time);
            arena.requeue_frozen.push(c1);
            arena.requeue_frozen.push(c2);
            i += 2;
        }
    } else {
        let mut k = j;
        while k + 1 < m {
            let minus_c = arena.blossom_children_pool[s + k];
            let plus_c = arena.blossom_children_pool[s + k + 1];
            let (m_leaf, p_leaf) = arena.blossom_edges_pool[s + k];
            let mp_obs = arena.blossom_edges_obs_pool[s + k];

            let mci = minus_c as usize;
            let pci = plus_c as usize;

            arena.regions_hot[mci].set_tree_id(tid);
            arena.regions_hot[mci].match_region = plus_c;
            {
                let rc = &mut arena.regions_cold[mci];
                if k == j {
                    rc.tree_parent = par;
                    rc.parent_my_leaf = par_my_leaf;
                    rc.parent_peer_leaf = par_peer_leaf;
                    rc.parent_obs = par_obs;
                } else {
                    let prev_plus = arena.blossom_children_pool[s + k - 1];
                    let (prev_leaf, my_leaf) = arena.blossom_edges_pool[s + k - 1];
                    let prev_obs = arena.blossom_edges_obs_pool[s + k - 1];
                    rc.tree_parent = prev_plus;
                    rc.parent_my_leaf = my_leaf;
                    rc.parent_peer_leaf = prev_leaf;
                    rc.parent_obs = prev_obs;
                }
                rc.match_my_leaf = m_leaf;
                rc.match_peer_leaf = p_leaf;
                rc.match_obs = mp_obs;
            }
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, minus_c, time);

            arena.regions_hot[pci].set_tree_id(tid);
            arena.regions_hot[pci].match_region = minus_c;
            {
                let rc = &mut arena.regions_cold[pci];
                rc.tree_parent = minus_c;
                rc.parent_my_leaf = p_leaf;
                rc.parent_peer_leaf = m_leaf;
                rc.parent_obs = mp_obs;
                rc.match_my_leaf = p_leaf;
                rc.match_peer_leaf = m_leaf;
                rc.match_obs = mp_obs;
            }
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            arena.requeue_plus.push(plus_c);

            k += 2;
        }

        let c0i = c0 as usize;
        let last_c = arena.blossom_children_pool[s + m - 1];
        let (last_leaf, u0) = arena.blossom_edges_pool[s + m - 1];
        let last_obs = arena.blossom_edges_obs_pool[s + m - 1];
        arena.regions_hot[c0i].set_tree_id(tid);
        arena.regions_hot[c0i].match_region = mate;
        {
            let rc = &mut arena.regions_cold[c0i];
            rc.tree_parent = last_c;
            rc.parent_my_leaf = u0;
            rc.parent_peer_leaf = last_leaf;
            rc.parent_obs = last_obs;
            rc.match_my_leaf = mate_my_leaf;
            rc.match_peer_leaf = mate_peer_leaf;
            rc.match_obs = mate_obs;
        }
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, c0, time);

        let mut i = 1usize;
        while i < j {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            let e_obs = arena.blossom_edges_obs_pool[s + i];
            freeze_expanded_pair(arena, c1, c2, u_leaf, v_leaf, e_obs, time);
            arena.requeue_frozen.push(c1);
            arena.requeue_frozen.push(c2);
            i += 2;
        }
    }

    let n_rp = arena.requeue_plus.len();
    for idx in 0..n_rp {
        let r = arena.requeue_plus[idx];
        schedule_region_as_plus(graph, arena, r, time);
    }
    let n_rf = arena.requeue_frozen.len();
    for idx in 0..n_rf {
        let r = arena.requeue_frozen[idx];
        notify_plus_neighbors_of_frozen_region(graph, arena, r, time);
    }
    Ok(())
}

#[inline]
fn freeze_expanded_pair(
    arena: &mut CsrArena,
    c1: u32,
    c2: u32,
    u_leaf: u32,
    v_leaf: u32,
    obs: u64,
    time: i64,
) {
    let i1 = c1 as usize;
    let i2 = c2 as usize;
    arena.regions_hot[i1].set_tree_id(NONE_TREE);
    arena.regions_hot[i1].match_region = c2;
    {
        let rc = &mut arena.regions_cold[i1];
        rc.tree_parent = NONE_U32;
        rc.match_my_leaf = u_leaf;
        rc.match_peer_leaf = v_leaf;
        rc.match_obs = obs;
    }
    arena.set_region_state(c1, STATE_FROZEN, time);

    arena.regions_hot[i2].set_tree_id(NONE_TREE);
    arena.regions_hot[i2].match_region = c1;
    {
        let rc = &mut arena.regions_cold[i2];
        rc.tree_parent = NONE_U32;
        rc.match_my_leaf = v_leaf;
        rc.match_peer_leaf = u_leaf;
        rc.match_obs = obs;
    }
    arena.set_region_state(c2, STATE_FROZEN, time);
}

#[inline]
fn leaf_dual_sum_until(arena: &CsrArena, leaf: u32, stop: u32) -> i64 {
    let mut sum = 0i64;
    let mut cur = leaf;
    while cur != stop && cur != NONE_U32 {
        sum += arena.regions_hot[cur as usize].radius_offset;
        cur = arena.regions_cold[cur as usize].parent_blossom;
    }
    debug_assert_eq!(cur, stop);
    sum
}

fn extract_weight_and_obs(arena: &mut CsrArena) -> Result<(u64, u64), WarpError> {
    let n_regions = arena.regions_hot.len();
    arena.unpack_stack.clear();
    let mut total_obs = 0u64;
    let mut dual_sum = 0i64;

    for r in 0..n_regions {
        let rh = arena.regions_hot[r];
        if rh.state() == STATE_DEAD {
            continue;
        }
        dual_sum += rh.radius_offset;
        let rc = arena.regions_cold[r];
        if rc.parent_blossom != NONE_U32 {
            continue;
        }
        let m = rh.match_region;
        if m == BOUNDARY_SENTINEL {
            total_obs ^= rc.match_obs;
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
        } else if (r as u32) < m {
            total_obs ^= rc.match_obs;
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
            if m >= arena.num_defects {
                arena.unpack_stack.push(m);
            }
        }
    }

    while let Some(b) = arena.unpack_stack.pop() {
        let (start, len) = arena.blossom_span(b);
        let s = start as usize;
        let l = len as usize;
        let c0 = arena.blossom_children_pool[s];
        if c0 >= arena.num_defects {
            arena.unpack_stack.push(c0);
        }
        let mut i = 1usize;
        while i < l {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            total_obs ^= arena.blossom_edges_obs_pool[s + i];
            if c1 >= arena.num_defects {
                arena.unpack_stack.push(c1);
            }
            if c2 >= arena.num_defects {
                arena.unpack_stack.push(c2);
            }
            i += 2;
        }
    }

    let total_weight = dual_sum_2x_to_weight_u64(dual_sum)?;
    Ok((total_weight, total_obs))
}

fn extract_matching(arena: &mut CsrArena) -> Result<(Vec<CsrMatchedPair>, u64, u64), WarpError> {
    let n_regions = arena.regions_hot.len();
    let mut pairs = Vec::with_capacity((arena.num_defects as usize).div_ceil(2));
    arena.unpack_stack.clear();
    let mut total_weight = 0u64;
    let mut total_obs = 0u64;

    for r in 0..n_regions {
        let rh = arena.regions_hot[r];
        let rc = arena.regions_cold[r];
        if rc.parent_blossom != NONE_U32 || rh.state() == STATE_DEAD {
            continue;
        }
        let m = rh.match_region;
        if m == BOUNDARY_SENTINEL {
            let leaf = rc.match_my_leaf;
            let u = NodeId(arena.regions_cold[leaf as usize].leaf_node);
            let weight = dual_sum_2x_to_weight_u32(leaf_dual_sum_until(arena, leaf, NONE_U32))?;
            let obs = rc.match_obs;
            pairs.push(CsrMatchedPair {
                u,
                v: None,
                weight,
                obs_mask: obs,
            });
            total_weight += u64::from(weight);
            total_obs ^= obs;
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
        } else if (r as u32) < m {
            let lu = rc.match_my_leaf;
            let lv = rc.match_peer_leaf;
            let u = NodeId(arena.regions_cold[lu as usize].leaf_node);
            let v = NodeId(arena.regions_cold[lv as usize].leaf_node);
            let dual_2x =
                leaf_dual_sum_until(arena, lu, NONE_U32) + leaf_dual_sum_until(arena, lv, NONE_U32);
            let weight = dual_sum_2x_to_weight_u32(dual_2x)?;
            let obs = rc.match_obs;
            pairs.push(CsrMatchedPair {
                u,
                v: Some(v),
                weight,
                obs_mask: obs,
            });
            total_weight += u64::from(weight);
            total_obs ^= obs;
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
            if m >= arena.num_defects {
                arena.unpack_stack.push(m);
            }
        }
    }

    while let Some(b) = arena.unpack_stack.pop() {
        let (start, len) = arena.blossom_span(b);
        let s = start as usize;
        let l = len as usize;
        let c0 = arena.blossom_children_pool[s];
        if c0 >= arena.num_defects {
            arena.unpack_stack.push(c0);
        }
        let mut i = 1usize;
        while i < l {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (lu, lv) = arena.blossom_edges_pool[s + i];
            let obs = arena.blossom_edges_obs_pool[s + i];
            let u = NodeId(arena.regions_cold[lu as usize].leaf_node);
            let v = NodeId(arena.regions_cold[lv as usize].leaf_node);
            let dual_2x = leaf_dual_sum_until(arena, lu, b) + leaf_dual_sum_until(arena, lv, b);
            let weight = dual_sum_2x_to_weight_u32(dual_2x)?;
            pairs.push(CsrMatchedPair {
                u,
                v: Some(v),
                weight,
                obs_mask: obs,
            });
            total_weight += u64::from(weight);
            total_obs ^= obs;
            if c1 >= arena.num_defects {
                arena.unpack_stack.push(c1);
            }
            if c2 >= arena.num_defects {
                arena.unpack_stack.push(c2);
            }
            i += 2;
        }
    }

    Ok((pairs, total_weight, total_obs))
}

fn extract_pair_edges(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    u: u32,
    v_opt: Option<u32>,
    target_weight: u32,
    target_obs: u64,
    out: &mut Vec<CsrMatchedEdge>,
) -> Result<(), WarpError> {
    let target_w2x = i64::from(target_weight) * 2;
    let ui = u as usize;
    match v_opt {
        None => {
            if graph.bnd_weight_2x[ui] != NO_BOUNDARY_W2X
                && i64::from(graph.bnd_weight_2x[ui]) == target_w2x
                && graph.bnd_obs[ui] == target_obs
            {
                out.push(CsrMatchedEdge::Boundary(u));
                return Ok(());
            }
        }
        Some(v) => {
            let lo = graph.row_ptr[ui] as usize;
            let hi = graph.row_ptr[ui + 1] as usize;
            for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
                if e.to() == v && i64::from(e.w_2x) == target_w2x {
                    let eid = graph.adj_edge_id[lo + off];
                    if graph.edge_obs_at(eid as usize) == target_obs {
                        out.push(CsrMatchedEdge::Edge(eid));
                        return Ok(());
                    }
                }
            }
        }
    }
    let n_nodes = graph.num_nodes as usize;
    let needs_new = match arena.dijk_scratch.as_ref() {
        Some(s) => s.dist.len() != n_nodes,
        None => true,
    };
    if needs_new {
        arena.dijk_scratch = Some(Box::new(DijkScratch::new(n_nodes)));
    }
    let scratch = arena.dijk_scratch.as_deref_mut().expect("initialized");
    extract_pair_edges_search_only(graph, scratch, u, v_opt, target_weight, target_obs, Some(out))
}

fn try_gf2_parallel_edge_obs_fix(
    graph: &CsrGraph,
    scratch: &DijkScratch,
    u: u32,
    end_v: u32,
    is_bnd: bool,
    target_obs: u64,
    mut out: Option<&mut Vec<CsrMatchedEdge>>,
) -> bool {
    let mut steps: Vec<(u32, u32, i32, u32, u64)> = Vec::new();
    let mut cur = end_v;
    let mut base_obs = if is_bnd {
        graph.bnd_obs[end_v as usize]
    } else {
        0
    };
    while cur != u {
        let ci = cur as usize;
        let eid = scratch.prev_eid[ci];
        let prev = prev_vertex(graph, cur, eid);
        let (su, _) = graph.edge_slots[eid as usize];
        let w_2x = graph.adj[su as usize].w_2x;
        if w_2x < 0 {
            return false;
        }
        let eo = graph.edge_obs_at(eid as usize);
        base_obs ^= eo;
        steps.push((prev, cur, w_2x, eid, eo));
        cur = prev;
    }

    let delta = target_obs ^ base_obs;
    if delta == 0 {
        if let Some(ref mut out_vec) = out {
            if is_bnd {
                out_vec.push(CsrMatchedEdge::Boundary(end_v));
            }
            for &(_, _, _, eid, _) in &steps {
                out_vec.push(CsrMatchedEdge::Edge(eid));
            }
        }
        return true;
    }

    let mut basis_vec = [0u64; 64];
    let mut basis_mask = [0u64; 64];
    let mut basis_choice: [(usize, u32); 64] = [(0, 0); 64];
    let mut basis_len = 0usize;

    for (s_idx, &(x, y, w_2x, chosen_eid, chosen_obs)) in steps.iter().enumerate() {
        let lo = graph.row_ptr[x as usize] as usize;
        let hi = graph.row_ptr[x as usize + 1] as usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            if e.to() != y || e.w_2x != w_2x {
                continue;
            }
            let alt_eid = graph.adj_edge_id[lo + off];
            if alt_eid == chosen_eid {
                continue;
            }
            let diff = graph.edge_obs_at(alt_eid as usize) ^ chosen_obs;
            if diff == 0 {
                continue;
            }
            let mut v = diff;
            let mut m = if basis_len < 64 {
                1u64 << basis_len
            } else {
                0
            };
            if basis_len >= 64 {
                break;
            }
            let mut inserted = false;
            for bit in (0..64).rev() {
                if (v & (1u64 << bit)) == 0 {
                    continue;
                }
                if basis_vec[bit] == 0 {
                    basis_vec[bit] = v;
                    basis_mask[bit] = m;
                    basis_choice[basis_len] = (s_idx, alt_eid);
                    basis_len += 1;
                    inserted = true;
                    break;
                }
                v ^= basis_vec[bit];
                m ^= basis_mask[bit];
            }
            if inserted && basis_len == 64 {
                break;
            }
        }
    }

    let mut rem = delta;
    let mut used = 0u64;
    for bit in (0..64).rev() {
        if (rem & (1u64 << bit)) == 0 {
            continue;
        }
        if basis_vec[bit] == 0 {
            return false;
        }
        rem ^= basis_vec[bit];
        used ^= basis_mask[bit];
    }
    if rem != 0 {
        return false;
    }

    let mut chosen_override: Vec<Option<u32>> = vec![None; steps.len()];
    let mut um = used;
    while um != 0 {
        let b_idx = um.trailing_zeros() as usize;
        um &= um - 1;
        let (s_idx, alt_eid) = basis_choice[b_idx];
        if chosen_override[s_idx].is_some() {
            return false;
        }
        chosen_override[s_idx] = Some(alt_eid);
    }

    if let Some(ref mut out_vec) = out {
        if is_bnd {
            out_vec.push(CsrMatchedEdge::Boundary(end_v));
        }
        for (s_idx, &(_, _, _, orig_eid, _)) in steps.iter().enumerate() {
            let eid = chosen_override[s_idx].unwrap_or(orig_eid);
            out_vec.push(CsrMatchedEdge::Edge(eid));
        }
    }
    true
}

const MAX_OBS_BFS_STATES: usize = 250_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ObsBfsOutcome {
    Found,
    NoWitness,
    SearchLimitExceeded,
    ArithmeticOverflow,
}

fn extract_pair_edges_search_only(
    graph: &CsrGraph,
    scratch: &mut DijkScratch,
    u: u32,
    v_opt: Option<u32>,
    target_weight: u32,
    target_obs: u64,
    mut out: Option<&mut Vec<CsrMatchedEdge>>,
) -> Result<(), WarpError> {
    if target_weight == u32::MAX {
        return Err(WarpError::WeightOverflow);
    }
    let ui = u as usize;
    let target_u64 = u64::from(target_weight);
    scratch.heap.clear();
    scratch.touched.clear();
    scratch.dist[ui] = 0;
    scratch.prev_eid[ui] = NONE_U32;
    scratch.touched.push(u);
    scratch.heap.push(0, u);

    let mut fast_found: Option<(u32, bool)> = None;
    let mut any_sp_end: Option<(u32, bool)> = None;

    while let Some((d_cur, x)) = scratch.heap.pop_min() {
        let xi = x as usize;
        if d_cur > scratch.dist[xi] {
            continue;
        }
        if d_cur > target_weight {
            break;
        }
        match v_opt {
            Some(target_v) => {
                if x == target_v && d_cur == target_weight {
                    if any_sp_end.is_none() {
                        any_sp_end = Some((x, false));
                    }
                    let mut obs = 0u64;
                    let mut cur = x;
                    while cur != u {
                        let eid = scratch.prev_eid[cur as usize];
                        obs ^= graph.edge_obs_at(eid as usize);
                        cur = prev_vertex(graph, cur, eid);
                    }
                    if obs == target_obs {
                        fast_found = Some((x, false));
                        break;
                    }
                }
            }
            None => {
                let bw2 = graph.bnd_weight_2x[xi];
                if bw2 != NO_BOUNDARY_W2X
                    && u64::from(d_cur) + u64::from((bw2 / 2) as u32) == target_u64
                {
                    if any_sp_end.is_none() {
                        any_sp_end = Some((x, true));
                    }
                    let mut obs = graph.bnd_obs[xi];
                    let mut cur = x;
                    while cur != u {
                        let eid = scratch.prev_eid[cur as usize];
                        obs ^= graph.edge_obs_at(eid as usize);
                        cur = prev_vertex(graph, cur, eid);
                    }
                    if obs == target_obs {
                        fast_found = Some((x, true));
                        break;
                    }
                }
            }
        }
        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let y = e.to();
            let yi = y as usize;
            let nd_u64 = u64::from(d_cur) + u64::from((e.w_2x / 2) as u32);
            if nd_u64 <= target_u64 {
                let nd = nd_u64 as u32;
                if nd < scratch.dist[yi] {
                    if scratch.dist[yi] == u32::MAX {
                        scratch.touched.push(y);
                    }
                    scratch.dist[yi] = nd;
                    scratch.prev_eid[yi] = graph.adj_edge_id[lo + off];
                    scratch.heap.push(nd, y);
                }
            }
        }
    }

    let result = if let Some((end_v, is_bnd)) = fast_found {
        if let Some(ref mut out_vec) = out {
            if is_bnd {
                out_vec.push(CsrMatchedEdge::Boundary(end_v));
            }
            let mut cur = end_v;
            while cur != u {
                let eid = scratch.prev_eid[cur as usize];
                out_vec.push(CsrMatchedEdge::Edge(eid));
                cur = prev_vertex(graph, cur, eid);
            }
        }
        Ok(())
    } else if let Some((end_v, is_bnd)) = any_sp_end {
        if try_gf2_parallel_edge_obs_fix(
            graph,
            scratch,
            u,
            end_v,
            is_bnd,
            target_obs,
            out.as_deref_mut(),
        ) {
            Ok(())
        } else {
            extract_pair_edges_exact_obs_fallback(
                graph,
                scratch,
                u,
                v_opt,
                target_weight,
                target_obs,
                out,
            )
        }
    } else {
        extract_pair_edges_exact_obs_fallback(
            graph,
            scratch,
            u,
            v_opt,
            target_weight,
            target_obs,
            out,
        )
    };

    for &t in &scratch.touched {
        let ti = t as usize;
        scratch.dist[ti] = u32::MAX;
        scratch.prev_eid[ti] = NONE_U32;
    }
    scratch.touched.clear();
    scratch.heap.clear();
    result
}

#[allow(clippy::too_many_arguments)]
fn run_obs_bfs_phase(
    graph: &CsrGraph,
    scratch: &mut DijkScratch,
    u: u32,
    v_opt: Option<u32>,
    target_u64: u64,
    target_obs: u64,
    mode: ObsBfsMode,
    mut out: Option<&mut Vec<CsrMatchedEdge>>,
) -> ObsBfsOutcome {
    scratch.bfs_queue.clear();
    scratch.bfs_states.clear();
    scratch.bfs_seen.clear();
    scratch.bfs_states.push(ObsBfsState {
        node: u,
        parent_idx: NONE_U32,
        prev_eid: NONE_U32,
        obs: 0,
    });
    scratch.bfs_seen.insert((u, 0));
    scratch.bfs_queue.push_back(0);

    let mut goal: Option<(u32, bool)> = None;

    while let Some(s_idx) = scratch.bfs_queue.pop_front() {
        let st = scratch.bfs_states[s_idx as usize];
        let x = st.node;
        let cur_obs = st.obs;
        let xi = x as usize;
        let dx_u32 = scratch.dist[xi];
        let dx = u64::from(dx_u32);

        match v_opt {
            Some(tv) => {
                if x == tv && cur_obs == target_obs {
                    goal = Some((s_idx, false));
                    break;
                }
            }
            None => {
                let bw2 = graph.bnd_weight_2x[xi];
                if bw2 != NO_BOUNDARY_W2X
                    && dx + u64::from((bw2 / 2) as u32) == target_u64
                    && (cur_obs ^ graph.bnd_obs[xi]) == target_obs
                {
                    goal = Some((s_idx, true));
                    break;
                }
            }
        }

        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let y = e.to();
            let yi = y as usize;
            let rdy = scratch.rev_dist[yi];
            if rdy == u32::MAX {
                continue;
            }
            let ew = u64::from((e.w_2x / 2) as u32);
            if dx + ew + u64::from(rdy) != target_u64 {
                continue;
            }
            if ew == 0 {
                match mode {
                    ObsBfsMode::PositiveOnly => {
                        continue;
                    }
                    ObsBfsMode::StrictHopDag => {
                        if scratch.hops[yi] <= scratch.hops[xi] {
                            continue;
                        }
                    }
                    ObsBfsMode::ZeroSuffixSimple => {
                        let mut p = s_idx;
                        let mut repeats = false;
                        while p != NONE_U32 {
                            let pst = scratch.bfs_states[p as usize];
                            if scratch.dist[pst.node as usize] != dx_u32 {
                                break;
                            }
                            if pst.node == y {
                                repeats = true;
                                break;
                            }
                            p = pst.parent_idx;
                        }
                        if repeats {
                            continue;
                        }
                    }
                    ObsBfsMode::UnrestrictedXorCancel => {}
                }
            }
            let eid = graph.adj_edge_id[lo + off];
            let next_obs = cur_obs ^ graph.edge_obs_at(eid as usize);
            if scratch.bfs_seen.insert((y, next_obs)) {
                if scratch.bfs_states.len() >= MAX_OBS_BFS_STATES {
                    return ObsBfsOutcome::SearchLimitExceeded;
                }
                let Ok(next_idx) = u32::try_from(scratch.bfs_states.len()) else {
                    return ObsBfsOutcome::ArithmeticOverflow;
                };
                scratch.bfs_states.push(ObsBfsState {
                    node: y,
                    parent_idx: s_idx,
                    prev_eid: eid,
                    obs: next_obs,
                });
                scratch.bfs_queue.push_back(next_idx);
            }
        }
    }

    if let Some((goal_idx, is_bnd)) = goal {
        if let Some(ref mut out_vec) = out {
            let end_node = scratch.bfs_states[goal_idx as usize].node;
            if is_bnd {
                out_vec.push(CsrMatchedEdge::Boundary(end_node));
            }
            if mode == ObsBfsMode::UnrestrictedXorCancel {
                scratch.cancel_edges.clear();
                let mut cur = goal_idx;
                while cur != 0 {
                    let st = scratch.bfs_states[cur as usize];
                    scratch.cancel_edges.push(st.prev_eid);
                    cur = st.parent_idx;
                }
                scratch.cancel_edges.sort_unstable();
                let len = scratch.cancel_edges.len();
                let mut i = 0usize;
                while i < len {
                    let eid = scratch.cancel_edges[i];
                    let mut j = i + 1;
                    while j < len && scratch.cancel_edges[j] == eid {
                        j += 1;
                    }
                    if ((j - i) & 1) == 1 {
                        out_vec.push(CsrMatchedEdge::Edge(eid));
                    }
                    i = j;
                }
            } else {
                let mut cur = goal_idx;
                while cur != 0 {
                    let st = scratch.bfs_states[cur as usize];
                    out_vec.push(CsrMatchedEdge::Edge(st.prev_eid));
                    cur = st.parent_idx;
                }
            }
        }
        ObsBfsOutcome::Found
    } else {
        ObsBfsOutcome::NoWitness
    }
}

#[allow(clippy::too_many_arguments)]
fn run_obs_zero_dfs_phase(
    graph: &CsrGraph,
    scratch: &mut DijkScratch,
    u: u32,
    v_opt: Option<u32>,
    target_u64: u64,
    target_obs: u64,
    mut out: Option<&mut Vec<CsrMatchedEdge>>,
) -> ObsBfsOutcome {
    const MAX_ZERO_DFS_STEPS: usize = 1_000_000;
    let n_nodes = graph.num_nodes as usize;
    scratch.ensure_in_path(n_nodes);
    scratch.bfs_seen.clear();
    scratch.dfs_frames.clear();

    scratch.in_path[u as usize] = 1;
    scratch.dfs_frames.push(ZeroDfsFrame {
        node: u,
        obs: 0,
        slot_cursor: graph.row_ptr[u as usize] as usize,
        edge_eid: NONE_U32,
        entered_positive_layer: true,
    });

    let mut found = false;
    let mut hit_limit = false;
    let mut is_bnd_goal = false;
    let mut steps = 0usize;

    while let Some(top_idx) = scratch.dfs_frames.len().checked_sub(1) {
        let frame = scratch.dfs_frames[top_idx];
        let x = frame.node;
        let xi = x as usize;
        let dx = u64::from(scratch.dist[xi]);
        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;

        if frame.slot_cursor == lo {
            match v_opt {
                Some(tv) => {
                    if x == tv {
                        if frame.obs == target_obs {
                            found = true;
                            break;
                        }
                        scratch.in_path[xi] = 0;
                        if frame.entered_positive_layer {
                            scratch.bfs_seen.insert((x, frame.obs));
                        }
                        scratch.dfs_frames.pop();
                        continue;
                    }
                }
                None => {
                    let bw2 = graph.bnd_weight_2x[xi];
                    if bw2 != NO_BOUNDARY_W2X
                        && dx + u64::from((bw2 / 2) as u32) == target_u64
                        && (frame.obs ^ graph.bnd_obs[xi]) == target_obs
                    {
                        found = true;
                        is_bnd_goal = true;
                        break;
                    }
                }
            }
        }

        if steps >= MAX_ZERO_DFS_STEPS {
            hit_limit = true;
            break;
        }

        let mut pushed = false;
        let mut cur_slot = frame.slot_cursor;
        while cur_slot < hi {
            let slot = cur_slot;
            cur_slot += 1;
            let e = graph.adj[slot];
            let y = e.to();
            let yi = y as usize;
            let rdy = scratch.rev_dist[yi];
            if rdy == u32::MAX || scratch.in_path[yi] != 0 {
                continue;
            }
            let ew = u64::from((e.w_2x / 2) as u32);
            if dx + ew + u64::from(rdy) != target_u64 {
                continue;
            }
            let eid = graph.adj_edge_id[slot];
            let next_obs = frame.obs ^ graph.edge_obs_at(eid as usize);
            let entering_pos = ew > 0;
            if entering_pos && scratch.bfs_seen.contains(&(y, next_obs)) {
                continue;
            }
            scratch.dfs_frames[top_idx].slot_cursor = cur_slot;
            scratch.in_path[yi] = 1;
            scratch.dfs_frames.push(ZeroDfsFrame {
                node: y,
                obs: next_obs,
                slot_cursor: graph.row_ptr[yi] as usize,
                edge_eid: eid,
                entered_positive_layer: entering_pos,
            });
            steps += 1;
            pushed = true;
            break;
        }

        if !pushed {
            scratch.in_path[xi] = 0;
            if frame.entered_positive_layer {
                scratch.bfs_seen.insert((x, frame.obs));
            }
            scratch.dfs_frames.pop();
        }
    }

    if found {
        if let Some(ref mut out_vec) = out {
            if is_bnd_goal {
                let end_node = scratch.dfs_frames.last().expect("non-empty").node;
                out_vec.push(CsrMatchedEdge::Boundary(end_node));
            }
            for i in (1..scratch.dfs_frames.len()).rev() {
                out_vec.push(CsrMatchedEdge::Edge(scratch.dfs_frames[i].edge_eid));
            }
        }
    }
    for frame in scratch.dfs_frames.drain(..) {
        scratch.in_path[frame.node as usize] = 0;
    }
    if found {
        ObsBfsOutcome::Found
    } else if hit_limit {
        ObsBfsOutcome::SearchLimitExceeded
    } else {
        ObsBfsOutcome::NoWitness
    }
}

fn extract_pair_edges_exact_obs_fallback(
    graph: &CsrGraph,
    scratch: &mut DijkScratch,
    u: u32,
    v_opt: Option<u32>,
    target_weight: u32,
    target_obs: u64,
    mut out: Option<&mut Vec<CsrMatchedEdge>>,
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    let target_u64 = u64::from(target_weight);
    scratch.ensure_rev_dist(n_nodes);
    scratch.rev_touched.clear();
    scratch.heap.clear();

    let seed_ok = match v_opt {
        Some(tv) => {
            if scratch.dist[tv as usize] != target_weight {
                false
            } else {
                scratch.rev_dist[tv as usize] = 0;
                scratch.rev_touched.push(tv);
                scratch.heap.push(0, tv);
                true
            }
        }
        None => {
            let mut any = false;
            for &x in &scratch.touched {
                let xi = x as usize;
                let bw2 = graph.bnd_weight_2x[xi];
                if bw2 != NO_BOUNDARY_W2X {
                    let bw = (bw2 / 2) as u32;
                    if u64::from(scratch.dist[xi]) + u64::from(bw) == target_u64
                        && bw < scratch.rev_dist[xi]
                    {
                        if scratch.rev_dist[xi] == u32::MAX {
                            scratch.rev_touched.push(x);
                        }
                        scratch.rev_dist[xi] = bw;
                        scratch.heap.push(bw, x);
                        any = true;
                    }
                }
            }
            any
        }
    };

    if !seed_ok {
        for &t in &scratch.rev_touched {
            scratch.rev_dist[t as usize] = u32::MAX;
        }
        scratch.rev_touched.clear();
        scratch.heap.clear();
        return Err(WarpError::CertificateInvalid);
    }

    let mut saw_zero_weight_sp_edge = false;
    while let Some((rd, x)) = scratch.heap.pop_min() {
        let xi = x as usize;
        if rd > scratch.rev_dist[xi] {
            continue;
        }
        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;
        for &e in &graph.adj[lo..hi] {
            let y = e.to();
            let yi = y as usize;
            let dy = scratch.dist[yi];
            if dy == u32::MAX {
                continue;
            }
            let ew = u64::from((e.w_2x / 2) as u32);
            let nrd_u64 = u64::from(rd) + ew;
            if u64::from(dy) + nrd_u64 <= target_u64 {
                if ew == 0 && u64::from(dy) + nrd_u64 == target_u64 {
                    saw_zero_weight_sp_edge = true;
                }
                let nrd = nrd_u64 as u32;
                if nrd < scratch.rev_dist[yi] {
                    if scratch.rev_dist[yi] == u32::MAX {
                        scratch.rev_touched.push(y);
                    }
                    scratch.rev_dist[yi] = nrd;
                    scratch.heap.push(nrd, y);
                }
            }
        }
    }
    scratch.heap.clear();

    if scratch.rev_dist[u as usize] == u32::MAX {
        for &t in &scratch.rev_touched {
            scratch.rev_dist[t as usize] = u32::MAX;
        }
        scratch.rev_touched.clear();
        return Err(WarpError::CertificateInvalid);
    }

    let outcome = if !saw_zero_weight_sp_edge {
        run_obs_bfs_phase(
            graph,
            scratch,
            u,
            v_opt,
            target_u64,
            target_obs,
            ObsBfsMode::PositiveOnly,
            out.as_deref_mut(),
        )
    } else {
        scratch.ensure_hops(n_nodes);
        scratch.bfs_queue.clear();
        scratch.hops[u as usize] = 0;
        scratch.bfs_queue.push_back(u);
        let mut hop_overflow = false;
        while let Some(x) = scratch.bfs_queue.pop_front() {
            let xi = x as usize;
            let dx = u64::from(scratch.dist[xi]);
            let Some(next_hop) = scratch.hops[xi].checked_add(1) else {
                hop_overflow = true;
                break;
            };
            let lo = graph.row_ptr[xi] as usize;
            let hi = graph.row_ptr[xi + 1] as usize;
            for &e in &graph.adj[lo..hi] {
                let y = e.to();
                let yi = y as usize;
                let rdy = scratch.rev_dist[yi];
                if rdy == u32::MAX {
                    continue;
                }
                let ew = u64::from((e.w_2x / 2) as u32);
                if dx + ew + u64::from(rdy) == target_u64 && scratch.hops[yi] == u32::MAX {
                    scratch.hops[yi] = next_hop;
                    scratch.bfs_queue.push_back(y);
                }
            }
        }

        if hop_overflow {
            ObsBfsOutcome::ArithmeticOverflow
        } else {
            let mut phase = run_obs_bfs_phase(
                graph,
                scratch,
                u,
                v_opt,
                target_u64,
                target_obs,
                ObsBfsMode::StrictHopDag,
                out.as_deref_mut(),
            );
            if phase == ObsBfsOutcome::NoWitness {
                phase = run_obs_bfs_phase(
                    graph,
                    scratch,
                    u,
                    v_opt,
                    target_u64,
                    target_obs,
                    ObsBfsMode::ZeroSuffixSimple,
                    out.as_deref_mut(),
                );
            }
            if phase == ObsBfsOutcome::NoWitness {
                phase = run_obs_zero_dfs_phase(
                    graph,
                    scratch,
                    u,
                    v_opt,
                    target_u64,
                    target_obs,
                    out.as_deref_mut(),
                );
                if matches!(
                    phase,
                    ObsBfsOutcome::NoWitness | ObsBfsOutcome::SearchLimitExceeded
                ) {
                    phase = run_obs_bfs_phase(
                        graph,
                        scratch,
                        u,
                        v_opt,
                        target_u64,
                        target_obs,
                        ObsBfsMode::UnrestrictedXorCancel,
                        out,
                    );
                }
            }
            phase
        }
    };

    if saw_zero_weight_sp_edge {
        for &t in &scratch.rev_touched {
            let ti = t as usize;
            scratch.rev_dist[ti] = u32::MAX;
            scratch.hops[ti] = u32::MAX;
        }
    } else {
        for &t in &scratch.rev_touched {
            scratch.rev_dist[t as usize] = u32::MAX;
        }
    }
    scratch.rev_touched.clear();
    scratch.bfs_queue.clear();
    scratch.bfs_states.clear();
    scratch.bfs_seen.clear();
    scratch.cancel_edges.clear();
    scratch.dfs_frames.clear();

    match outcome {
        ObsBfsOutcome::Found => Ok(()),
        ObsBfsOutcome::NoWitness => Err(WarpError::CertificateInvalid),
        ObsBfsOutcome::SearchLimitExceeded => Err(WarpError::SearchLimitExceeded),
        ObsBfsOutcome::ArithmeticOverflow => Err(WarpError::WeightOverflow),
    }
}

fn compute_dual_objective_2x(arena: &CsrArena) -> i64 {
    let mut sum = 0i64;
    for rh in &arena.regions_hot {
        if rh.state() != STATE_DEAD {
            sum += rh.radius_offset;
        }
    }
    sum
}

fn collect_blossom_member_defects(
    arena: &CsrArena,
    blossom: u32,
    stack: &mut Vec<u32>,
) -> Vec<NodeId> {
    let mut members = Vec::new();
    stack.clear();
    stack.push(blossom);
    while let Some(r) = stack.pop() {
        if r < arena.num_defects {
            members.push(NodeId(arena.regions_cold[r as usize].leaf_node));
        } else {
            let (start, len) = arena.blossom_span(r);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
    members
}

fn build_csr_certificate(
    arena: &CsrArena,
    num_nodes: usize,
    primal_weight: u64,
    dual_objective_2x: i64,
) -> CsrDualCertificate {
    let mut node_duals_2x = vec![0i32; num_nodes];
    for r in 0..(arena.num_defects as usize) {
        let d = arena.regions_cold[r].leaf_node as usize;
        node_duals_2x[d] = arena.regions_hot[r].radius_offset as i32;
    }

    let n_regions = arena.regions_hot.len();
    let n_def_usize = arena.num_defects as usize;
    let mut blossom_duals = Vec::new();
    let mut stack = Vec::new();
    for r in n_def_usize..n_regions {
        let rh = arena.regions_hot[r];
        if rh.state() == STATE_DEAD || rh.radius_offset <= 0 {
            continue;
        }
        let mut p = arena.regions_cold[r].parent_blossom;
        while p != NONE_U32 {
            let prh = arena.regions_hot[p as usize];
            if prh.state() != STATE_DEAD && prh.radius_offset > 0 {
                break;
            }
            p = arena.regions_cold[p as usize].parent_blossom;
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects(arena, r as u32, &mut stack);
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(r as u32),
            z_2x: rh.radius_offset as u32,
            parent: parent_id,
            member_nodes,
        });
    }

    CsrDualCertificate {
        node_duals_2x,
        blossom_duals,
        primal_weight,
        dual_objective_2x,
    }
}

pub fn verify_csr_primal_dual_certificate(
    graph: &CsrGraph,
    defects: &[NodeId],
    solution: &CsrMatchingSolution,
    certificate: &CsrDualCertificate,
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    if certificate.node_duals_2x.len() != n_nodes {
        return Err(WarpError::CertificateInvalid);
    }
    if !graph.has_any_boundary && (defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    let mut defect_idx = vec![0u32; n_nodes];
    for (i, &d) in defects.iter().enumerate() {
        if (d.0 as usize) >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        if defect_idx[d.0 as usize] != 0 {
            return Err(WarpError::DuplicateDefect);
        }
        defect_idx[d.0 as usize] = (i as u32) + 1;
    }

    for (v, &d_idx) in defect_idx.iter().enumerate() {
        let y = certificate.node_duals_2x[v];
        if y < 0 {
            return Err(WarpError::CertificateInvalid);
        }
        if d_idx == 0 && y != 0 {
            return Err(WarpError::CertificateInvalid);
        }
    }

    let n_def = defects.len();
    let mut matched_count = vec![0u8; n_def];
    let mut sum_weight = 0u64;
    let mut calc_obs = 0u64;

    for pair in &solution.pairs {
        let ui = pair.u.0 as usize;
        if ui >= n_nodes || defect_idx[ui] == 0 {
            return Err(WarpError::CertificateInvalid);
        }
        let du = (defect_idx[ui] - 1) as usize;
        matched_count[du] = matched_count[du].saturating_add(1);
        match pair.v {
            Some(v) => {
                let vi = v.0 as usize;
                if vi >= n_nodes || defect_idx[vi] == 0 || vi == ui {
                    return Err(WarpError::CertificateInvalid);
                }
                let dv = (defect_idx[vi] - 1) as usize;
                matched_count[dv] = matched_count[dv].saturating_add(1);
            }
            None => {
                if !graph.has_any_boundary {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
        calc_obs ^= pair.obs_mask;
        sum_weight = sum_weight
            .checked_add(u64::from(pair.weight))
            .ok_or(WarpError::WeightOverflow)?;
    }

    if matched_count.iter().any(|&c| c != 1) {
        return Err(WarpError::CertificateInvalid);
    }
    drop(matched_count);
    if sum_weight != solution.total_weight
        || sum_weight != certificate.primal_weight
        || calc_obs != solution.obs_mask
    {
        return Err(WarpError::CertificateInvalid);
    }

    let n_blossoms = certificate.blossom_duals.len();
    if n_def.saturating_add(n_blossoms) >= (u32::MAX as usize) {
        return Err(WarpError::CertificateInvalid);
    }

    let (b_parent, b_depth, deepest_blossom) = if n_blossoms == 0 {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        let mut id_to_bidx: HashMap<u32, usize> = HashMap::with_capacity(n_blossoms);
        for (i, b) in certificate.blossom_duals.iter().enumerate() {
            if b.blossom_id.is_none() || id_to_bidx.insert(b.blossom_id.0, i).is_some() {
                return Err(WarpError::CertificateInvalid);
            }
            if b.member_nodes.len() < 3 || (b.member_nodes.len() & 1) == 0 {
                return Err(WarpError::CertificateInvalid);
            }
            if i32::try_from(b.z_2x).is_err() {
                return Err(WarpError::CertificateInvalid);
            }
        }

        let mut b_parent = vec![NONE_U32; n_blossoms];
        for (i, b) in certificate.blossom_duals.iter().enumerate() {
            if !b.parent.is_none() {
                let Some(&pidx) = id_to_bidx.get(&b.parent.0) else {
                    return Err(WarpError::CertificateInvalid);
                };
                if pidx == i {
                    return Err(WarpError::CertificateInvalid);
                }
                b_parent[i] = pidx as u32;
            }
        }
        drop(id_to_bidx);

        let mut b_depth = vec![0u32; n_blossoms];
        let mut chain = Vec::new();
        for i in 0..n_blossoms {
            let mut cur = i;
            let mut steps = 0usize;
            while b_depth[cur] == 0 {
                steps += 1;
                if steps > n_blossoms {
                    return Err(WarpError::CertificateInvalid);
                }
                let p = b_parent[cur];
                if p == NONE_U32 {
                    b_depth[cur] = 1;
                    break;
                }
                cur = p as usize;
            }
            chain.clear();
            let mut walk = i;
            while b_depth[walk] == 0 {
                chain.push(walk);
                walk = b_parent[walk] as usize;
            }
            let mut d = b_depth[walk];
            while let Some(node) = chain.pop() {
                d += 1;
                b_depth[node] = d;
            }
        }
        drop(chain);

        let mut deepest_blossom = vec![NONE_U32; n_def];
        let mut membership_count = vec![0u32; n_def];
        let mut seen_member_epoch = vec![0u32; n_def];

        for (bi, b) in certificate.blossom_duals.iter().enumerate() {
            let epoch = (bi + 1) as u32;
            let bd = b_depth[bi];
            for &node in &b.member_nodes {
                let ni = node.0 as usize;
                if ni >= n_nodes || defect_idx[ni] == 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                let di = (defect_idx[ni] - 1) as usize;
                if seen_member_epoch[di] == epoch {
                    return Err(WarpError::CertificateInvalid);
                }
                seen_member_epoch[di] = epoch;
                membership_count[di] += 1;
                let cur_deep = deepest_blossom[di];
                if cur_deep == NONE_U32 || bd > b_depth[cur_deep as usize] {
                    deepest_blossom[di] = bi as u32;
                }
            }
        }

        for di in 0..n_def {
            let deep = deepest_blossom[di];
            let expected_cnt = if deep == NONE_U32 {
                0
            } else {
                b_depth[deep as usize]
            };
            if membership_count[di] != expected_cnt {
                return Err(WarpError::CertificateInvalid);
            }
        }
        drop(membership_count);
        drop(seen_member_epoch);

        let mut b_child_off = vec![0u32; n_blossoms + 1];
        let mut b_roots: Vec<usize> = Vec::new();
        for (i, &p) in b_parent.iter().enumerate() {
            if p == NONE_U32 {
                b_roots.push(i);
            } else {
                b_child_off[(p as usize) + 1] += 1;
            }
        }
        for i in 0..n_blossoms {
            b_child_off[i + 1] += b_child_off[i];
        }
        let mut b_child_list = vec![0u32; b_child_off[n_blossoms] as usize];
        let mut b_child_cur = b_child_off[..n_blossoms].to_vec();
        for (i, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = b_child_cur[pi] as usize;
                b_child_list[pos] = i as u32;
                b_child_cur[pi] = (pos + 1) as u32;
            }
        }
        drop(b_child_cur);

        let mut tin = vec![0u32; n_blossoms];
        let mut tout = vec![0u32; n_blossoms];
        let mut timer = 0u32;
        let mut euler_stack: Vec<(usize, bool)> = Vec::with_capacity(n_blossoms * 2);
        for &root in &b_roots {
            euler_stack.push((root, false));
            while let Some((node, exiting)) = euler_stack.pop() {
                if exiting {
                    tout[node] = timer;
                } else {
                    timer += 1;
                    tin[node] = timer;
                    euler_stack.push((node, true));
                    let c_lo = b_child_off[node] as usize;
                    let c_hi = b_child_off[node + 1] as usize;
                    for &child_u32 in &b_child_list[c_lo..c_hi] {
                        euler_stack.push((child_u32 as usize, false));
                    }
                }
            }
        }
        drop(euler_stack);
        drop(b_child_off);
        drop(b_child_list);
        drop(b_roots);

        for (bi, b) in certificate.blossom_duals.iter().enumerate() {
            let bi_in = tin[bi];
            let bi_out = tout[bi];
            for &node in &b.member_nodes {
                let di = (defect_idx[node.0 as usize] - 1) as usize;
                let deep = deepest_blossom[di];
                if deep == NONE_U32 {
                    return Err(WarpError::CertificateInvalid);
                }
                let d_in = tin[deep as usize];
                let d_out = tout[deep as usize];
                if !(bi_in <= d_in && d_out <= bi_out) {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
        drop(tin);
        drop(tout);

        (b_parent, b_depth, deepest_blossom)
    };

    let mut dual_sum = 0i64;
    for &d in defects {
        dual_sum += i64::from(certificate.node_duals_2x[d.0 as usize]);
    }
    for b in &certificate.blossom_duals {
        dual_sum += i64::from(b.z_2x);
    }
    let expected_2x = i64::try_from(sum_weight)
        .ok()
        .and_then(|w| w.checked_mul(2))
        .ok_or(WarpError::WeightOverflow)?;
    if dual_sum != expected_2x
        || certificate.dual_objective_2x != expected_2x
        || solution.dual_objective_2x != expected_2x
    {
        return Err(WarpError::CertificateInvalid);
    }

    for pair in &solution.pairs {
        let du = (defect_idx[pair.u.0 as usize] - 1) as usize;
        let yu = i64::from(certificate.node_duals_2x[pair.u.0 as usize]);
        match pair.v {
            Some(v) => {
                let dv = (defect_idx[v.0 as usize] - 1) as usize;
                let yv = i64::from(certificate.node_duals_2x[v.0 as usize]);
                let mut total = yu + yv;
                if n_blossoms > 0 {
                    let mut cur_u = deepest_blossom[du];
                    let mut cur_v = deepest_blossom[dv];
                    let mut du_depth = if cur_u == NONE_U32 {
                        0
                    } else {
                        b_depth[cur_u as usize]
                    };
                    let mut dv_depth = if cur_v == NONE_U32 {
                        0
                    } else {
                        b_depth[cur_v as usize]
                    };
                    while du_depth > dv_depth {
                        total += i64::from(certificate.blossom_duals[cur_u as usize].z_2x);
                        cur_u = b_parent[cur_u as usize];
                        du_depth -= 1;
                    }
                    while dv_depth > du_depth {
                        total += i64::from(certificate.blossom_duals[cur_v as usize].z_2x);
                        cur_v = b_parent[cur_v as usize];
                        dv_depth -= 1;
                    }
                    while cur_u != cur_v {
                        total += i64::from(certificate.blossom_duals[cur_u as usize].z_2x);
                        total += i64::from(certificate.blossom_duals[cur_v as usize].z_2x);
                        cur_u = b_parent[cur_u as usize];
                        cur_v = b_parent[cur_v as usize];
                    }
                }
                if total != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                let mut total_u = yu;
                if n_blossoms > 0 {
                    let mut cur = deepest_blossom[du];
                    while cur != NONE_U32 {
                        total_u += i64::from(certificate.blossom_duals[cur as usize].z_2x);
                        cur = b_parent[cur as usize];
                    }
                }
                if total_u != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }
    drop(defect_idx);

    verify_csr_moats(
        graph,
        defects,
        certificate,
        b_parent,
        b_depth,
        deepest_blossom,
    )?;

    verify_csr_primal_paths(graph, solution)
}

fn verify_csr_primal_paths(
    graph: &CsrGraph,
    solution: &CsrMatchingSolution,
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    let mut scratch_opt: Option<Box<DijkScratch>> = None;

    for pair in &solution.pairs {
        let u = pair.u.0;
        let ui = u as usize;
        let target = u64::from(pair.weight);
        let target_obs = pair.obs_mask;

        match pair.v {
            None => {
                let bw2 = graph.bnd_weight_2x[ui];
                if bw2 != NO_BOUNDARY_W2X
                    && u64::from((bw2 / 2) as u32) <= target
                    && graph.bnd_obs[ui] == target_obs
                {
                    continue;
                }
            }
            Some(v) => {
                let v_id = v.0;
                let lo = graph.row_ptr[ui] as usize;
                let hi = graph.row_ptr[ui + 1] as usize;
                let mut direct = false;
                for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
                    if e.to() == v_id
                        && u64::from((e.w_2x / 2) as u32) <= target
                        && graph.edge_obs_at(graph.adj_edge_id[lo + off] as usize) == target_obs
                    {
                        direct = true;
                        break;
                    }
                }
                if direct {
                    continue;
                }
            }
        }

        let scratch = scratch_opt.get_or_insert_with(|| Box::new(DijkScratch::new(n_nodes)));
        extract_pair_edges_search_only(
            graph,
            scratch,
            u,
            pair.v.map(|x| x.0),
            pair.weight,
            target_obs,
            None,
        )?;
    }

    Ok(())
}

fn verify_csr_moats(
    graph: &CsrGraph,
    defects: &[NodeId],
    certificate: &CsrDualCertificate,
    b_parent: Vec<u32>,
    b_depth: Vec<u32>,
    deepest_blossom: Vec<u32>,
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    let n_def = defects.len();
    let n_blossoms = certificate.blossom_duals.len();
    let total_regions = n_def + n_blossoms;
    let track_owned = n_blossoms > 0;

    let (child_off, child_list, b_order) = if n_blossoms == 0 {
        drop(deepest_blossom);
        drop(b_parent);
        drop(b_depth);
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        let mut child_off = vec![0u32; n_blossoms + 1];
        for &db in &deepest_blossom {
            if db != NONE_U32 {
                child_off[(db as usize) + 1] += 1;
            }
        }
        for &p in &b_parent {
            if p != NONE_U32 {
                child_off[(p as usize) + 1] += 1;
            }
        }
        for i in 0..n_blossoms {
            child_off[i + 1] += child_off[i];
        }
        let mut child_list = vec![0u32; child_off[n_blossoms] as usize];
        let mut child_cur = child_off[..n_blossoms].to_vec();
        for (di, &db) in deepest_blossom.iter().enumerate() {
            if db != NONE_U32 {
                let bi = db as usize;
                let pos = child_cur[bi] as usize;
                child_list[pos] = di as u32;
                child_cur[bi] = (pos + 1) as u32;
            }
        }
        drop(deepest_blossom);
        for (bi, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = child_cur[pi] as usize;
                child_list[pos] = (n_def + bi) as u32;
                child_cur[pi] = (pos + 1) as u32;
            }
        }
        drop(b_parent);
        drop(child_cur);

        let mut b_order: Vec<u32> = (0..(n_blossoms as u32)).collect();
        b_order.sort_by(|&a, &b| b_depth[b as usize].cmp(&b_depth[a as usize]));
        drop(b_depth);
        (child_off, child_list, b_order)
    };

    let mut reg_owner = vec![0u32; n_nodes];
    let mut reg_excess = vec![0i32; n_nodes];
    let mut reg_head = if track_owned {
        vec![NONE_U32; total_regions]
    } else {
        Vec::new()
    };
    let mut vert_next = if track_owned {
        vec![0u32; n_nodes]
    } else {
        Vec::new()
    };

    for (di, &d) in defects.iter().enumerate() {
        let r_plus1 = (di as u32) + 1;
        let vi = d.0 as usize;
        reg_owner[vi] = r_plus1;
        reg_excess[vi] = certificate.node_duals_2x[vi];
        if track_owned {
            reg_head[di] = d.0;
            vert_next[vi] = NONE_U32;
        }
    }

    let mut prop_heap: RadixHeap<u32> = RadixHeap::new();

    for (di, &defect_id) in defects.iter().enumerate() {
        let r = di as u32;
        let d = defect_id.0;
        let ex = reg_excess[d as usize];
        propagate_csr_region(
            graph,
            r,
            &[(d, ex)],
            &mut reg_owner,
            &mut reg_excess,
            &mut reg_head,
            &mut vert_next,
            &mut prop_heap,
        )?;
    }

    let mut seeds: Vec<(u32, i32)> = Vec::new();
    for bi_u32 in b_order {
        let bi = bi_u32 as usize;
        let r = (n_def + bi) as u32;
        let r_plus1 = r + 1;
        let z = certificate.blossom_duals[bi].z_2x as i32;
        seeds.clear();
        let c_lo = child_off[bi] as usize;
        let c_hi = child_off[bi + 1] as usize;
        for &child in &child_list[c_lo..c_hi] {
            let mut v = reg_head[child as usize];
            while v != NONE_U32 {
                let vi = v as usize;
                let next = vert_next[vi];
                reg_owner[vi] = r_plus1;
                reg_excess[vi] = reg_excess[vi]
                    .checked_add(z)
                    .ok_or(WarpError::CertificateInvalid)?;
                vert_next[vi] = reg_head[r as usize];
                reg_head[r as usize] = v;
                v = next;
            }
            reg_head[child as usize] = NONE_U32;
        }
        if z > 0 {
            let mut v = reg_head[r as usize];
            while v != NONE_U32 {
                let vi = v as usize;
                let mut is_frontier = graph.bnd_weight_2x[vi] != NO_BOUNDARY_W2X;
                if !is_frontier {
                    let lo = graph.row_ptr[vi] as usize;
                    let hi = graph.row_ptr[vi + 1] as usize;
                    for e in &graph.adj[lo..hi] {
                        if reg_owner[e.to() as usize] != r_plus1 {
                            is_frontier = true;
                            break;
                        }
                    }
                }
                if is_frontier {
                    seeds.push((v, reg_excess[vi]));
                }
                v = vert_next[vi];
            }
            propagate_csr_region(
                graph,
                r,
                &seeds,
                &mut reg_owner,
                &mut reg_excess,
                &mut reg_head,
                &mut vert_next,
                &mut prop_heap,
            )?;
        }
    }
    drop(child_off);
    drop(child_list);
    drop(seeds);
    drop(prop_heap);
    drop(reg_head);
    drop(vert_next);

    for u in 0..n_nodes {
        let ou = reg_owner[u];
        let ex_u = if ou == 0 { 0 } else { reg_excess[u] };
        let bw = graph.bnd_weight_2x[u];
        if bw != NO_BOUNDARY_W2X && ex_u > bw {
            return Err(WarpError::CertificateInvalid);
        }
        let lo = graph.row_ptr[u] as usize;
        let hi = graph.row_ptr[u + 1] as usize;
        for e in &graph.adj[lo..hi] {
            let v = e.to() as usize;
            if v < u {
                continue;
            }
            let ov = reg_owner[v];
            if ou != ov {
                let ex_v = if ov == 0 { 0 } else { reg_excess[v] };
                if i64::from(ex_u) + i64::from(ex_v) > i64::from(e.w_2x) {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn propagate_csr_region(
    graph: &CsrGraph,
    r: u32,
    seeds: &[(u32, i32)],
    reg_owner: &mut [u32],
    reg_excess: &mut [i32],
    reg_head: &mut [u32],
    vert_next: &mut [u32],
    prop_heap: &mut RadixHeap<u32>,
) -> Result<(), WarpError> {
    if seeds.is_empty() {
        return Ok(());
    }
    let r_plus1 = r + 1;
    let mut max_ex = 0i32;
    for &(_, ex) in seeds {
        if ex > max_ex {
            max_ex = ex;
        }
    }
    prop_heap.clear();
    for &(v, ex) in seeds {
        prop_heap.push((max_ex - ex) as u32, v);
    }

    while let Some((inv_ex, u)) = prop_heap.pop_min() {
        let cur_ex = max_ex - (inv_ex as i32);
        let ui = u as usize;
        if reg_owner[ui] != r_plus1 || reg_excess[ui] != cur_ex {
            continue;
        }
        let bw = graph.bnd_weight_2x[ui];
        if bw != NO_BOUNDARY_W2X && cur_ex > bw {
            return Err(WarpError::CertificateInvalid);
        }
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        for e in &graph.adj[lo..hi] {
            let v = e.to();
            let vi = v as usize;
            let w_2x = e.w_2x;
            let ov = reg_owner[vi];
            if ov == r_plus1 {
                let cand = cur_ex - w_2x;
                if cand > reg_excess[vi] {
                    reg_excess[vi] = cand;
                    prop_heap.push((max_ex - cand) as u32, v);
                }
            } else if ov != 0 {
                if i64::from(cur_ex) + i64::from(reg_excess[vi]) > i64::from(w_2x) {
                    return Err(WarpError::CertificateInvalid);
                }
            } else if cur_ex >= w_2x {
                let cand = cur_ex - w_2x;
                reg_owner[vi] = r_plus1;
                reg_excess[vi] = cand;
                if !reg_head.is_empty() {
                    vert_next[vi] = reg_head[r as usize];
                    reg_head[r as usize] = v;
                }
                if cand > 0 {
                    prop_heap.push((max_ex - cand) as u32, v);
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_graph_sorted_and_consistent(g: &CsrGraph) {
        assert_eq!(g.dirty_row_total, 0);
        for u in 0..g.num_nodes {
            let ui = u as usize;
            assert_eq!(g.row_dirty_count[ui], 0);
            let lo = g.row_ptr[ui] as usize;
            let hi = g.row_ptr[ui + 1] as usize;
            for s in (lo + 1)..hi {
                let prev = (
                    g.adj[s - 1].w_2x,
                    g.adj[s - 1].to(),
                    g.adj_edge_id[s - 1],
                );
                let cur = (g.adj[s].w_2x, g.adj[s].to(), g.adj_edge_id[s]);
                assert!(prev <= cur);
            }
            for s in lo..hi {
                let rev = g.adj_rev_slot[s] as usize;
                assert_eq!(g.adj_rev_slot[rev], s as u32);
                let eid = g.adj_edge_id[s] as usize;
                let (eu, ev) = g.edge_endpoints[eid];
                if u == eu {
                    assert_eq!(g.edge_slots[eid].0, s as u32);
                    assert_eq!(g.adj[s].to(), ev);
                } else {
                    assert_eq!(u, ev);
                    assert_eq!(g.edge_slots[eid].1, s as u32);
                    assert_eq!(g.adj[s].to(), eu);
                }
            }
        }
    }

    #[test]
    fn unit_set_edge_weight_preserves_sorted_rows_and_backrefs() {
        let edges = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 10,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 20,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 3,
                weight: 30,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 15,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 5,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 25,
                obs_mask: 0,
            },
        ];
        let mut g = CsrGraph::build(4, &edges, &[]).expect("graph");
        assert_graph_sorted_and_consistent(&g);

        assert_eq!(g.set_edge_weight(0, 10).expect("noop"), 10);
        assert_graph_sorted_and_consistent(&g);

        for (eid, w) in [
            (2u32, 1u32),
            (0, 100),
            (3, 0),
            (4, 50),
            (5, 1),
            (2, 30),
            (3, 15),
            (0, 5),
        ] {
            g.set_edge_weight(eid, w).expect("set weight");
            assert_graph_sorted_and_consistent(&g);
            assert_eq!(g.edge_weight(eid), w);
        }

        let mut hub_edges = Vec::new();
        for i in 1..=40u32 {
            hub_edges.push(CsrEdgeInput {
                u: 0,
                v: i,
                weight: 41 - i,
                obs_mask: u64::from(i & 1),
            });
        }
        let mut hub = CsrGraph::build(41, &hub_edges, &[]).expect("hub");
        assert_graph_sorted_and_consistent(&hub);
        for eid in 0..40u32 {
            hub.set_edge_weight_raw_2x(eid, ((eid * 7) % 50) as i32 * 2);
            hub.mark_row_dirty(0);
        }
        hub.resort_row(0);
        assert_graph_sorted_and_consistent(&hub);
        hub.recompute_min_inc_w2x(0);
        assert_eq!(hub.min_inc_w2x[0], 0);
    }

    #[test]
    fn unit_min_inc_dirty_nodes_deduplicated_and_noop_clean() {
        let edges = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 2,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 4,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 10,
                obs_mask: 1,
            },
        ];
        let g = CsrGraph::build(3, &edges, &[]).expect("graph");
        let mut solver = CsrSolver::new(g, CsrSolverConfig::default());
        let defs = vec![NodeId(0), NodeId(2)];
        solver.solve(&defs).expect("solve");

        solver
            .reweight_and_repair_in_place(&[EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(0),
                new_weight: 2,
            }])
            .expect("noop repair");
        assert_eq!(solver.graph.dirty_row_total, 0);
        assert_eq!(solver.weight_undo_log.len(), 0);
        assert!(solver.min_inc_dirty_nodes.is_empty());

        for round in 0..80u32 {
            let w = if round % 2 == 0 { 8 } else { 1 };
            solver
                .reweight_and_repair_in_place(&[EdgeWeightUpdate {
                    target: EdgeWeightTarget::Edge(0),
                    new_weight: w,
                }])
                .expect("toggle repair");
            assert!(solver.min_inc_dirty_nodes.len() <= 2);
        }

        solver.commit_weights();
        assert_eq!(solver.weight_undo_log.len(), 0);
        assert!(solver.min_inc_dirty_nodes.is_empty());
        assert_graph_sorted_and_consistent(&solver.graph);
        assert!(solver.has_live_solution);
    }

    #[test]
    fn unit_extract_pair_edges_zero_weight_cycle_and_simple_path_cases() {
        let edges_pos_diamond = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 3,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 3,
                weight: 3,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 3,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 3,
                obs_mask: 0,
            },
        ];
        let g_pos = CsrGraph::build(4, &edges_pos_diamond, &[]).expect("pos diamond");
        let mut arena_pos = CsrArena::new(4);
        let mut out = Vec::new();
        extract_pair_edges(&g_pos, &mut arena_pos, 0, Some(3), 6, 1, &mut out).expect("pos obs");
        assert_eq!(out.len(), 2);
        assert!(arena_pos.dijk_scratch.as_ref().expect("scratch").hops.is_empty());

        let edges_trap = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 0,
                obs_mask: 0b01,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 0,
                obs_mask: 0b00,
            },
            CsrEdgeInput {
                u: 2,
                v: 0,
                weight: 0,
                obs_mask: 0b00,
            },
            CsrEdgeInput {
                u: 0,
                v: 3,
                weight: 5,
                obs_mask: 0b00,
            },
        ];
        let g_trap = CsrGraph::build(4, &edges_trap, &[]).expect("trap");
        let mut arena_trap = CsrArena::new(4);
        out.clear();
        assert_eq!(
            extract_pair_edges(&g_trap, &mut arena_trap, 0, Some(3), 5, 0b10, &mut out),
            Err(WarpError::CertificateInvalid)
        );
        assert!(out.is_empty());

        extract_pair_edges(&g_trap, &mut arena_trap, 0, Some(3), 5, 0b01, &mut out)
            .expect("tier4 cycle obs");
        assert_eq!(out.len(), 4);
        let mut trap_obs = 0u64;
        let mut trap_seen = HashSet::new();
        for &me in &out {
            let CsrMatchedEdge::Edge(eid) = me else {
                panic!("expected edge");
            };
            assert!(trap_seen.insert(eid));
            trap_obs ^= g_trap.edge_obs_mask(eid);
        }
        assert_eq!(trap_obs, 0b01);

        let edges_bridge_cancel = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 5,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 0,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 3,
                v: 4,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 4,
                v: 2,
                weight: 0,
                obs_mask: 0,
            },
        ];
        let g_bc = CsrGraph::build(5, &edges_bridge_cancel, &[]).expect("bridge cancel");
        let mut arena_bc = CsrArena::new(5);
        out.clear();
        extract_pair_edges(&g_bc, &mut arena_bc, 0, Some(1), 5, 1, &mut out)
            .expect("xor canceled bridge");
        assert!(!out.contains(&CsrMatchedEdge::Edge(1)));
        let mut bc_obs = 0u64;
        let mut bc_w = 0u32;
        let mut bc_seen = HashSet::new();
        for &me in &out {
            let CsrMatchedEdge::Edge(eid) = me else {
                panic!("expected edge");
            };
            assert!(bc_seen.insert(eid));
            bc_obs ^= g_bc.edge_obs_mask(eid);
            bc_w += g_bc.edge_weight(eid);
        }
        assert_eq!(bc_obs, 1);
        assert_eq!(bc_w, 5);

        let edges_case_a = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 0,
                obs_mask: 0b01,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 0,
                obs_mask: 0b10,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 0,
                obs_mask: 0b00,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 0,
                obs_mask: 0b00,
            },
        ];
        let g_a = CsrGraph::build(4, &edges_case_a, &[]).expect("case_a");
        let mut arena_a = CsrArena::new(4);
        out.clear();
        extract_pair_edges(&g_a, &mut arena_a, 0, Some(3), 0, 0b11, &mut out).expect("simple path");
        assert_eq!(out.len(), 3);
        let mut obs = 0u64;
        let mut seen_eids = HashSet::new();
        for &me in &out {
            let CsrMatchedEdge::Edge(eid) = me else {
                panic!("expected edge");
            };
            assert!(seen_eids.insert(eid));
            obs ^= g_a.edge_obs_mask(eid);
        }
        assert_eq!(obs, 0b11);

        let edges_case_b = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 3,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 0,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 3,
                v: 1,
                weight: 0,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 1,
                v: 4,
                weight: 0,
                obs_mask: 0,
            },
        ];
        let g_b = CsrGraph::build(5, &edges_case_b, &[]).expect("case_b");
        let mut arena_b = CsrArena::new(5);
        out.clear();
        extract_pair_edges(&g_b, &mut arena_b, 0, Some(4), 0, 1, &mut out).expect("dfs simple");
        let mut obs_b = 0u64;
        let mut deg = [0u32; 5];
        for &me in &out {
            let CsrMatchedEdge::Edge(eid) = me else {
                panic!("expected edge");
            };
            let (eu, ev) = g_b.edge_endpoints(eid);
            deg[eu as usize] += 1;
            deg[ev as usize] += 1;
            obs_b ^= g_b.edge_obs_mask(eid);
        }
        assert_eq!(obs_b, 1);
        assert_eq!(deg[0], 1);
        assert_eq!(deg[4], 1);
        for d in deg.iter().take(4).skip(1) {
            assert!(*d == 0 || *d == 2);
        }
    }

    #[test]
    fn unit_obs_zero_dfs_limit_falls_through_to_unrestricted_xor_cancel() {
        let diamonds = 22u32;
        let mut edges = Vec::new();
        for i in 0..diamonds {
            let start = i * 3;
            let top = start + 1;
            let bot = start + 2;
            let end = start + 3;
            edges.push(CsrEdgeInput {
                u: start,
                v: top,
                weight: 0,
                obs_mask: 0,
            });
            edges.push(CsrEdgeInput {
                u: top,
                v: end,
                weight: 0,
                obs_mask: 0,
            });
            edges.push(CsrEdgeInput {
                u: start,
                v: bot,
                weight: 0,
                obs_mask: 0,
            });
            edges.push(CsrEdgeInput {
                u: bot,
                v: end,
                weight: 0,
                obs_mask: 0,
            });
        }
        let v = diamonds * 3;
        let a = v + 1;
        let b = v + 2;
        edges.push(CsrEdgeInput {
            u: v,
            v: a,
            weight: 0,
            obs_mask: 0,
        });
        edges.push(CsrEdgeInput {
            u: a,
            v: b,
            weight: 0,
            obs_mask: 1,
        });
        edges.push(CsrEdgeInput {
            u: b,
            v,
            weight: 0,
            obs_mask: 0,
        });
        let g = CsrGraph::build(v + 3, &edges, &[]).expect("22-diamond graph");
        let mut arena = CsrArena::new((v + 3) as usize);
        let mut out = Vec::new();
        extract_pair_edges(&g, &mut arena, 0, Some(v), 0, 1, &mut out)
            .expect("xor-cancel fallback recovers witness after dfs step cap");
        let mut obs = 0u64;
        let mut total_w = 0u64;
        for &me in &out {
            let CsrMatchedEdge::Edge(eid) = me else {
                panic!("expected edge");
            };
            obs ^= g.edge_obs_mask(eid);
            total_w += u64::from(g.edge_weight(eid));
        }
        assert_eq!(obs, 1);
        assert_eq!(total_w, 0);
    }

    #[test]
    fn unit_augment_two_trees_skips_dead_cross_tree_and_final_notifications() {
        let edges = vec![
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 3,
                weight: 2,
                obs_mask: 0,
            },
        ];
        let g = CsrGraph::build(4, &edges, &[]).expect("graph");
        let mut arena = CsrArena::new(4);
        let cfg = CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: true,
        };
        let defs = vec![NodeId(0), NodeId(3)];
        let stats_untimed =
            run_fresh_solve_with_arena::<false>(&g, &cfg, &mut arena, &defs).expect("solve");
        assert_eq!(stats_untimed.elapsed_ns, 0);
        assert!(arena.dijk_scratch.is_none());
        assert!(arena.requeue_regions.is_empty());

        let edges_4 = vec![
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 3,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 2,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 0,
                v: 3,
                weight: 4,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 1,
                v: 2,
                weight: 4,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 4,
                v: 2,
                weight: 6,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 5,
                v: 3,
                weight: 6,
                obs_mask: 0,
            },
            CsrEdgeInput {
                u: 4,
                v: 5,
                weight: 100,
                obs_mask: 0,
            },
        ];
        let g4 = CsrGraph::build(6, &edges_4, &[]).expect("g4");
        let mut a4 = CsrArena::new(6);
        let defs4 = vec![NodeId(0), NodeId(1), NodeId(4), NodeId(5)];
        run_fresh_solve_with_arena::<true>(&g4, &cfg, &mut a4, &defs4).expect("solve 4");
        let (pairs, total_w, _obs) = extract_matching(&mut a4).expect("extract 4");
        assert_eq!(pairs.len(), 2);
        assert_eq!(total_w, 16);

        let mut a_direct = CsrArena::new(6);
        for (i, &d) in defs4.iter().enumerate() {
            let r = i as u32;
            a_direct.push_region(d.0, STATE_PLUS, 0, d.0, r);
            a_direct.tree_head.push(NONE_U32);
            a_direct.add_to_tree_list(r, r);
            a_direct.nodes_hot[d.0 as usize] = NodeHot {
                top_owner: r,
                frozen_excess: 0,
            };
            a_direct.nodes_cold[d.0 as usize].owner = r;
            a_direct.nodes_cold[d.0 as usize].source_leaf = r;
            a_direct.num_defects = r + 1;
        }
        a_direct.event_queue.clear();
        augment_two_trees(&g4, &mut a_direct, 0, 0, 1, 1, 0, 0, true);
        assert_eq!(a_direct.event_queue.len(), 0);
    }

    #[test]
    fn unit_dead_pool_entries_triggers_compaction_and_shrinks_capacity() {
        let mut arena = CsrArena::new(500);
        for i in 0..300u32 {
            arena.push_region(i, STATE_FROZEN, 0, i, NONE_TREE);
            arena.nodes_hot[i as usize] = NodeHot {
                top_owner: i,
                frozen_excess: 0,
            };
            arena.nodes_cold[i as usize].owner = i;
            arena.nodes_cold[i as usize].source_leaf = i;
            arena.num_defects = i + 1;
        }
        for round in 0..20usize {
            let b = arena.push_region(NONE_U32, STATE_FROZEN, 0, NONE_U32, NONE_TREE);
            let bi = b as usize;
            let start = arena.blossom_children_pool.len() as u32;
            let cycle_len = 255usize;
            for k in 0..cycle_len {
                let c = (k % 255) as u32;
                arena.blossom_children_pool.push(c);
                arena.blossom_edges_pool.push((c, ((k + 1) % 255) as u32));
                arena.blossom_edges_obs_pool.push(0);
            }
            arena.set_blossom_span(b, (start, cycle_len as u32));
            arena.live_pool_entries += cycle_len;
            if round < 19 {
                arena.regions_hot[bi].set_state(STATE_DEAD);
                arena.dead_blossoms += 1;
                arena.dead_pool_entries += cycle_len;
                arena.live_pool_entries -= cycle_len;
            } else {
                for k in 0..cycle_len {
                    let c = k as u32;
                    arena.regions_hot[k].set_state(STATE_ABSORBED);
                    arena.regions_cold[k].parent_blossom = b;
                    arena.regions_cold[k].uf_top = b;
                    arena.leaf_blossom_touched[k] = 1;
                    arena.blossom_touched_leaves.push(c);
                }
            }
        }
        assert!(arena.dead_blossoms < 64);
        assert!(arena.dead_pool_entries >= 4000);
        arena.blossom_children_pool.reserve(25_000);
        assert!(arena.blossom_children_pool.capacity() >= 25_000);
        arena.maybe_compact_dead_blossoms();
        assert_eq!(arena.dead_blossoms, 0);
        assert_eq!(arena.dead_pool_entries, 0);
        assert_eq!(arena.regions_hot.len(), arena.regions_cold.len());
        assert_eq!(arena.blossom_children_pool.len(), 255);
        assert!(arena.blossom_children_pool.capacity() <= 8192);
    }
}
