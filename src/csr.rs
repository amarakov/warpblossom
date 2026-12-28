use crate::arena::{BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_MINUS, STATE_PLUS};
use crate::radix_heap::{EventRadixHeap, RadixHeap};
use crate::types::{BlossomDualEntry, BlossomId, NodeId, WarpError};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

pub const NO_BOUNDARY_W2X: i32 = i32::MAX;
pub const MAX_CSR_WEIGHT: u32 = (i32::MAX as u32) / 8;
const BOUNDARY_SLOT: u32 = 0x7FFF_FFFF;
const SLOT_MASK: u64 = 0x7FFF_FFFF;
const GEN_MASK: u32 = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AdjEntry {
    to: u32,
    w_2x: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NodeSlot {
    top_owner: u32,
    frozen_excess: i32,
    source_leaf: u32,
    vert_next: u32,
    pred_obs: u64,
    defect_region: u32,
    owner: u32,
}

impl NodeSlot {
    #[inline]
    const fn empty() -> Self {
        Self {
            top_owner: NONE_U32,
            frozen_excess: 0,
            source_leaf: NONE_U32,
            vert_next: NONE_U32,
            pred_obs: 0,
            defect_region: NONE_U32,
            owner: NONE_U32,
        }
    }

    #[inline]
    fn clear_ownership(&mut self) {
        self.top_owner = NONE_U32;
        self.owner = NONE_U32;
        self.source_leaf = NONE_U32;
        self.vert_next = NONE_U32;
        self.frozen_excess = 0;
        self.pred_obs = 0;
    }
}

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
    bnd_weight_2x: Vec<i32>,
    bnd_obs: Vec<u64>,
    min_inc_w2x: Vec<i32>,
    has_any_boundary: bool,
}

impl CsrGraph {
    pub fn build(
        num_nodes: u32,
        edges: &[CsrEdgeInput],
        boundaries: &[CsrBoundaryInput],
    ) -> Result<Self, WarpError> {
        let n = num_nodes as usize;
        let m = edges.len();
        if m > (BOUNDARY_SLOT as usize) / 2 {
            return Err(WarpError::WeightOverflow);
        }

        let mut deg = vec![0u32; n];
        for e in edges {
            if e.u >= num_nodes || e.v >= num_nodes || e.u == e.v {
                return Err(WarpError::OutOfBoundsNode);
            }
            if e.weight > MAX_CSR_WEIGHT {
                return Err(WarpError::WeightOverflow);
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
        let mut cursor = row_ptr[..n].to_vec();

        let mut edge_endpoints = Vec::with_capacity(m);
        let mut edge_obs = Vec::with_capacity(m);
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
            edge_obs.push(e.obs_mask);
        }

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
                adj.push(AdjEntry { to, w_2x: w2 });
                adj_edge_id.push(eid);
                if w2 < min_w {
                    min_w = w2;
                }
                let ei = eid as usize;
                let (eu, _ev) = edge_endpoints[ei];
                if u as u32 == eu {
                    edge_slots[ei].0 = slot as u32;
                } else {
                    edge_slots[ei].1 = slot as u32;
                }
            }
            min_inc_w2x[u] = min_w;
        }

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
            bnd_weight_2x,
            bnd_obs,
            min_inc_w2x,
            has_any_boundary,
        })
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
        self.edge_obs[edge_id as usize]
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
        for entry in &self.adj[lo..hi] {
            if entry.w_2x < min_w {
                min_w = entry.w_2x;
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
        self.adj[su as usize].w_2x = w2;
        self.adj[sv as usize].w_2x = w2;
        let (u, v) = self.edge_endpoints[ei];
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

#[derive(Debug)]
struct CsrArena {
    num_defects: u32,
    nodes: Vec<NodeSlot>,
    leaf_node: Vec<u32>,
    parent_blossom: Vec<u32>,
    state: Vec<u8>,
    radius_offset: Vec<i64>,
    owned_head: Vec<u32>,
    match_region: Vec<u32>,
    match_my_leaf: Vec<u32>,
    match_peer_leaf: Vec<u32>,
    match_obs: Vec<u64>,
    tree_id: Vec<u32>,
    tree_parent: Vec<u32>,
    parent_my_leaf: Vec<u32>,
    parent_peer_leaf: Vec<u32>,
    parent_obs: Vec<u64>,
    tree_next: Vec<u32>,
    in_tree_list: Vec<u32>,
    shrink_gen: Vec<u32>,
    lca_stamp: Vec<u32>,
    lca_epoch: u32,
    peel_stamp: Vec<u32>,
    peel_epoch: u32,
    blossom_span: Vec<(u32, u32)>,
    blossom_children_pool: Vec<u32>,
    blossom_edges_pool: Vec<(u32, u32)>,
    blossom_edges_obs_pool: Vec<u64>,
    tree_root_region: Vec<u32>,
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
    anc_scratch: Vec<u32>,
    unpack_stack: Vec<u32>,
    peel_list: Vec<u32>,
    kept_mates: Vec<u32>,
    retained_mates: Vec<u32>,
    released_leaves: Vec<u32>,
    event_queue: EventRadixHeap,
    dijk_dist: Vec<u64>,
    dijk_prev_v: Vec<u32>,
    dijk_prev_eid: Vec<u32>,
    dijk_touched: Vec<u32>,
    dijk_heap: RadixHeap<u32>,
}

impl CsrArena {
    fn new(num_nodes: usize) -> Self {
        Self {
            num_defects: 0,
            nodes: vec![NodeSlot::empty(); num_nodes],
            leaf_node: Vec::new(),
            parent_blossom: Vec::new(),
            state: Vec::new(),
            radius_offset: Vec::new(),
            owned_head: Vec::new(),
            match_region: Vec::new(),
            match_my_leaf: Vec::new(),
            match_peer_leaf: Vec::new(),
            match_obs: Vec::new(),
            tree_id: Vec::new(),
            tree_parent: Vec::new(),
            parent_my_leaf: Vec::new(),
            parent_peer_leaf: Vec::new(),
            parent_obs: Vec::new(),
            tree_next: Vec::new(),
            in_tree_list: Vec::new(),
            shrink_gen: Vec::new(),
            lca_stamp: Vec::new(),
            lca_epoch: 0,
            peel_stamp: Vec::new(),
            peel_epoch: 0,
            blossom_span: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            blossom_edges_obs_pool: Vec::new(),
            tree_root_region: Vec::new(),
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
            anc_scratch: Vec::new(),
            unpack_stack: Vec::new(),
            peel_list: Vec::new(),
            kept_mates: Vec::new(),
            retained_mates: Vec::new(),
            released_leaves: Vec::new(),
            event_queue: EventRadixHeap::new(),
            dijk_dist: vec![u64::MAX; num_nodes],
            dijk_prev_v: vec![NONE_U32; num_nodes],
            dijk_prev_eid: vec![NONE_U32; num_nodes],
            dijk_touched: Vec::new(),
            dijk_heap: RadixHeap::new(),
        }
    }

    fn clear_previous_solve(&mut self) {
        for r in 0..self.owned_head.len() {
            let mut v = self.owned_head[r];
            while v != NONE_U32 {
                let slot = &mut self.nodes[v as usize];
                let next = slot.vert_next;
                slot.clear_ownership();
                v = next;
            }
        }
        for r in 0..(self.num_defects as usize) {
            let d = self.leaf_node[r] as usize;
            self.nodes[d].defect_region = NONE_U32;
        }
        self.num_defects = 0;
        self.leaf_node.clear();
        self.parent_blossom.clear();
        self.state.clear();
        self.radius_offset.clear();
        self.owned_head.clear();
        self.match_region.clear();
        self.match_my_leaf.clear();
        self.match_peer_leaf.clear();
        self.match_obs.clear();
        self.tree_id.clear();
        self.tree_parent.clear();
        self.parent_my_leaf.clear();
        self.parent_peer_leaf.clear();
        self.parent_obs.clear();
        self.tree_next.clear();
        self.in_tree_list.clear();
        self.shrink_gen.clear();
        self.lca_stamp.clear();
        self.lca_epoch = 0;
        self.peel_stamp.clear();
        self.peel_epoch = 0;
        self.blossom_span.clear();
        self.blossom_children_pool.clear();
        self.blossom_edges_pool.clear();
        self.blossom_edges_obs_pool.clear();
        self.tree_root_region.clear();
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
        self.anc_scratch.clear();
        self.unpack_stack.clear();
        self.peel_list.clear();
        self.kept_mates.clear();
        self.retained_mates.clear();
        self.released_leaves.clear();
        self.event_queue.clear();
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
        let id = self.state.len() as u32;
        self.leaf_node.push(leaf);
        self.parent_blossom.push(NONE_U32);
        self.state.push(init_state);
        self.radius_offset.push(init_radius_offset);
        self.owned_head.push(init_owned_head);
        self.match_region.push(NONE_U32);
        self.match_my_leaf.push(NONE_U32);
        self.match_peer_leaf.push(NONE_U32);
        self.match_obs.push(0);
        self.tree_id.push(init_tree_id);
        self.tree_parent.push(NONE_U32);
        self.parent_my_leaf.push(NONE_U32);
        self.parent_peer_leaf.push(NONE_U32);
        self.parent_obs.push(0);
        self.tree_next.push(NONE_U32);
        self.in_tree_list.push(NONE_U32);
        self.shrink_gen.push(0);
        self.lca_stamp.push(0);
        self.peel_stamp.push(0);
        self.blossom_span.push((0, 0));
        id
    }

    #[inline]
    fn current_radius(&self, r: u32, time: i64) -> i64 {
        let ri = r as usize;
        match self.state[ri] {
            STATE_PLUS => self.radius_offset[ri] + time,
            STATE_MINUS => self.radius_offset[ri] - time,
            _ => self.radius_offset[ri],
        }
    }

    #[inline]
    fn vertex_excess(&self, v: u32, time: i64) -> i64 {
        let node = &self.nodes[v as usize];
        let top = node.top_owner;
        if top == NONE_U32 {
            return 0;
        }
        i64::from(node.frozen_excess) + self.current_radius(top, time)
    }

    #[inline]
    fn set_region_state(&mut self, r: u32, new_state: u8, time: i64) {
        let ri = r as usize;
        let cur_r = self.current_radius(r, time);
        self.state[ri] = new_state;
        self.radius_offset[ri] = match new_state {
            STATE_PLUS => cur_r - time,
            STATE_MINUS => cur_r + time,
            _ => cur_r,
        };
        self.shrink_gen[ri] = (self.shrink_gen[ri].wrapping_add(1)) & GEN_MASK;
    }

    #[inline]
    fn add_to_tree_list(&mut self, tid: u32, r: u32) {
        let ri = r as usize;
        if self.in_tree_list[ri] == tid {
            return;
        }
        let ti = tid as usize;
        self.tree_next[ri] = self.tree_head[ti];
        self.tree_head[ti] = r;
        self.in_tree_list[ri] = tid;
    }

    #[inline]
    fn direct_child_containing(&self, blossom: u32, leaf: u32) -> u32 {
        let mut cur = leaf;
        loop {
            let p = self.parent_blossom[cur as usize];
            debug_assert!(p != NONE_U32);
            if p == blossom {
                return cur;
            }
            cur = p;
        }
    }

    #[inline]
    fn tree_parent_top(&self, r: u32) -> u32 {
        let p = self.tree_parent[r as usize];
        if p == NONE_U32 {
            return NONE_U32;
        }
        let peer_leaf = self.parent_peer_leaf[r as usize];
        let peer_node = self.leaf_node[peer_leaf as usize];
        self.nodes[peer_node as usize].top_owner
    }

    #[inline]
    fn next_lca_epoch(&mut self) -> u32 {
        self.lca_epoch = self.lca_epoch.wrapping_add(1);
        if self.lca_epoch == 0 {
            self.lca_stamp.fill(0);
            self.lca_epoch = 1;
        }
        self.lca_epoch
    }

    #[inline]
    fn next_peel_epoch(&mut self) -> u32 {
        self.peel_epoch = self.peel_epoch.wrapping_add(1);
        if self.peel_epoch == 0 {
            self.peel_stamp.fill(0);
            self.peel_epoch = 1;
        }
        self.peel_epoch
    }

    #[inline]
    fn region_sample_leaf_node(&self, r: u32) -> u32 {
        let mut cur = r;
        while cur >= self.num_defects {
            let (s, _l) = self.blossom_span[cur as usize];
            cur = self.blossom_children_pool[s as usize];
        }
        self.leaf_node[cur as usize]
    }

    #[inline]
    fn shrink_frozen_leaf_radius_in_place(&mut self, r: u32, new_radius: i64) {
        let ri = r as usize;
        let leaf_v = self.leaf_node[ri];
        loop {
            let head = self.owned_head[ri];
            if head == NONE_U32 || head == leaf_v {
                break;
            }
            let hi = head as usize;
            if i64::from(self.nodes[hi].frozen_excess) + new_radius >= 0 {
                break;
            }
            let next = self.nodes[hi].vert_next;
            self.owned_head[ri] = next;
            self.nodes[hi].clear_ownership();
        }
        self.radius_offset[ri] = new_radius;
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
            defect_scratch: Vec::new(),
            has_live_solution: false,
        }
    }

    #[inline]
    fn flush_min_inc_dirty(&mut self) {
        for u in self.min_inc_dirty_nodes.drain(..) {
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
                        return Err(WarpError::OutOfBoundsNode);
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
                let (u, v) = self.graph.edge_endpoints[eid as usize];
                let old_min_u = self.graph.min_inc_w2x[u as usize];
                let old_min_v = self.graph.min_inc_w2x[v as usize];
                let old_w2x = self.graph.set_edge_weight_raw_2x(eid, new_w2x);
                self.weight_undo_log.push(WeightUndoEntry {
                    target,
                    old_w2x,
                    old_min_u,
                    old_min_v,
                    old_has_any_boundary,
                });
                if new_w2x != old_w2x {
                    if new_w2x < old_min_u {
                        self.graph.min_inc_w2x[u as usize] = new_w2x;
                    } else if old_w2x == old_min_u && new_w2x > old_w2x {
                        self.min_inc_dirty_nodes.push(u);
                    }
                    if new_w2x < old_min_v {
                        self.graph.min_inc_w2x[v as usize] = new_w2x;
                    } else if old_w2x == old_min_v && new_w2x > old_w2x {
                        self.min_inc_dirty_nodes.push(v);
                    }
                }
                old_w2x
            }
            EdgeWeightTarget::Boundary(u) => {
                let old_min_u = self.graph.min_inc_w2x[u as usize];
                let old_w2x = self.graph.set_boundary_weight_raw_2x(u, new_w2x);
                self.weight_undo_log.push(WeightUndoEntry {
                    target,
                    old_w2x,
                    old_min_u,
                    old_min_v: NO_BOUNDARY_W2X,
                    old_has_any_boundary,
                });
                if new_w2x != old_w2x {
                    if new_w2x < old_min_u {
                        self.graph.min_inc_w2x[u as usize] = new_w2x;
                    } else if old_w2x == old_min_u && new_w2x > old_w2x {
                        self.min_inc_dirty_nodes.push(u);
                    }
                }
                old_w2x
            }
        }
    }

    #[inline]
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    #[inline]
    pub fn graph_mut(&mut self) -> &mut CsrGraph {
        self.flush_min_inc_dirty();
        self.weight_undo_log.clear();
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
        self.validate_updates(updates)?;
        self.has_live_solution = false;
        for &upd in updates {
            let new_w2x = (upd.new_weight as i32) * 2;
            self.apply_raw_weight_update_logged(upd.target, new_w2x);
        }
        Ok(())
    }

    pub fn revert_weights(&mut self) {
        while let Some(entry) = self.weight_undo_log.pop() {
            match entry.target {
                EdgeWeightTarget::Edge(eid) => {
                    self.graph.set_edge_weight_raw_2x(eid, entry.old_w2x);
                    let (u, v) = self.graph.edge_endpoints[eid as usize];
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
        self.min_inc_dirty_nodes.clear();
        self.has_live_solution = false;
    }

    fn run_fresh_solve(&mut self, defects: &[NodeId]) -> Result<CsrSolveStats, WarpError> {
        let start_instant = Instant::now();
        self.flush_min_inc_dirty();
        self.arena.clear_previous_solve();
        self.has_live_solution = false;

        let n_nodes = self.graph.num_nodes;
        if !self.graph.has_any_boundary && (defects.len() & 1) != 0 {
            return Err(WarpError::OddDefectCount);
        }

        let n_def = defects.len();
        let mut stats = CsrSolveStats {
            num_nodes: n_nodes,
            num_defects: n_def as u32,
            ..CsrSolveStats::default()
        };

        if n_def == 0 {
            self.has_live_solution = true;
            stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
            return Ok(stats);
        }

        for (idx, &d) in defects.iter().enumerate() {
            if d.0 >= n_nodes {
                self.arena.clear_previous_solve();
                return Err(WarpError::OutOfBoundsNode);
            }
            let di = d.0 as usize;
            if self.arena.nodes[di].defect_region != NONE_U32 {
                self.arena.clear_previous_solve();
                return Err(WarpError::DuplicateDefect);
            }
            let r = idx as u32;
            self.arena.push_region(d.0, STATE_PLUS, 0, d.0, NONE_U32);
            let slot = &mut self.arena.nodes[di];
            slot.defect_region = r;
            slot.top_owner = r;
            slot.owner = r;
            slot.source_leaf = r;
            slot.vert_next = NONE_U32;
            slot.frozen_excess = 0;
            slot.pred_obs = 0;
            self.arena.num_defects = r + 1;
        }

        if self.config.enable_min_edge_prematch {
            let (p_pairs, p_bnd) = prematch_csr(&self.graph, &mut self.arena);
            stats.prematched_pairs = p_pairs;
            stats.prematched_boundary = p_bnd;
        }

        let mut unmatched_trees = 0u32;
        for r in 0..(n_def as u32) {
            if self.arena.match_region[r as usize] == NONE_U32 {
                let tid = self.arena.tree_root_region.len() as u32;
                self.arena.tree_root_region.push(r);
                self.arena.tree_head.push(NONE_U32);
                self.arena.tree_id[r as usize] = tid;
                self.arena.add_to_tree_list(tid, r);
                unmatched_trees += 1;
            }
        }

        for r in 0..(n_def as u32) {
            if self.arena.state[r as usize] == STATE_PLUS {
                let u = self.arena.leaf_node[r as usize];
                schedule_outgoing_vertex(&self.graph, &mut self.arena, u, 0);
            }
        }

        run_blossom_loop(&self.graph, &mut self.arena, unmatched_trees, &mut stats)?;
        self.has_live_solution = true;
        stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
        Ok(stats)
    }

    pub fn solve(&mut self, defects: &[NodeId]) -> Result<CsrMatchingSolution, WarpError> {
        let stats = self.run_fresh_solve(defects)?;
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
        let _stats = self.run_fresh_solve(defects)?;
        let (total_weight, obs_mask) = extract_weight_and_obs(&mut self.arena);
        Ok((total_weight, obs_mask))
    }

    pub fn solve_weight_and_obs_dense_u8(
        &mut self,
        syndrome: &[u8],
    ) -> Result<(u64, u64), WarpError> {
        let n_nodes = self.graph.num_nodes as usize;
        if syndrome.len() > n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        let mut scratch = std::mem::take(&mut self.defect_scratch);
        scratch.clear();
        let chunks = syndrome.chunks_exact(8);
        let rem = chunks.remainder();
        let mut base = 0usize;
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
        let res = self.solve_weight_and_obs(&scratch);
        self.defect_scratch = scratch;
        res
    }

    pub fn solve_weight_and_obs_bitpacked(
        &mut self,
        packed: &[u8],
    ) -> Result<(u64, u64), WarpError> {
        let n_nodes = self.graph.num_nodes as usize;
        let mut scratch = std::mem::take(&mut self.defect_scratch);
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
                    self.defect_scratch = scratch;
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
                    self.defect_scratch = scratch;
                    return Err(WarpError::OutOfBoundsNode);
                }
                scratch.push(NodeId(idx as u32));
                b &= b - 1;
            }
            base += 8;
        }
        let res = self.solve_weight_and_obs(&scratch);
        self.defect_scratch = scratch;
        res
    }

    pub fn solve_with_certificate(
        &mut self,
        defects: &[NodeId],
    ) -> Result<(CsrMatchingSolution, CsrDualCertificate), WarpError> {
        let stats = self.run_fresh_solve(defects)?;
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
        if !self.has_live_solution {
            return Err(WarpError::CertificateInvalid);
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
        let start_instant = Instant::now();
        if !self.has_live_solution {
            return Err(WarpError::CertificateInvalid);
        }
        self.validate_updates(updates)?;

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
                    let ru = self.arena.nodes[u as usize].top_owner;
                    let rv = self.arena.nodes[v as usize].top_owner;
                    if new_w2x < old_w2x {
                        if ru == NONE_U32 && rv == NONE_U32 {
                            continue;
                        }
                        let ex_u = self.arena.vertex_excess(u, 0);
                        let ex_v = self.arena.vertex_excess(v, 0);
                        if ru != rv {
                            if ex_u + ex_v > new_w2x_i64 {
                                if ru != NONE_U32
                                    && rv != NONE_U32
                                    && ru < n_def
                                    && rv < n_def
                                    && self.arena.match_region[ru as usize] == rv
                                    && self.arena.leaf_node[ru as usize] == u
                                    && self.arena.leaf_node[rv as usize] == v
                                    && self.arena.peel_stamp[ru as usize] != epoch
                                    && self.arena.peel_stamp[rv as usize] != epoch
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
                                    let obs = self.graph.edge_obs[eid as usize];
                                    self.arena.match_obs[ru as usize] = obs;
                                    self.arena.match_obs[rv as usize] = obs;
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
                            let ex_u = self.arena.vertex_excess(u, 0);
                            let ex_v = self.arena.vertex_excess(v, 0);
                            if ex_u + ex_v >= old_w2x_i64 {
                                wstats.violated_updates += 1;
                                mark_peel_region(&mut self.arena, ru, epoch);
                                mark_peel_region(&mut self.arena, rv, epoch);
                            }
                        }
                    } else if ru != NONE_U32 {
                        let ex_u = self.arena.vertex_excess(u, 0);
                        if ex_u >= old_w2x_i64 {
                            wstats.violated_updates += 1;
                            mark_peel_region(&mut self.arena, ru, epoch);
                        }
                    } else if rv != NONE_U32 {
                        let ex_v = self.arena.vertex_excess(v, 0);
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
                    let ru = self.arena.nodes[u as usize].top_owner;
                    if ru == NONE_U32 {
                        continue;
                    }
                    let ex_u = self.arena.vertex_excess(u, 0);
                    if new_w2x < old_w2x {
                        if ex_u > new_w2x_i64 {
                            if ru < n_def
                                && self.arena.match_region[ru as usize] == BOUNDARY_SENTINEL
                                && self.arena.leaf_node[ru as usize] == u
                                && self.arena.peel_stamp[ru as usize] != epoch
                            {
                                self.arena
                                    .shrink_frozen_leaf_radius_in_place(ru, new_w2x_i64);
                                self.arena.match_obs[ru as usize] = self.graph.bnd_obs[u as usize];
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
            let m = self.arena.match_region[r as usize];
            if m != NONE_U32
                && m != BOUNDARY_SENTINEL
                && self.arena.peel_stamp[m as usize] != epoch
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
            if self.arena.state[mi] == STATE_DEAD || self.arena.match_region[mi] == NONE_U32 {
                continue;
            }
            self.arena.match_region[mi] = NONE_U32;
            self.arena.match_my_leaf[mi] = NONE_U32;
            self.arena.match_peer_leaf[mi] = NONE_U32;
            self.arena.match_obs[mi] = 0;
            self.arena.tree_id[mi] = NONE_U32;
            self.arena.tree_parent[mi] = NONE_U32;

            let sample_v = self.arena.region_sample_leaf_node(m);
            let parity = self.arena.vertex_excess(sample_v, 0) & 1;
            if parity != 0 {
                if self.arena.radius_offset[mi] >= 1 {
                    let leaf_v = self.arena.leaf_node[mi];
                    loop {
                        let head = self.arena.owned_head[mi];
                        if head == NONE_U32
                            || head == leaf_v
                            || self.arena.vertex_excess(head, 0) != 0
                        {
                            break;
                        }
                        let hi = head as usize;
                        self.arena.owned_head[mi] = self.arena.nodes[hi].vert_next;
                        self.arena.nodes[hi].clear_ownership();
                    }
                    self.arena.radius_offset[mi] -= 1;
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
            let d = self.arena.leaf_node[li];
            let di = d as usize;
            self.arena.parent_blossom[li] = NONE_U32;
            self.arena.state[li] = STATE_PLUS;
            self.arena.radius_offset[li] = 0;
            self.arena.owned_head[li] = d;
            self.arena.match_region[li] = NONE_U32;
            self.arena.match_my_leaf[li] = NONE_U32;
            self.arena.match_peer_leaf[li] = NONE_U32;
            self.arena.match_obs[li] = 0;
            self.arena.tree_id[li] = NONE_U32;
            self.arena.tree_parent[li] = NONE_U32;
            self.arena.in_tree_list[li] = NONE_U32;
            self.arena.tree_next[li] = NONE_U32;
            let slot = &mut self.arena.nodes[di];
            slot.top_owner = leaf;
            slot.owner = leaf;
            slot.source_leaf = leaf;
            slot.vert_next = NONE_U32;
            slot.frozen_excess = 0;
            slot.pred_obs = 0;
        }

        if self.config.enable_min_edge_prematch && n_rel >= 2 {
            prematch_released_leaves(&self.graph, &mut self.arena, n_rel);
        }

        self.arena.event_queue.clear();
        self.arena.tree_root_region.clear();
        self.arena.tree_head.clear();

        let mut unmatched_trees = 0u32;
        for idx in 0..n_rel {
            let root = self.arena.released_leaves[idx];
            if self.arena.match_region[root as usize] != NONE_U32 {
                continue;
            }
            let tid = self.arena.tree_root_region.len() as u32;
            self.arena.tree_root_region.push(root);
            self.arena.tree_head.push(NONE_U32);
            self.arena.tree_id[root as usize] = tid;
            self.arena.add_to_tree_list(tid, root);
            unmatched_trees += 1;
        }
        let n_ret_mates = self.arena.retained_mates.len();
        for idx in 0..n_ret_mates {
            let root = self.arena.retained_mates[idx];
            if self.arena.match_region[root as usize] != NONE_U32 {
                continue;
            }
            let tid = self.arena.tree_root_region.len() as u32;
            self.arena.tree_root_region.push(root);
            self.arena.tree_head.push(NONE_U32);
            self.arena.tree_id[root as usize] = tid;
            self.arena.add_to_tree_list(tid, root);
            unmatched_trees += 1;
        }

        for idx in 0..n_rel {
            let root = self.arena.released_leaves[idx];
            if self.arena.state[root as usize] != STATE_PLUS {
                continue;
            }
            let u = self.arena.leaf_node[root as usize];
            schedule_outgoing_vertex(&self.graph, &mut self.arena, u, 0);
        }
        for idx in 0..n_ret_mates {
            let root = self.arena.retained_mates[idx];
            if self.arena.state[root as usize] != STATE_PLUS {
                continue;
            }
            schedule_region_as_plus(&self.graph, &mut self.arena, root, 0);
        }

        let mut repair_stats = CsrSolveStats::default();
        run_blossom_loop(
            &self.graph,
            &mut self.arena,
            unmatched_trees,
            &mut repair_stats,
        )?;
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

    pub fn reweight_and_repair_in_place(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<(CsrMatchingSolution, CsrWarmStats), WarpError> {
        let wstats = self.run_repair_in_place(updates)?;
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
        let sol = CsrMatchingSolution {
            total_weight,
            dual_objective_2x,
            obs_mask,
            pairs,
            stats,
        };
        Ok((sol, wstats))
    }

    pub fn reweight_and_repair_obs_in_place(
        &mut self,
        updates: &[EdgeWeightUpdate],
    ) -> Result<(u64, u64, CsrWarmStats), WarpError> {
        let wstats = self.run_repair_in_place(updates)?;
        let (total_weight, obs_mask) = extract_weight_and_obs(&mut self.arena);
        Ok((total_weight, obs_mask, wstats))
    }

    pub fn reweight_and_repair_with_certificate(
        &mut self,
        defects: &[NodeId],
        updates: &[EdgeWeightUpdate],
    ) -> Result<(CsrMatchingSolution, CsrWarmStats, CsrDualCertificate), WarpError> {
        let (sol, wstats) = self.reweight_and_repair_in_place(updates)?;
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
fn mark_peel_region(arena: &mut CsrArena, r: u32, epoch: u32) {
    let ri = r as usize;
    if arena.peel_stamp[ri] != epoch {
        arena.peel_stamp[ri] = epoch;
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
    if arena.peel_stamp[rui] == epoch
        || arena.leaf_node[rui] != u
        || arena.owned_head[rui] != u
        || arena.nodes[u as usize].vert_next != NONE_U32
    {
        return false;
    }
    let mate = arena.match_region[rui];
    if mate == NONE_U32 || mate == BOUNDARY_SENTINEL || mate >= arena.num_defects {
        return false;
    }
    let mi = mate as usize;
    let m_node = arena.leaf_node[mi];
    if arena.peel_stamp[mi] == epoch
        || arena.owned_head[mi] != m_node
        || arena.nodes[m_node as usize].vert_next != NONE_U32
    {
        return false;
    }
    let old_yu = arena.radius_offset[rui];
    if max_new_yu >= old_yu {
        return true;
    }
    let delta = old_yu - max_new_yu;
    let new_ym = arena.radius_offset[mi] + delta;
    let mni = m_node as usize;
    if new_ym > i64::from(graph.bnd_weight_2x[mni]) || new_ym > i64::from(i32::MAX) {
        return false;
    }
    let lo = graph.row_ptr[mni] as usize;
    let hi = graph.row_ptr[mni + 1] as usize;
    for e in &graph.adj[lo..hi] {
        if e.to == u {
            continue;
        }
        let ez = arena.vertex_excess(e.to, 0);
        if new_ym + ez > i64::from(e.w_2x) {
            return false;
        }
    }
    arena.radius_offset[rui] = max_new_yu;
    arena.radius_offset[mi] = new_ym;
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
        if e.to == v {
            continue;
        }
        if half_w + arena.vertex_excess(e.to, 0) > i64::from(e.w_2x) {
            return false;
        }
    }
    let lo_v = graph.row_ptr[vi] as usize;
    let hi_v = graph.row_ptr[vi + 1] as usize;
    for e in &graph.adj[lo_v..hi_v] {
        if e.to == u {
            continue;
        }
        if half_w + arena.vertex_excess(e.to, 0) > i64::from(e.w_2x) {
            return false;
        }
    }
    true
}

fn prematch_released_leaves(graph: &CsrGraph, arena: &mut CsrArena, n_rel: usize) {
    for idx in 0..n_rel {
        let r = arena.released_leaves[idx];
        if arena.match_region[r as usize] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r as usize];
        let ui = u as usize;
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        let mut best_vr = NONE_U32;
        let mut best_v = 0u32;
        let mut best_w2 = i32::MAX;
        let mut best_slot = 0usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let vr = arena.nodes[e.to as usize].defect_region;
            if vr != NONE_U32
                && vr != r
                && arena.parent_blossom[vr as usize] == NONE_U32
                && arena.nodes[e.to as usize].top_owner == vr
                && arena.state[vr as usize] == STATE_PLUS
                && arena.match_region[vr as usize] == NONE_U32
                && arena.radius_offset[vr as usize] == 0
                && arena.owned_head[vr as usize] == e.to
                && arena.nodes[e.to as usize].vert_next == NONE_U32
                && e.w_2x < best_w2
            {
                best_w2 = e.w_2x;
                best_vr = vr;
                best_v = e.to;
                best_slot = lo + off;
            }
        }
        if best_vr != NONE_U32 {
            let half_w = i64::from(best_w2 >> 1);
            if can_prematch_released_pair(graph, arena, u, best_v, half_w) {
                let eid = graph.adj_edge_id[best_slot] as usize;
                let obs = graph.edge_obs[eid];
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
        let mut v = arena.owned_head[si];
        while v != NONE_U32 {
            let slot = &mut arena.nodes[v as usize];
            let next = slot.vert_next;
            slot.clear_ownership();
            v = next;
        }
        arena.owned_head[si] = NONE_U32;
        if sub >= arena.num_defects {
            arena.state[si] = STATE_DEAD;
            arena.parent_blossom[si] = NONE_U32;
            arena.radius_offset[si] = 0;
            arena.match_region[si] = NONE_U32;
            arena.match_my_leaf[si] = NONE_U32;
            arena.match_peer_leaf[si] = NONE_U32;
            arena.match_obs[si] = 0;
            arena.tree_id[si] = NONE_U32;
            arena.tree_parent[si] = NONE_U32;
            let (start, len) = arena.blossom_span[si];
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
    if half_w > i64::from(graph.min_inc_w2x[ui]) || half_w > i64::from(graph.min_inc_w2x[vi]) {
        return false;
    }
    if check_u_neighbors {
        let lo_u = graph.row_ptr[ui] as usize;
        let hi_u = graph.row_ptr[ui + 1] as usize;
        for e in &graph.adj[lo_u..hi_u] {
            if e.to == v {
                continue;
            }
            let rx = arena.nodes[e.to as usize].defect_region;
            if rx != NONE_U32
                && arena.state[rx as usize] == STATE_FROZEN
                && half_w + arena.radius_offset[rx as usize] > i64::from(e.w_2x)
            {
                return false;
            }
        }
    }
    let lo_v = graph.row_ptr[vi] as usize;
    let hi_v = graph.row_ptr[vi + 1] as usize;
    for e in &graph.adj[lo_v..hi_v] {
        if e.to == u {
            continue;
        }
        let rx = arena.nodes[e.to as usize].defect_region;
        if rx != NONE_U32
            && arena.state[rx as usize] == STATE_FROZEN
            && half_w + arena.radius_offset[rx as usize] > i64::from(e.w_2x)
        {
            return false;
        }
    }
    true
}

fn prematch_csr(graph: &CsrGraph, arena: &mut CsrArena) -> (u32, u32) {
    let n_def = arena.num_defects as usize;
    let mut paired = 0u32;
    let mut bnd_paired = 0u32;

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        let ui = u as usize;
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        let mut def_deg = 0u32;
        let mut best_vr = NONE_U32;
        let mut best_v = 0u32;
        let mut best_w2 = i32::MAX;
        let mut best_slot = 0usize;

        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let vr = arena.nodes[e.to as usize].defect_region;
            if vr != NONE_U32 {
                def_deg += 1;
                if arena.match_region[vr as usize] == NONE_U32 && e.w_2x < best_w2 {
                    best_w2 = e.w_2x;
                    best_vr = vr;
                    best_v = e.to;
                    best_slot = lo + off;
                }
            }
        }

        if def_deg == 0 {
            let bw2 = graph.bnd_weight_2x[ui];
            if bw2 != NO_BOUNDARY_W2X && bw2 == graph.min_inc_w2x[ui] {
                arena.state[r] = STATE_FROZEN;
                arena.radius_offset[r] = i64::from(bw2);
                arena.match_region[r] = BOUNDARY_SENTINEL;
                arena.match_my_leaf[r] = r as u32;
                arena.match_peer_leaf[r] = NONE_U32;
                arena.match_obs[r] = graph.bnd_obs[ui];
                arena.tree_id[r] = NONE_U32;
                bnd_paired += 1;
            }
        } else if def_deg == 1 && best_vr != NONE_U32 {
            let half_w = i64::from(best_w2 >> 1);
            if can_prematch_pair_dual_feasible(graph, arena, u, best_v, half_w, false) {
                let eid = graph.adj_edge_id[best_slot] as usize;
                let obs = graph.edge_obs[eid];
                freeze_prematched_pair(arena, r as u32, best_vr, half_w, obs);
                paired += 1;
            }
        }
    }

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        let ui = u as usize;
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let vr = arena.nodes[e.to as usize].defect_region;
            if vr != NONE_U32 && arena.match_region[vr as usize] == NONE_U32 {
                let half_w = i64::from(e.w_2x >> 1);
                if can_prematch_pair_dual_feasible(graph, arena, u, e.to, half_w, true) {
                    let eid = graph.adj_edge_id[lo + off] as usize;
                    let obs = graph.edge_obs[eid];
                    freeze_prematched_pair(arena, r as u32, vr, half_w, obs);
                    paired += 1;
                    break;
                }
            }
        }
    }

    (paired, bnd_paired)
}

#[inline]
fn freeze_prematched_pair(arena: &mut CsrArena, r1: u32, r2: u32, half_w: i64, obs: u64) {
    let i1 = r1 as usize;
    let i2 = r2 as usize;
    arena.state[i1] = STATE_FROZEN;
    arena.state[i2] = STATE_FROZEN;
    arena.radius_offset[i1] = half_w;
    arena.radius_offset[i2] = half_w;
    arena.match_region[i1] = r2;
    arena.match_my_leaf[i1] = r1;
    arena.match_peer_leaf[i1] = r2;
    arena.match_obs[i1] = obs;
    arena.match_region[i2] = r1;
    arena.match_my_leaf[i2] = r2;
    arena.match_peer_leaf[i2] = r1;
    arena.match_obs[i2] = obs;
    arena.tree_id[i1] = NONE_U32;
    arena.tree_id[i2] = NONE_U32;
}

fn run_blossom_loop(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    mut unmatched_trees: u32,
    stats: &mut CsrSolveStats,
) -> Result<(), WarpError> {
    while unmatched_trees > 0 {
        let Some((t_u64, is_shrink, payload)) = arena.event_queue.pop_min() else {
            return Err(WarpError::CertificateInvalid);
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
    for r in 0..arena.state.len() {
        if arena.state[r] != STATE_DEAD
            && (arena.radius_offset[r] < 0 || arena.radius_offset[r] > i64::from(i32::MAX))
        {
            return Err(WarpError::WeightOverflow);
        }
    }
    Ok(())
}

#[inline]
fn schedule_outgoing_vertex(graph: &CsrGraph, arena: &mut CsrArena, u: u32, time: i64) {
    let ui = u as usize;
    let u_slot = arena.nodes[ui];
    let ru = u_slot.top_owner;
    debug_assert!(ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS);
    let ex_u = i64::from(u_slot.frozen_excess) + arena.radius_offset[ru as usize] + time;

    let lo = graph.row_ptr[ui] as usize;
    let hi = graph.row_ptr[ui + 1] as usize;
    for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
        let v = e.to;
        let v_slot = arena.nodes[v as usize];
        let rv = v_slot.top_owner;
        if rv == ru {
            continue;
        }
        let slot = (lo + off) as u32;
        let w_2x = i64::from(e.w_2x);
        if rv == NONE_U32 {
            let dt = w_2x - ex_u;
            debug_assert!(dt >= 0);
            arena
                .event_queue
                .push_edge((time + dt) as u64, pack_edge_event(u, slot));
        } else {
            let sv = arena.state[rv as usize];
            if sv == STATE_FROZEN {
                let ex_v = i64::from(v_slot.frozen_excess) + arena.radius_offset[rv as usize];
                let dt = w_2x - ex_u - ex_v;
                debug_assert!(dt >= 0);
                arena
                    .event_queue
                    .push_edge((time + dt) as u64, pack_edge_event(u, slot));
            } else if sv == STATE_PLUS {
                let ex_v =
                    i64::from(v_slot.frozen_excess) + arena.radius_offset[rv as usize] + time;
                let slack = w_2x - ex_u - ex_v;
                debug_assert!(slack >= 0 && (slack & 1) == 0);
                arena
                    .event_queue
                    .push_edge((time + (slack >> 1)) as u64, pack_edge_event(u, slot));
            }
        }
    }

    let bw_2x = graph.bnd_weight_2x[ui];
    if bw_2x != NO_BOUNDARY_W2X {
        let dt = i64::from(bw_2x) - ex_u;
        debug_assert!(dt >= 0);
        arena
            .event_queue
            .push_edge((time + dt) as u64, pack_edge_event(u, BOUNDARY_SLOT));
    }
}

fn schedule_region_as_plus(graph: &CsrGraph, arena: &mut CsrArena, root_r: u32, time: i64) {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            schedule_outgoing_vertex(graph, arena, v, time);
            v = arena.nodes[v as usize].vert_next;
        }
        if r >= arena.num_defects {
            let (start, len) = arena.blossom_span[r as usize];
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
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let vi = v as usize;
            let ex_v = arena.vertex_excess(v, time);
            let lo = graph.row_ptr[vi] as usize;
            let hi = graph.row_ptr[vi + 1] as usize;
            for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
                let u = e.to;
                let u_slot = arena.nodes[u as usize];
                let ru = u_slot.top_owner;
                if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                    let ex_u =
                        i64::from(u_slot.frozen_excess) + arena.radius_offset[ru as usize] + time;
                    let dt = i64::from(e.w_2x) - ex_u - ex_v;
                    debug_assert!(dt >= 0);
                    let rev_slot = graph.adj_rev_slot[lo + off];
                    arena
                        .event_queue
                        .push_edge((time + dt) as u64, pack_edge_event(u, rev_slot));
                }
            }
            v = arena.nodes[vi].vert_next;
        }
        if r >= arena.num_defects {
            let (start, len) = arena.blossom_span[r as usize];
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
    debug_assert_eq!(arena.state[ri], STATE_MINUS);
    let head = arena.owned_head[ri];
    let dt = if head != NONE_U32 && head != arena.leaf_node[ri] {
        arena.vertex_excess(head, time)
    } else {
        arena.current_radius(r, time)
    };
    debug_assert!(dt >= 0);
    let gen = arena.shrink_gen[ri];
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
    if arena.shrink_gen[ri] != gen
        || arena.state[ri] != STATE_MINUS
        || arena.parent_blossom[ri] != NONE_U32
    {
        return Ok(());
    }

    let head = arena.owned_head[ri];
    if head != NONE_U32 && head != arena.leaf_node[ri] {
        debug_assert_eq!(arena.vertex_excess(head, time), 0);
        let hi = head as usize;
        arena.owned_head[ri] = arena.nodes[hi].vert_next;
        arena.nodes[hi].clear_ownership();

        let lo = graph.row_ptr[hi] as usize;
        let hi_s = graph.row_ptr[hi + 1] as usize;
        for (off, &e) in graph.adj[lo..hi_s].iter().enumerate() {
            let u = e.to;
            let u_slot = arena.nodes[u as usize];
            let ru = u_slot.top_owner;
            if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                let ex_u =
                    i64::from(u_slot.frozen_excess) + arena.radius_offset[ru as usize] + time;
                let dt = i64::from(e.w_2x) - ex_u;
                debug_assert!(dt >= 0);
                let rev_slot = graph.adj_rev_slot[lo + off];
                arena
                    .event_queue
                    .push_edge((time + dt) as u64, pack_edge_event(u, rev_slot));
            }
        }

        arena.shrink_gen[ri] = (arena.shrink_gen[ri].wrapping_add(1)) & GEN_MASK;
        schedule_shrink_event(arena, r, time);
        return Ok(());
    }

    debug_assert_eq!(arena.current_radius(r, time), 0);
    if r >= arena.num_defects {
        expand_blossom(graph, arena, r, time)?;
        stats.blossoms_expanded += 1;
    } else {
        let u_reg = arena.match_region[ri];
        let w_reg = arena.tree_parent_top(r);
        let leaf_u = arena.match_peer_leaf[ri];
        let leaf_w = arena.parent_peer_leaf[ri];
        let closing_obs = arena.match_obs[ri] ^ arena.parent_obs[ri];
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
    let u_slot = arena.nodes[ui];
    let ru = u_slot.top_owner;
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return Ok(());
    }

    let ex_u = i64::from(u_slot.frozen_excess) + arena.radius_offset[ru as usize] + time;

    if slot == BOUNDARY_SLOT {
        let bw_2x = graph.bnd_weight_2x[ui];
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
        let leaf_u = u_slot.source_leaf;
        let obs = u_slot.pred_obs ^ graph.bnd_obs[ui];
        augment_to_boundary(graph, arena, ru, leaf_u, obs, time);
        *unmatched_trees -= 1;
        stats.augmentations += 1;
        return Ok(());
    }

    let e = graph.adj[slot as usize];
    let v = e.to;
    let vi = v as usize;
    let v_slot = arena.nodes[vi];
    let rv = v_slot.top_owner;
    if rv == ru {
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
        let cur_r = arena.radius_offset[ru as usize] + time;
        if cur_r > i64::from(i32::MAX) {
            return Err(WarpError::WeightOverflow);
        }
        let eid = graph.adj_edge_id[slot as usize] as usize;
        let vs = &mut arena.nodes[vi];
        vs.top_owner = ru;
        vs.owner = ru;
        vs.source_leaf = u_slot.source_leaf;
        vs.frozen_excess = -(cur_r as i32);
        vs.pred_obs = u_slot.pred_obs ^ graph.edge_obs[eid];
        vs.vert_next = arena.owned_head[ru as usize];
        arena.owned_head[ru as usize] = v;
        schedule_outgoing_vertex(graph, arena, v, time);
        return Ok(());
    }

    let sv = arena.state[rv as usize];
    if sv == STATE_MINUS {
        return Ok(());
    }

    let ex_v = if sv == STATE_FROZEN {
        i64::from(v_slot.frozen_excess) + arena.radius_offset[rv as usize]
    } else {
        i64::from(v_slot.frozen_excess) + arena.radius_offset[rv as usize] + time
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

    let leaf_u = u_slot.source_leaf;
    let leaf_v = v_slot.source_leaf;
    let eid = graph.adj_edge_id[slot as usize] as usize;
    let bridge_obs = u_slot.pred_obs ^ graph.edge_obs[eid] ^ v_slot.pred_obs;

    if sv == STATE_FROZEN {
        if arena.match_region[rv as usize] == BOUNDARY_SENTINEL {
            augment_into_boundary_matched(
                graph,
                arena,
                ru,
                leaf_u,
                rv,
                leaf_v,
                bridge_obs,
                time,
            );
            *unmatched_trees -= 1;
            stats.augmentations += 1;
        } else {
            grow_tree(graph, arena, ru, leaf_u, rv, leaf_v, bridge_obs, time);
        }
    } else {
        let tid_u = arena.tree_id[ru as usize];
        let tid_v = arena.tree_id[rv as usize];
        if tid_u != tid_v {
            augment_two_trees(graph, arena, ru, leaf_u, rv, leaf_v, bridge_obs, time);
            *unmatched_trees -= 2;
            stats.augmentations += 1;
        } else {
            shrink_blossom(graph, arena, ru, rv, leaf_u, leaf_v, bridge_obs, time)?;
            stats.blossoms_created += 1;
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
    let tid = arena.tree_id[plus_r as usize];
    let fi = frozen_r as usize;
    let mate_r = arena.match_region[fi];
    debug_assert!(mate_r != NONE_U32 && mate_r != BOUNDARY_SENTINEL);
    let mi = mate_r as usize;

    arena.tree_id[fi] = tid;
    arena.tree_parent[fi] = plus_r;
    arena.parent_my_leaf[fi] = frozen_leaf;
    arena.parent_peer_leaf[fi] = plus_leaf;
    arena.parent_obs[fi] = bridge_obs;
    arena.set_region_state(frozen_r, STATE_MINUS, time);
    arena.add_to_tree_list(tid, frozen_r);
    schedule_shrink_event(arena, frozen_r, time);

    arena.tree_id[mi] = tid;
    arena.tree_parent[mi] = frozen_r;
    arena.parent_my_leaf[mi] = arena.match_my_leaf[mi];
    arena.parent_peer_leaf[mi] = arena.match_peer_leaf[mi];
    arena.parent_obs[mi] = arena.match_obs[mi];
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
        let (start, len) = arena.blossom_span[b as usize];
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
        let old_mate = arena.match_region[ci];
        arena.match_region[ci] = new_mate;
        arena.match_my_leaf[ci] = my_leaf;
        arena.match_peer_leaf[ci] = peer_leaf;
        arena.match_obs[ci] = obs;
        rebase_blossom(arena, cur, my_leaf);

        if old_mate == NONE_U32 {
            break;
        }
        let oi = old_mate as usize;
        let next_plus = arena.tree_parent_top(old_mate);
        let om_leaf = arena.parent_my_leaf[oi];
        let np_leaf = arena.parent_peer_leaf[oi];
        let om_obs = arena.parent_obs[oi];
        arena.match_region[oi] = next_plus;
        arena.match_my_leaf[oi] = om_leaf;
        arena.match_peer_leaf[oi] = np_leaf;
        arena.match_obs[oi] = om_obs;
        rebase_blossom(arena, old_mate, om_leaf);

        new_mate = old_mate;
        my_leaf = np_leaf;
        peer_leaf = om_leaf;
        obs = om_obs;
        cur = next_plus;
    }
}

fn freeze_tree(graph: &CsrGraph, arena: &mut CsrArena, tid: u32, time: i64) {
    let ti = tid as usize;
    arena.tree_root_region[ti] = NONE_U32;
    arena.requeue_regions.clear();
    let mut cur = arena.tree_head[ti];
    arena.tree_head[ti] = NONE_U32;

    while cur != NONE_U32 {
        let ci = cur as usize;
        let next = arena.tree_next[ci];
        arena.tree_next[ci] = NONE_U32;
        arena.in_tree_list[ci] = NONE_U32;
        arena.tree_id[ci] = NONE_U32;
        arena.tree_parent[ci] = NONE_U32;
        if arena.parent_blossom[ci] == NONE_U32 && arena.state[ci] != STATE_DEAD {
            arena.set_region_state(cur, STATE_FROZEN, time);
            arena.requeue_regions.push(cur);
        }
        cur = next;
    }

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
) {
    let tid1 = arena.tree_id[r1 as usize];
    let tid2 = arena.tree_id[r2 as usize];
    augment_tree_path(arena, r1, r2, leaf1, leaf2, bridge_obs);
    augment_tree_path(arena, r2, r1, leaf2, leaf1, bridge_obs);
    freeze_tree(graph, arena, tid1, time);
    freeze_tree(graph, arena, tid2, time);
}

fn augment_to_boundary(
    graph: &CsrGraph,
    arena: &mut CsrArena,
    r1: u32,
    leaf1: u32,
    obs: u64,
    time: i64,
) {
    let tid1 = arena.tree_id[r1 as usize];
    augment_tree_path(arena, r1, BOUNDARY_SENTINEL, leaf1, NONE_U32, obs);
    freeze_tree(graph, arena, tid1, time);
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
) {
    let tid1 = arena.tree_id[r1 as usize];
    let vi = rv as usize;
    arena.match_region[vi] = r1;
    arena.match_my_leaf[vi] = leaf_v;
    arena.match_peer_leaf[vi] = leaf1;
    arena.match_obs[vi] = bridge_obs;
    rebase_blossom(arena, rv, leaf_v);
    augment_tree_path(arena, r1, rv, leaf1, leaf_v, bridge_obs);
    freeze_tree(graph, arena, tid1, time);
}

fn update_subtree_vertices(
    arena: &mut CsrArena,
    root_r: u32,
    new_top: u32,
    delta_excess: i64,
) -> Result<(), WarpError> {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let slot = &mut arena.nodes[v as usize];
            slot.top_owner = new_top;
            let next_fe = i64::from(slot.frozen_excess) + delta_excess;
            if next_fe < -i64::from(i32::MAX) || next_fe > i64::from(i32::MAX) {
                return Err(WarpError::WeightOverflow);
            }
            slot.frozen_excess = next_fe as i32;
            v = slot.vert_next;
        }
        if r >= arena.num_defects {
            let (start, len) = arena.blossom_span[r as usize];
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
    let tid = arena.tree_id[r1 as usize];
    debug_assert_eq!(tid, arena.tree_id[r2 as usize]);

    let epoch = arena.next_lca_epoch();
    let mut cur = r1;
    while cur != NONE_U32 {
        arena.lca_stamp[cur as usize] = epoch;
        cur = arena.tree_parent_top(cur);
    }
    let mut lca = r2;
    while arena.lca_stamp[lca as usize] != epoch {
        lca = arena.tree_parent_top(lca);
        debug_assert!(lca != NONE_U32);
    }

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
            let next = arena.path_a[i + 1] as usize;
            arena
                .new_edges
                .push((arena.parent_peer_leaf[next], arena.parent_my_leaf[next]));
            arena.new_edges_obs.push(arena.parent_obs[next]);
        } else {
            arena.new_edges.push((leaf1, leaf2));
            arena.new_edges_obs.push(closing_obs);
        }
    }
    let pb_len = arena.path_b.len();
    for i in 0..pb_len {
        let c = arena.path_b[i];
        let ci = c as usize;
        arena.new_children.push(c);
        arena
            .new_edges
            .push((arena.parent_my_leaf[ci], arena.parent_peer_leaf[ci]));
        arena.new_edges_obs.push(arena.parent_obs[ci]);
    }

    let cycle_len = arena.new_children.len();
    debug_assert!(cycle_len >= 3 && (cycle_len & 1) == 1);

    let b = arena.push_region(NONE_U32, STATE_PLUS, -time, NONE_U32, tid);
    let bi = b as usize;

    let pool_start = arena.blossom_children_pool.len() as u32;
    for i in 0..cycle_len {
        arena.blossom_children_pool.push(arena.new_children[i]);
        arena.blossom_edges_pool.push(arena.new_edges[i]);
        arena.blossom_edges_obs_pool.push(arena.new_edges_obs[i]);
    }
    arena.blossom_span[bi] = (pool_start, cycle_len as u32);

    let li = lca as usize;
    arena.tree_parent[bi] = arena.tree_parent_top(lca);
    arena.parent_my_leaf[bi] = arena.parent_my_leaf[li];
    arena.parent_peer_leaf[bi] = arena.parent_peer_leaf[li];
    arena.parent_obs[bi] = arena.parent_obs[li];
    arena.match_region[bi] = arena.match_region[li];
    arena.match_my_leaf[bi] = arena.match_my_leaf[li];
    arena.match_peer_leaf[bi] = arena.match_peer_leaf[li];
    arena.match_obs[bi] = arena.match_obs[li];
    if arena.match_region[bi] != NONE_U32 && arena.match_region[bi] != BOUNDARY_SENTINEL {
        let m = arena.match_region[bi] as usize;
        arena.match_region[m] = b;
    }
    if arena.tree_root_region[tid as usize] == lca {
        arena.tree_root_region[tid as usize] = b;
    }
    arena.add_to_tree_list(tid, b);

    arena.requeue_regions.clear();
    let s = pool_start as usize;
    for i in 0..cycle_len {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        if arena.state[ci] == STATE_MINUS {
            arena.requeue_regions.push(c);
        }
        let r_c = arena.current_radius(c, time);
        arena.set_region_state(c, STATE_FROZEN, time);
        arena.parent_blossom[ci] = b;
        update_subtree_vertices(arena, c, b, r_c)?;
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
    let tid = arena.tree_id[bi];
    let par = arena.tree_parent_top(b);
    let par_my_leaf = arena.parent_my_leaf[bi];
    let par_peer_leaf = arena.parent_peer_leaf[bi];
    let par_obs = arena.parent_obs[bi];
    let mate = arena.match_region[bi];
    let mate_my_leaf = arena.match_my_leaf[bi];
    let mate_peer_leaf = arena.match_peer_leaf[bi];
    let mate_obs = arena.match_obs[bi];

    arena.set_region_state(b, STATE_DEAD, time);

    let (start, len) = arena.blossom_span[bi];
    let s = start as usize;
    let m = len as usize;

    for i in 0..m {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        let r_c = arena.radius_offset[ci];
        arena.parent_blossom[ci] = NONE_U32;
        update_subtree_vertices(arena, c, c, -r_c)?;
    }

    let mut entry_c = par_my_leaf;
    while arena.parent_blossom[entry_c as usize] != NONE_U32 {
        entry_c = arena.parent_blossom[entry_c as usize];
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
    arena.tree_parent[mi] = c0;
    arena.match_region[mi] = c0;

    arena.requeue_plus.clear();
    arena.requeue_frozen.clear();

    if j == 0 {
        let c0i = c0 as usize;
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = par;
        arena.parent_my_leaf[c0i] = par_my_leaf;
        arena.parent_peer_leaf[c0i] = par_peer_leaf;
        arena.parent_obs[c0i] = par_obs;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.match_obs[c0i] = mate_obs;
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

            arena.tree_id[mci] = tid;
            if k == j {
                arena.tree_parent[mci] = par;
                arena.parent_my_leaf[mci] = par_my_leaf;
                arena.parent_peer_leaf[mci] = par_peer_leaf;
                arena.parent_obs[mci] = par_obs;
            } else {
                let prev_plus = arena.blossom_children_pool[s + k + 1];
                let (u_prev, v_prev) = arena.blossom_edges_pool[s + k];
                let prev_obs = arena.blossom_edges_obs_pool[s + k];
                arena.tree_parent[mci] = prev_plus;
                arena.parent_my_leaf[mci] = u_prev;
                arena.parent_peer_leaf[mci] = v_prev;
                arena.parent_obs[mci] = prev_obs;
            }
            arena.match_region[mci] = plus_c;
            arena.match_my_leaf[mci] = m_leaf;
            arena.match_peer_leaf[mci] = p_leaf;
            arena.match_obs[mci] = pm_obs;
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, minus_c, time);

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.parent_obs[pci] = pm_obs;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            arena.match_obs[pci] = pm_obs;
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            arena.requeue_plus.push(plus_c);

            k -= 2;
        }

        let c0i = c0 as usize;
        let c1 = arena.blossom_children_pool[s + 1];
        let (u0, v1) = arena.blossom_edges_pool[s];
        let obs0 = arena.blossom_edges_obs_pool[s];
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = c1;
        arena.parent_my_leaf[c0i] = u0;
        arena.parent_peer_leaf[c0i] = v1;
        arena.parent_obs[c0i] = obs0;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.match_obs[c0i] = mate_obs;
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

            arena.tree_id[mci] = tid;
            if k == j {
                arena.tree_parent[mci] = par;
                arena.parent_my_leaf[mci] = par_my_leaf;
                arena.parent_peer_leaf[mci] = par_peer_leaf;
                arena.parent_obs[mci] = par_obs;
            } else {
                let prev_plus = arena.blossom_children_pool[s + k - 1];
                let (prev_leaf, my_leaf) = arena.blossom_edges_pool[s + k - 1];
                let prev_obs = arena.blossom_edges_obs_pool[s + k - 1];
                arena.tree_parent[mci] = prev_plus;
                arena.parent_my_leaf[mci] = my_leaf;
                arena.parent_peer_leaf[mci] = prev_leaf;
                arena.parent_obs[mci] = prev_obs;
            }
            arena.match_region[mci] = plus_c;
            arena.match_my_leaf[mci] = m_leaf;
            arena.match_peer_leaf[mci] = p_leaf;
            arena.match_obs[mci] = mp_obs;
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, minus_c, time);

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.parent_obs[pci] = mp_obs;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            arena.match_obs[pci] = mp_obs;
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            arena.requeue_plus.push(plus_c);

            k += 2;
        }

        let c0i = c0 as usize;
        let last_c = arena.blossom_children_pool[s + m - 1];
        let (last_leaf, u0) = arena.blossom_edges_pool[s + m - 1];
        let last_obs = arena.blossom_edges_obs_pool[s + m - 1];
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = last_c;
        arena.parent_my_leaf[c0i] = u0;
        arena.parent_peer_leaf[c0i] = last_leaf;
        arena.parent_obs[c0i] = last_obs;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.match_obs[c0i] = mate_obs;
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
    arena.tree_id[i1] = NONE_U32;
    arena.tree_parent[i1] = NONE_U32;
    arena.match_region[i1] = c2;
    arena.match_my_leaf[i1] = u_leaf;
    arena.match_peer_leaf[i1] = v_leaf;
    arena.match_obs[i1] = obs;
    arena.set_region_state(c1, STATE_FROZEN, time);

    arena.tree_id[i2] = NONE_U32;
    arena.tree_parent[i2] = NONE_U32;
    arena.match_region[i2] = c1;
    arena.match_my_leaf[i2] = v_leaf;
    arena.match_peer_leaf[i2] = u_leaf;
    arena.match_obs[i2] = obs;
    arena.set_region_state(c2, STATE_FROZEN, time);
}

#[inline]
fn leaf_dual_sum_below_lca(arena: &mut CsrArena, leaf_a: u32, leaf_b: u32) -> i64 {
    if arena.parent_blossom[leaf_a as usize] == NONE_U32
        && arena.parent_blossom[leaf_b as usize] == NONE_U32
    {
        return arena.radius_offset[leaf_a as usize] + arena.radius_offset[leaf_b as usize];
    }
    arena.anc_scratch.clear();
    let mut cur = leaf_a;
    while cur != NONE_U32 {
        arena.anc_scratch.push(cur);
        cur = arena.parent_blossom[cur as usize];
    }
    let mut sum = 0i64;
    let mut lca = NONE_U32;
    let mut cur_b = leaf_b;
    while cur_b != NONE_U32 {
        if arena.anc_scratch.contains(&cur_b) {
            lca = cur_b;
            break;
        }
        sum += arena.radius_offset[cur_b as usize];
        cur_b = arena.parent_blossom[cur_b as usize];
    }
    for &r in &arena.anc_scratch {
        if r == lca {
            break;
        }
        sum += arena.radius_offset[r as usize];
    }
    sum
}

#[inline]
fn leaf_dual_sum_total(arena: &CsrArena, leaf: u32) -> i64 {
    let mut sum = 0i64;
    let mut cur = leaf;
    while cur != NONE_U32 {
        sum += arena.radius_offset[cur as usize];
        cur = arena.parent_blossom[cur as usize];
    }
    sum
}

fn extract_weight_and_obs(arena: &mut CsrArena) -> (u64, u64) {
    let n_regions = arena.state.len();
    arena.unpack_stack.clear();
    let mut total_obs = 0u64;
    let mut dual_sum = 0i64;

    for r in 0..n_regions {
        if arena.state[r] == STATE_DEAD {
            continue;
        }
        dual_sum += arena.radius_offset[r];
        if arena.parent_blossom[r] != NONE_U32 {
            continue;
        }
        let m = arena.match_region[r];
        if m == BOUNDARY_SENTINEL {
            total_obs ^= arena.match_obs[r];
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
        } else if (r as u32) < m {
            total_obs ^= arena.match_obs[r];
            if r >= arena.num_defects as usize {
                arena.unpack_stack.push(r as u32);
            }
            if m >= arena.num_defects {
                arena.unpack_stack.push(m);
            }
        }
    }

    while let Some(b) = arena.unpack_stack.pop() {
        let (start, len) = arena.blossom_span[b as usize];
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

    debug_assert!(dual_sum >= 0 && (dual_sum & 1) == 0);
    ((dual_sum / 2) as u64, total_obs)
}

fn extract_matching(arena: &mut CsrArena) -> Result<(Vec<CsrMatchedPair>, u64, u64), WarpError> {
    let n_regions = arena.state.len();
    let mut pairs = Vec::with_capacity((arena.num_defects as usize).div_ceil(2));
    arena.unpack_stack.clear();
    let mut total_weight = 0u64;
    let mut total_obs = 0u64;

    for r in 0..n_regions {
        if arena.parent_blossom[r] != NONE_U32 || arena.state[r] == STATE_DEAD {
            continue;
        }
        let m = arena.match_region[r];
        if m == BOUNDARY_SENTINEL {
            let leaf = arena.match_my_leaf[r];
            let u = NodeId(arena.leaf_node[leaf as usize]);
            let weight =
                u32::try_from(leaf_dual_sum_total(arena, leaf) / 2).map_err(|_| WarpError::WeightOverflow)?;
            let obs = arena.match_obs[r];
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
            let lu = arena.match_my_leaf[r];
            let lv = arena.match_peer_leaf[r];
            let u = NodeId(arena.leaf_node[lu as usize]);
            let v = NodeId(arena.leaf_node[lv as usize]);
            let weight = u32::try_from(leaf_dual_sum_below_lca(arena, lu, lv) / 2)
                .map_err(|_| WarpError::WeightOverflow)?;
            let obs = arena.match_obs[r];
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
        let (start, len) = arena.blossom_span[b as usize];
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
            let u = NodeId(arena.leaf_node[lu as usize]);
            let v = NodeId(arena.leaf_node[lv as usize]);
            let weight = u32::try_from(leaf_dual_sum_below_lca(arena, lu, lv) / 2)
                .map_err(|_| WarpError::WeightOverflow)?;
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
                if e.to == v && i64::from(e.w_2x) == target_w2x {
                    let eid = graph.adj_edge_id[lo + off];
                    if graph.edge_obs[eid as usize] == target_obs {
                        out.push(CsrMatchedEdge::Edge(eid));
                        return Ok(());
                    }
                }
            }
        }
    }

    let target_u64 = u64::from(target_weight);
    arena.dijk_heap.clear();
    arena.dijk_touched.clear();
    arena.dijk_dist[ui] = 0;
    arena.dijk_prev_v[ui] = NONE_U32;
    arena.dijk_prev_eid[ui] = NONE_U32;
    arena.dijk_touched.push(u);
    arena.dijk_heap.push(0, u);

    let mut fast_found: Option<(u32, bool)> = None;

    while let Some((d_cur_u32, x)) = arena.dijk_heap.pop_min() {
        let d_cur = u64::from(d_cur_u32);
        let xi = x as usize;
        if d_cur > arena.dijk_dist[xi] {
            continue;
        }
        if d_cur > target_u64 {
            break;
        }
        match v_opt {
            Some(target_v) => {
                if x == target_v && d_cur == target_u64 {
                    let mut obs = 0u64;
                    let mut cur = x;
                    while cur != u {
                        let ci = cur as usize;
                        obs ^= graph.edge_obs[arena.dijk_prev_eid[ci] as usize];
                        cur = arena.dijk_prev_v[ci];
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
                    && d_cur.saturating_add(u64::from((bw2 / 2) as u32)) == target_u64
                {
                    let mut obs = graph.bnd_obs[xi];
                    let mut cur = x;
                    while cur != u {
                        let ci = cur as usize;
                        obs ^= graph.edge_obs[arena.dijk_prev_eid[ci] as usize];
                        cur = arena.dijk_prev_v[ci];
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
            let y = e.to;
            let yi = y as usize;
            let nd = d_cur.saturating_add(u64::from((e.w_2x / 2) as u32));
            if nd <= target_u64 && nd < arena.dijk_dist[yi] {
                if arena.dijk_dist[yi] == u64::MAX {
                    arena.dijk_touched.push(y);
                }
                arena.dijk_dist[yi] = nd;
                arena.dijk_prev_v[yi] = x;
                arena.dijk_prev_eid[yi] = graph.adj_edge_id[lo + off];
                arena.dijk_heap.push(nd as u32, y);
            }
        }
    }

    let result = if let Some((end_v, is_bnd)) = fast_found {
        if is_bnd {
            out.push(CsrMatchedEdge::Boundary(end_v));
        }
        let mut cur = end_v;
        while cur != u {
            let ci = cur as usize;
            out.push(CsrMatchedEdge::Edge(arena.dijk_prev_eid[ci]));
            cur = arena.dijk_prev_v[ci];
        }
        Ok(())
    } else {
        extract_pair_edges_exact_obs_fallback(
            graph,
            arena,
            u,
            v_opt,
            target_u64,
            target_obs,
            out,
        )
    };

    for &t in &arena.dijk_touched {
        let ti = t as usize;
        arena.dijk_dist[ti] = u64::MAX;
        arena.dijk_prev_v[ti] = NONE_U32;
        arena.dijk_prev_eid[ti] = NONE_U32;
    }
    arena.dijk_touched.clear();
    arena.dijk_heap.clear();
    result
}

fn extract_pair_edges_exact_obs_fallback(
    graph: &CsrGraph,
    arena: &CsrArena,
    u: u32,
    v_opt: Option<u32>,
    target_u64: u64,
    target_obs: u64,
    out: &mut Vec<CsrMatchedEdge>,
) -> Result<(), WarpError> {
    let mut rev_dist: HashMap<u32, u64> = HashMap::with_capacity(arena.dijk_touched.len());
    let mut rev_heap: RadixHeap<u32> = RadixHeap::new();

    match v_opt {
        Some(tv) => {
            if arena.dijk_dist[tv as usize] != target_u64 {
                return Err(WarpError::CertificateInvalid);
            }
            rev_dist.insert(tv, 0);
            rev_heap.push(0, tv);
        }
        None => {
            for &x in &arena.dijk_touched {
                let bw2 = graph.bnd_weight_2x[x as usize];
                if bw2 != NO_BOUNDARY_W2X {
                    let bw = u64::from((bw2 / 2) as u32);
                    if arena.dijk_dist[x as usize].saturating_add(bw) == target_u64 {
                        rev_dist.insert(x, bw);
                        rev_heap.push(bw as u32, x);
                    }
                }
            }
        }
    }

    while let Some((rd_u32, x)) = rev_heap.pop_min() {
        let rd = u64::from(rd_u32);
        if rev_dist.get(&x).copied().unwrap_or(u64::MAX) < rd {
            continue;
        }
        let xi = x as usize;
        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;
        for &e in &graph.adj[lo..hi] {
            let y = e.to;
            let dy = arena.dijk_dist[y as usize];
            if dy == u64::MAX {
                continue;
            }
            let nrd = rd.saturating_add(u64::from((e.w_2x / 2) as u32));
            if dy.saturating_add(nrd) <= target_u64
                && nrd < rev_dist.get(&y).copied().unwrap_or(u64::MAX)
            {
                rev_dist.insert(y, nrd);
                rev_heap.push(nrd as u32, y);
            }
        }
    }

    let mut queue: VecDeque<(u32, u64)> = VecDeque::new();
    let mut parent: HashMap<(u32, u64), (u32, u64, u32)> = HashMap::new();
    queue.push_back((u, 0));
    parent.insert((u, 0), (NONE_U32, 0, NONE_U32));
    let mut goal: Option<(u32, u64, bool)> = None;

    while let Some((x, cur_obs)) = queue.pop_front() {
        let xi = x as usize;
        let dx = arena.dijk_dist[xi];
        match v_opt {
            Some(tv) => {
                if x == tv && cur_obs == target_obs {
                    goal = Some((x, cur_obs, false));
                    break;
                }
            }
            None => {
                let bw2 = graph.bnd_weight_2x[xi];
                if bw2 != NO_BOUNDARY_W2X
                    && dx.saturating_add(u64::from((bw2 / 2) as u32)) == target_u64
                    && (cur_obs ^ graph.bnd_obs[xi]) == target_obs
                {
                    goal = Some((x, cur_obs, true));
                    break;
                }
            }
        }

        let lo = graph.row_ptr[xi] as usize;
        let hi = graph.row_ptr[xi + 1] as usize;
        for (off, &e) in graph.adj[lo..hi].iter().enumerate() {
            let y = e.to;
            let Some(&rdy) = rev_dist.get(&y) else {
                continue;
            };
            let ew = u64::from((e.w_2x / 2) as u32);
            if dx.saturating_add(ew).saturating_add(rdy) == target_u64 {
                let eid = graph.adj_edge_id[lo + off];
                let next_obs = cur_obs ^ graph.edge_obs[eid as usize];
                if let Entry::Vacant(ent) = parent.entry((y, next_obs)) {
                    ent.insert((x, cur_obs, eid));
                    queue.push_back((y, next_obs));
                }
            }
        }
    }

    if let Some((end_v, end_obs, is_bnd)) = goal {
        if is_bnd {
            out.push(CsrMatchedEdge::Boundary(end_v));
        }
        let mut cur = (end_v, end_obs);
        while cur != (u, 0) {
            let (px, pobs, eid) = parent[&cur];
            out.push(CsrMatchedEdge::Edge(eid));
            cur = (px, pobs);
        }
        Ok(())
    } else {
        Err(WarpError::CertificateInvalid)
    }
}

fn compute_dual_objective_2x(arena: &CsrArena) -> i64 {
    let mut sum = 0i64;
    for r in 0..arena.state.len() {
        if arena.state[r] != STATE_DEAD {
            sum += arena.radius_offset[r];
        }
    }
    sum
}

fn collect_blossom_member_defects(arena: &CsrArena, blossom: u32) -> Vec<NodeId> {
    let mut members = Vec::new();
    let mut stack = vec![blossom];
    while let Some(r) = stack.pop() {
        if r < arena.num_defects {
            members.push(NodeId(arena.leaf_node[r as usize]));
        } else {
            let (start, len) = arena.blossom_span[r as usize];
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
        let d = arena.leaf_node[r] as usize;
        node_duals_2x[d] = arena.radius_offset[r] as i32;
    }

    let n_regions = arena.state.len();
    let n_def_usize = arena.num_defects as usize;
    let mut active_parent = vec![NONE_U32; n_regions];
    for (r, slot) in active_parent.iter_mut().enumerate().skip(n_def_usize) {
        if arena.state[r] == STATE_DEAD || arena.radius_offset[r] <= 0 {
            continue;
        }
        let mut p = arena.parent_blossom[r];
        while p != NONE_U32
            && (arena.state[p as usize] == STATE_DEAD || arena.radius_offset[p as usize] <= 0)
        {
            p = arena.parent_blossom[p as usize];
        }
        *slot = p;
    }

    let mut blossom_duals = Vec::new();
    for (r, &p) in active_parent.iter().enumerate().skip(n_def_usize) {
        if arena.state[r] == STATE_DEAD || arena.radius_offset[r] <= 0 {
            continue;
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects(arena, r as u32);
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(r as u32),
            z_2x: arena.radius_offset[r] as u32,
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

    let mut defect_idx = vec![NONE_U32; n_nodes];
    for (i, &d) in defects.iter().enumerate() {
        if (d.0 as usize) >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        if defect_idx[d.0 as usize] != NONE_U32 {
            return Err(WarpError::DuplicateDefect);
        }
        defect_idx[d.0 as usize] = i as u32;
    }

    for (v, &d_idx) in defect_idx.iter().enumerate() {
        let y = certificate.node_duals_2x[v];
        if y < 0 {
            return Err(WarpError::CertificateInvalid);
        }
        if d_idx == NONE_U32 && y != 0 {
            return Err(WarpError::CertificateInvalid);
        }
    }

    let n_def = defects.len();
    let mut matched_count = vec![0u8; n_def];
    let mut sum_weight = 0u64;

    for pair in &solution.pairs {
        let ui = pair.u.0 as usize;
        if ui >= n_nodes || defect_idx[ui] == NONE_U32 {
            return Err(WarpError::CertificateInvalid);
        }
        let du = defect_idx[ui] as usize;
        matched_count[du] = matched_count[du].saturating_add(1);
        match pair.v {
            Some(v) => {
                let vi = v.0 as usize;
                if vi >= n_nodes || defect_idx[vi] == NONE_U32 || vi == ui {
                    return Err(WarpError::CertificateInvalid);
                }
                let dv = defect_idx[vi] as usize;
                matched_count[dv] = matched_count[dv].saturating_add(1);
            }
            None => {
                if !graph.has_any_boundary {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
        sum_weight = sum_weight
            .checked_add(u64::from(pair.weight))
            .ok_or(WarpError::WeightOverflow)?;
    }

    if matched_count.iter().any(|&c| c != 1) {
        return Err(WarpError::CertificateInvalid);
    }
    if sum_weight != solution.total_weight || sum_weight != certificate.primal_weight {
        return Err(WarpError::CertificateInvalid);
    }

    let n_blossoms = certificate.blossom_duals.len();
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

    let mut b_depth = vec![0u32; n_blossoms];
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
        let mut chain = Vec::new();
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

    let mut deepest_blossom = vec![NONE_U32; n_def];
    let mut membership_count = vec![0u32; n_def];
    let mut seen_member_epoch = vec![0u32; n_def];

    for (bi, b) in certificate.blossom_duals.iter().enumerate() {
        let epoch = (bi + 1) as u32;
        let bd = b_depth[bi];
        for &node in &b.member_nodes {
            let ni = node.0 as usize;
            if ni >= n_nodes || defect_idx[ni] == NONE_U32 {
                return Err(WarpError::CertificateInvalid);
            }
            let di = defect_idx[ni] as usize;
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

    let mut b_children: Vec<Vec<usize>> = vec![Vec::new(); n_blossoms];
    let mut b_roots: Vec<usize> = Vec::new();
    for (i, &p) in b_parent.iter().enumerate() {
        if p == NONE_U32 {
            b_roots.push(i);
        } else {
            b_children[p as usize].push(i);
        }
    }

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
                for &child in &b_children[node] {
                    euler_stack.push((child, false));
                }
            }
        }
    }

    for (bi, b) in certificate.blossom_duals.iter().enumerate() {
        let bi_in = tin[bi];
        let bi_out = tout[bi];
        for &node in &b.member_nodes {
            let di = defect_idx[node.0 as usize] as usize;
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

    let mut anc_u: Vec<u32> = Vec::new();
    for pair in &solution.pairs {
        let du = defect_idx[pair.u.0 as usize] as usize;
        let yu = i64::from(certificate.node_duals_2x[pair.u.0 as usize]);
        match pair.v {
            Some(v) => {
                let dv = defect_idx[v.0 as usize] as usize;
                let yv = i64::from(certificate.node_duals_2x[v.0 as usize]);
                anc_u.clear();
                let mut cur = deepest_blossom[du];
                while cur != NONE_U32 {
                    anc_u.push(cur);
                    cur = b_parent[cur as usize];
                }
                let mut lca = NONE_U32;
                let mut sum_v = yv;
                let mut cur_v = deepest_blossom[dv];
                while cur_v != NONE_U32 {
                    if anc_u.contains(&cur_v) {
                        lca = cur_v;
                        break;
                    }
                    sum_v += i64::from(certificate.blossom_duals[cur_v as usize].z_2x);
                    cur_v = b_parent[cur_v as usize];
                }
                let mut sum_u = yu;
                for &b_anc in &anc_u {
                    if b_anc == lca {
                        break;
                    }
                    sum_u += i64::from(certificate.blossom_duals[b_anc as usize].z_2x);
                }
                if sum_u + sum_v != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                let mut total_u = yu;
                let mut cur = deepest_blossom[du];
                while cur != NONE_U32 {
                    total_u += i64::from(certificate.blossom_duals[cur as usize].z_2x);
                    cur = b_parent[cur as usize];
                }
                if total_u != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }

    verify_csr_moats(
        graph,
        defects,
        certificate,
        &b_parent,
        &b_depth,
        &deepest_blossom,
    )?;

    verify_csr_primal_paths(graph, solution)
}

fn verify_csr_primal_paths(
    graph: &CsrGraph,
    solution: &CsrMatchingSolution,
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    let mut dist: Vec<u64> = Vec::new();
    let mut touched: Vec<u32> = Vec::new();
    let mut heap: RadixHeap<u32> = RadixHeap::new();

    for pair in &solution.pairs {
        let u = pair.u.0;
        let ui = u as usize;
        let target = u64::from(pair.weight);

        match pair.v {
            None => {
                let bw2 = graph.bnd_weight_2x[ui];
                if bw2 != NO_BOUNDARY_W2X && u64::from((bw2 / 2) as u32) <= target {
                    continue;
                }
            }
            Some(v) => {
                let v_id = v.0;
                let lo = graph.row_ptr[ui] as usize;
                let hi = graph.row_ptr[ui + 1] as usize;
                let mut direct = false;
                for &e in &graph.adj[lo..hi] {
                    if e.to == v_id && u64::from((e.w_2x / 2) as u32) <= target {
                        direct = true;
                        break;
                    }
                }
                if direct {
                    continue;
                }
            }
        }

        if dist.is_empty() {
            dist.resize(n_nodes, u64::MAX);
        }
        heap.clear();
        touched.clear();
        dist[ui] = 0;
        touched.push(u);
        heap.push(0, u);

        let mut reachable = false;
        while let Some((d_cur_u32, x)) = heap.pop_min() {
            let d_cur = u64::from(d_cur_u32);
            let xi = x as usize;
            if d_cur > dist[xi] {
                continue;
            }
            if d_cur > target {
                break;
            }
            match pair.v {
                Some(target_v) => {
                    if x == target_v.0 {
                        reachable = true;
                        break;
                    }
                }
                None => {
                    let bw2 = graph.bnd_weight_2x[xi];
                    if bw2 != NO_BOUNDARY_W2X
                        && d_cur.saturating_add(u64::from((bw2 / 2) as u32)) <= target
                    {
                        reachable = true;
                        break;
                    }
                }
            }
            let lo = graph.row_ptr[xi] as usize;
            let hi = graph.row_ptr[xi + 1] as usize;
            for &e in &graph.adj[lo..hi] {
                let y = e.to;
                let yi = y as usize;
                let nd = d_cur.saturating_add(u64::from((e.w_2x / 2) as u32));
                if nd <= target && nd < dist[yi] {
                    if dist[yi] == u64::MAX {
                        touched.push(y);
                    }
                    dist[yi] = nd;
                    heap.push(nd as u32, y);
                }
            }
        }

        for &t in &touched {
            dist[t as usize] = u64::MAX;
        }
        touched.clear();
        heap.clear();

        if !reachable {
            return Err(WarpError::CertificateInvalid);
        }
    }

    Ok(())
}

fn verify_csr_moats(
    graph: &CsrGraph,
    defects: &[NodeId],
    certificate: &CsrDualCertificate,
    b_parent: &[u32],
    b_depth: &[u32],
    deepest_blossom: &[u32],
) -> Result<(), WarpError> {
    let n_nodes = graph.num_nodes as usize;
    let n_def = defects.len();
    let n_blossoms = certificate.blossom_duals.len();
    let total_regions = n_def + n_blossoms;

    let mut reg_owner = vec![NONE_U32; n_nodes];
    let mut reg_excess = vec![0i32; n_nodes];
    let mut reg_head = vec![NONE_U32; total_regions];
    let mut vert_next = vec![NONE_U32; n_nodes];

    let mut children_of: Vec<Vec<u32>> = vec![Vec::new(); n_blossoms];
    for (di, &d) in defects.iter().enumerate() {
        let r = di as u32;
        let vi = d.0 as usize;
        reg_owner[vi] = r;
        reg_excess[vi] = certificate.node_duals_2x[vi];
        reg_head[di] = d.0;
        let db = deepest_blossom[di];
        if db != NONE_U32 {
            children_of[db as usize].push(r);
        }
    }
    for (bi, &p) in b_parent.iter().enumerate() {
        if p != NONE_U32 {
            children_of[p as usize].push((n_def + bi) as u32);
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

    let mut b_order: Vec<usize> = (0..n_blossoms).collect();
    b_order.sort_by(|&a, &b| b_depth[b].cmp(&b_depth[a]));

    let mut seeds: Vec<(u32, i32)> = Vec::new();
    for bi in b_order {
        let r = (n_def + bi) as u32;
        let z = certificate.blossom_duals[bi].z_2x as i32;
        seeds.clear();
        for &child in &children_of[bi] {
            let mut v = reg_head[child as usize];
            while v != NONE_U32 {
                let vi = v as usize;
                let next = vert_next[vi];
                reg_owner[vi] = r;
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
                        if reg_owner[e.to as usize] != r {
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

    for u in 0..n_nodes {
        let ou = reg_owner[u];
        let ex_u = if ou == NONE_U32 { 0 } else { reg_excess[u] };
        let bw = graph.bnd_weight_2x[u];
        if bw != NO_BOUNDARY_W2X && ex_u > bw {
            return Err(WarpError::CertificateInvalid);
        }
        let lo = graph.row_ptr[u] as usize;
        let hi = graph.row_ptr[u + 1] as usize;
        for e in &graph.adj[lo..hi] {
            let v = e.to as usize;
            if v < u {
                continue;
            }
            let ov = reg_owner[v];
            if ou != ov {
                let ex_v = if ov == NONE_U32 { 0 } else { reg_excess[v] };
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
        if reg_owner[ui] != r || reg_excess[ui] != cur_ex {
            continue;
        }
        let bw = graph.bnd_weight_2x[ui];
        if bw != NO_BOUNDARY_W2X && cur_ex > bw {
            return Err(WarpError::CertificateInvalid);
        }
        let lo = graph.row_ptr[ui] as usize;
        let hi = graph.row_ptr[ui + 1] as usize;
        for e in &graph.adj[lo..hi] {
            let v = e.to;
            let vi = v as usize;
            let w_2x = e.w_2x;
            let ov = reg_owner[vi];
            if ov == r {
                let cand = cur_ex - w_2x;
                if cand > reg_excess[vi] {
                    reg_excess[vi] = cand;
                    prop_heap.push((max_ex - cand) as u32, v);
                }
            } else if ov != NONE_U32 {
                if i64::from(cur_ex) + i64::from(reg_excess[vi]) > i64::from(w_2x) {
                    return Err(WarpError::CertificateInvalid);
                }
            } else if cur_ex >= w_2x {
                let cand = cur_ex - w_2x;
                reg_owner[vi] = r;
                reg_excess[vi] = cand;
                vert_next[vi] = reg_head[r as usize];
                reg_head[r as usize] = v;
                if cand > 0 {
                    prop_heap.push((max_ex - cand) as u32, v);
                }
            }
        }
    }

    Ok(())
}
