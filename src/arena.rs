use crate::bucket_queue::CircularBucketQueue;
use crate::types::WarpError;

pub const NONE_U32: u32 = u32::MAX;
pub const BOUNDARY_SENTINEL: u32 = u32::MAX - 1;

pub const STATE_FROZEN: u8 = 0;
pub const STATE_PLUS: u8 = 1;
pub const STATE_MINUS: u8 = 2;
pub const STATE_DEAD: u8 = 3;

#[inline]
pub(crate) fn ensure_bounded_push_cap<T>(v: &mut Vec<T>, extra: usize) {
    let needed = v.len().saturating_add(extra);
    let cap = v.capacity();
    if needed > cap && cap >= 16_384 {
        let grow = (cap / 8).max(4096).max(needed - v.len());
        v.reserve_exact(grow);
    }
}

#[derive(Debug)]
pub struct SolverArena {
    pub num_nodes: usize,
    pub num_defects: u32,
    pub(crate) top_owner: Vec<u32>,
    pub owner: Vec<u32>,
    pub source_leaf: Vec<u32>,
    pub vert_next: Vec<u32>,
    pub frozen_excess: Vec<i32>,
    pub defect_region: Vec<u32>,
    pub leaf_node: Vec<u32>,
    pub parent_blossom: Vec<u32>,
    pub state: Vec<u8>,
    pub radius_offset: Vec<i32>,
    pub owned_head: Vec<u32>,
    pub match_region: Vec<u32>,
    pub match_my_leaf: Vec<u32>,
    pub match_peer_leaf: Vec<u32>,
    pub tree_id: Vec<u32>,
    pub tree_parent: Vec<u32>,
    pub parent_my_leaf: Vec<u32>,
    pub parent_peer_leaf: Vec<u32>,
    pub tree_next: Vec<u32>,
    pub(crate) tree_prev: Vec<u32>,
    pub in_tree_list: Vec<u32>,
    pub shrink_gen: Vec<u32>,
    pub lca_stamp: Vec<u32>,
    pub lca_epoch: u32,
    pub blossom_span: Vec<(u32, u32)>,
    pub blossom_children_pool: Vec<u32>,
    pub blossom_edges_pool: Vec<(u32, u32)>,
    pub tree_root_region: Vec<u32>,
    pub tree_head: Vec<u32>,
    pub dfs_stack: Vec<u32>,
    pub path_a: Vec<u32>,
    pub path_b: Vec<u32>,
    pub new_children: Vec<u32>,
    pub new_edges: Vec<(u32, u32)>,
    pub requeue_regions: Vec<u32>,
    pub rebase_stack: Vec<(u32, u32)>,
    pub edge_queue: CircularBucketQueue<u32>,
    pub shrink_queue: CircularBucketQueue<u64>,
    pub(crate) free_blossom_ids: Vec<u32>,
    pub(crate) active_tree_ids: Vec<u32>,
    pub(crate) live_pool_entries: usize,
    pub(crate) unreclaimed_dead_blossoms: u32,
    pub(crate) unreclaimed_dead_pool_entries: usize,
    pub(crate) gc_runs: u32,
}

impl SolverArena {
    pub fn new(num_nodes: usize, bucket_radix: usize) -> Self {
        Self {
            num_nodes,
            num_defects: 0,
            top_owner: vec![0u32; num_nodes],
            owner: vec![NONE_U32; num_nodes],
            source_leaf: vec![0u32; num_nodes],
            vert_next: vec![0u32; num_nodes],
            frozen_excess: vec![0; num_nodes],
            defect_region: vec![NONE_U32; num_nodes],
            leaf_node: Vec::new(),
            parent_blossom: Vec::new(),
            state: Vec::new(),
            radius_offset: Vec::new(),
            owned_head: Vec::new(),
            match_region: Vec::new(),
            match_my_leaf: Vec::new(),
            match_peer_leaf: Vec::new(),
            tree_id: Vec::new(),
            tree_parent: Vec::new(),
            parent_my_leaf: Vec::new(),
            parent_peer_leaf: Vec::new(),
            tree_next: Vec::new(),
            tree_prev: Vec::new(),
            in_tree_list: Vec::new(),
            shrink_gen: Vec::new(),
            lca_stamp: Vec::new(),
            lca_epoch: 0,
            blossom_span: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            tree_root_region: Vec::new(),
            tree_head: Vec::new(),
            dfs_stack: Vec::new(),
            path_a: Vec::new(),
            path_b: Vec::new(),
            new_children: Vec::new(),
            new_edges: Vec::new(),
            requeue_regions: Vec::new(),
            rebase_stack: Vec::new(),
            edge_queue: CircularBucketQueue::new(bucket_radix),
            shrink_queue: CircularBucketQueue::new(bucket_radix),
            free_blossom_ids: Vec::new(),
            active_tree_ids: Vec::new(),
            live_pool_entries: 0,
            unreclaimed_dead_blossoms: 0,
            unreclaimed_dead_pool_entries: 0,
            gc_runs: 0,
        }
    }

    #[inline]
    pub fn gc_runs(&self) -> u32 {
        self.gc_runs
    }

    #[inline]
    fn reserve_exact_to<T>(v: &mut Vec<T>, target: usize) {
        if v.capacity() < target {
            let extra = target - v.len();
            if target >= 16_384 || v.capacity() == 0 {
                v.reserve_exact(extra);
            } else {
                v.reserve(extra);
            }
        }
    }

    pub fn reserve_regions(&mut self, cap: usize) {
        Self::reserve_exact_to(&mut self.leaf_node, cap);
        Self::reserve_exact_to(&mut self.parent_blossom, cap);
        Self::reserve_exact_to(&mut self.state, cap);
        Self::reserve_exact_to(&mut self.radius_offset, cap);
        Self::reserve_exact_to(&mut self.owned_head, cap);
        Self::reserve_exact_to(&mut self.match_region, cap);
        Self::reserve_exact_to(&mut self.match_my_leaf, cap);
        Self::reserve_exact_to(&mut self.match_peer_leaf, cap);
        Self::reserve_exact_to(&mut self.tree_id, cap);
        Self::reserve_exact_to(&mut self.tree_parent, cap);
        Self::reserve_exact_to(&mut self.parent_my_leaf, cap);
        Self::reserve_exact_to(&mut self.parent_peer_leaf, cap);
        Self::reserve_exact_to(&mut self.tree_next, cap);
        Self::reserve_exact_to(&mut self.tree_prev, cap);
        Self::reserve_exact_to(&mut self.in_tree_list, cap);
        Self::reserve_exact_to(&mut self.shrink_gen, cap);
        Self::reserve_exact_to(&mut self.lca_stamp, cap);
        Self::reserve_exact_to(&mut self.blossom_span, cap);
    }

    pub fn reserve_for_defects(&mut self, n_def: usize) {
        let capped = n_def.min(self.defect_region.len());
        self.reserve_regions(capped.saturating_add(capped / 8));
    }

    #[inline]
    pub fn register_tree(&mut self, root: u32) -> u32 {
        let tid = self.tree_root_region.len() as u32;
        self.tree_root_region.push(root);
        self.tree_head.push(NONE_U32);
        self.active_tree_ids.push(tid);
        tid
    }

    pub fn clear_previous_solve(&mut self) {
        for r in 0..self.owned_head.len() {
            let mut v = self.owned_head[r];
            while v != NONE_U32 {
                let vi = v as usize;
                let next = self.vert_next[vi];
                self.top_owner[vi] = 0;
                self.owner[vi] = NONE_U32;
                self.source_leaf[vi] = 0;
                self.vert_next[vi] = 0;
                self.frozen_excess[vi] = 0;
                v = next;
            }
        }
        for r in 0..(self.num_defects as usize) {
            let d = self.leaf_node[r] as usize;
            self.defect_region[d] = NONE_U32;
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
        self.tree_id.clear();
        self.tree_parent.clear();
        self.parent_my_leaf.clear();
        self.parent_peer_leaf.clear();
        self.tree_next.clear();
        self.tree_prev.clear();
        self.in_tree_list.clear();
        self.shrink_gen.clear();
        self.lca_stamp.clear();
        self.lca_epoch = 0;
        self.blossom_span.clear();
        self.blossom_children_pool.clear();
        self.blossom_edges_pool.clear();
        self.tree_root_region.clear();
        self.tree_head.clear();
        self.dfs_stack.clear();
        self.path_a.clear();
        self.path_b.clear();
        self.new_children.clear();
        self.new_edges.clear();
        self.requeue_regions.clear();
        self.rebase_stack.clear();
        self.edge_queue.clear();
        self.shrink_queue.clear();
        self.free_blossom_ids.clear();
        self.active_tree_ids.clear();
        self.live_pool_entries = 0;
        self.unreclaimed_dead_blossoms = 0;
        self.unreclaimed_dead_pool_entries = 0;
        self.gc_runs = 0;
    }

    #[inline]
    pub fn push_region(
        &mut self,
        leaf: u32,
        init_state: u8,
        init_radius_offset: i32,
        init_owned_head: u32,
        init_tree_id: u32,
    ) -> u32 {
        let id = self.state.len() as u32;
        ensure_bounded_push_cap(&mut self.leaf_node, 1);
        ensure_bounded_push_cap(&mut self.parent_blossom, 1);
        ensure_bounded_push_cap(&mut self.state, 1);
        ensure_bounded_push_cap(&mut self.radius_offset, 1);
        ensure_bounded_push_cap(&mut self.owned_head, 1);
        ensure_bounded_push_cap(&mut self.match_region, 1);
        ensure_bounded_push_cap(&mut self.match_my_leaf, 1);
        ensure_bounded_push_cap(&mut self.match_peer_leaf, 1);
        ensure_bounded_push_cap(&mut self.tree_id, 1);
        ensure_bounded_push_cap(&mut self.tree_parent, 1);
        ensure_bounded_push_cap(&mut self.parent_my_leaf, 1);
        ensure_bounded_push_cap(&mut self.parent_peer_leaf, 1);
        ensure_bounded_push_cap(&mut self.tree_next, 1);
        ensure_bounded_push_cap(&mut self.tree_prev, 1);
        ensure_bounded_push_cap(&mut self.in_tree_list, 1);
        ensure_bounded_push_cap(&mut self.shrink_gen, 1);
        ensure_bounded_push_cap(&mut self.lca_stamp, 1);
        ensure_bounded_push_cap(&mut self.blossom_span, 1);
        self.leaf_node.push(leaf);
        self.parent_blossom.push(NONE_U32);
        self.state.push(init_state);
        self.radius_offset.push(init_radius_offset);
        self.owned_head.push(init_owned_head);
        self.match_region.push(NONE_U32);
        self.match_my_leaf.push(NONE_U32);
        self.match_peer_leaf.push(NONE_U32);
        self.tree_id.push(init_tree_id);
        self.tree_parent.push(NONE_U32);
        self.parent_my_leaf.push(NONE_U32);
        self.parent_peer_leaf.push(NONE_U32);
        self.tree_next.push(NONE_U32);
        self.tree_prev.push(NONE_U32);
        self.in_tree_list.push(NONE_U32);
        self.shrink_gen.push(0);
        self.lca_stamp.push(0);
        self.blossom_span.push((0, 0));
        id
    }

    #[inline]
    pub fn alloc_blossom_region(
        &mut self,
        init_state: u8,
        init_radius_offset: i32,
        init_tree_id: u32,
    ) -> u32 {
        if let Some(id) = self.free_blossom_ids.pop() {
            let i = id as usize;
            debug_assert!(id >= self.num_defects);
            debug_assert_eq!(self.state[i], STATE_DEAD);
            debug_assert_eq!(self.owned_head[i], NONE_U32);
            self.leaf_node[i] = NONE_U32;
            self.parent_blossom[i] = NONE_U32;
            self.state[i] = init_state;
            self.radius_offset[i] = init_radius_offset;
            self.owned_head[i] = NONE_U32;
            self.match_region[i] = NONE_U32;
            self.match_my_leaf[i] = NONE_U32;
            self.match_peer_leaf[i] = NONE_U32;
            self.tree_id[i] = init_tree_id;
            self.tree_parent[i] = NONE_U32;
            self.parent_my_leaf[i] = NONE_U32;
            self.parent_peer_leaf[i] = NONE_U32;
            self.tree_next[i] = NONE_U32;
            self.tree_prev[i] = NONE_U32;
            self.in_tree_list[i] = NONE_U32;
            self.shrink_gen[i] = self.shrink_gen[i].wrapping_add(1);
            self.lca_stamp[i] = 0;
            self.blossom_span[i] = (0, 0);
            id
        } else {
            self.push_region(NONE_U32, init_state, init_radius_offset, NONE_U32, init_tree_id)
        }
    }

    #[inline]
    pub fn should_gc_dead_blossoms(&self) -> bool {
        let reg_threshold = (self.state.len() / 8).max(2_048);
        let pool_floor = reg_threshold.saturating_mul(4).max(16_384);
        let pool_trigger = self.unreclaimed_dead_pool_entries >= pool_floor
            && self.unreclaimed_dead_pool_entries.saturating_mul(2)
                >= self.blossom_children_pool.len();
        (self.unreclaimed_dead_blossoms as usize) >= reg_threshold || pool_trigger
    }

    pub fn gc_dead_blossoms(&mut self) {
        let n_reg = self.state.len();
        let n_def = self.num_defects as usize;
        if n_reg <= n_def {
            self.unreclaimed_dead_blossoms = 0;
            self.unreclaimed_dead_pool_entries = 0;
            return;
        }

        let mut write_tid = 0usize;
        for read_tid in 0..self.active_tree_ids.len() {
            let tid = self.active_tree_ids[read_tid];
            let ti = tid as usize;
            if self.tree_head[ti] == NONE_U32 {
                continue;
            }
            let mut prev = NONE_U32;
            let mut cur = self.tree_head[ti];
            while cur != NONE_U32 {
                let ci = cur as usize;
                if self.in_tree_list[ci] != tid {
                    if prev == NONE_U32 {
                        self.tree_head[ti] = NONE_U32;
                    } else {
                        self.tree_next[prev as usize] = NONE_U32;
                    }
                    break;
                }
                let next = self.tree_next[ci];
                if self.state[ci] == STATE_DEAD {
                    if prev == NONE_U32 {
                        self.tree_head[ti] = next;
                    } else {
                        self.tree_next[prev as usize] = next;
                    }
                    if next != NONE_U32 && self.in_tree_list[next as usize] == tid {
                        self.tree_prev[next as usize] = prev;
                    }
                    self.tree_next[ci] = NONE_U32;
                    self.tree_prev[ci] = NONE_U32;
                    self.in_tree_list[ci] = NONE_U32;
                    self.tree_id[ci] = NONE_U32;
                    self.tree_parent[ci] = NONE_U32;
                } else {
                    prev = cur;
                }
                cur = next;
            }
            if self.tree_head[ti] != NONE_U32 {
                self.active_tree_ids[write_tid] = tid;
                write_tid += 1;
            }
        }
        self.active_tree_ids.truncate(write_tid);

        let live_pool_len = self.live_pool_entries;
        let pool_headroom = (live_pool_len / 8).max(1024);
        let est_live = (n_reg - n_def)
            .saturating_sub(self.unreclaimed_dead_blossoms as usize + self.free_blossom_ids.len());
        let mut live_spans: Vec<(u32, u32)> = Vec::with_capacity(est_live);

        self.free_blossom_ids.clear();
        for r in n_def..n_reg {
            if self.state[r] == STATE_DEAD {
                debug_assert_eq!(self.owned_head[r], NONE_U32);
                self.leaf_node[r] = NONE_U32;
                self.parent_blossom[r] = NONE_U32;
                self.radius_offset[r] = 0;
                self.match_region[r] = NONE_U32;
                self.match_my_leaf[r] = NONE_U32;
                self.match_peer_leaf[r] = NONE_U32;
                self.tree_id[r] = NONE_U32;
                self.tree_parent[r] = NONE_U32;
                self.parent_my_leaf[r] = NONE_U32;
                self.parent_peer_leaf[r] = NONE_U32;
                self.tree_next[r] = NONE_U32;
                self.tree_prev[r] = NONE_U32;
                self.in_tree_list[r] = NONE_U32;
                self.lca_stamp[r] = 0;
                self.blossom_span[r] = (0, 0);
                self.free_blossom_ids.push(r as u32);
            } else {
                live_spans.push((self.blossom_span[r].0, r as u32));
            }
        }
        self.free_blossom_ids.reverse();

        live_spans.sort_unstable_by_key(|&(start, _)| start);
        let mut write_pos = 0usize;
        for (old_start, r) in live_spans {
            let ri = r as usize;
            let len = self.blossom_span[ri].1;
            let src = old_start as usize;
            let l = len as usize;
            debug_assert!(src >= write_pos);
            if src != write_pos {
                self.blossom_children_pool
                    .copy_within(src..src + l, write_pos);
                self.blossom_edges_pool
                    .copy_within(src..src + l, write_pos);
                self.blossom_span[ri] = (write_pos as u32, len);
            }
            write_pos += l;
        }
        debug_assert_eq!(write_pos, live_pool_len);
        self.blossom_children_pool.truncate(live_pool_len);
        self.blossom_edges_pool.truncate(live_pool_len);
        let target_cap = live_pool_len + pool_headroom;
        if self.blossom_children_pool.capacity() > target_cap.saturating_add(target_cap / 4) {
            self.blossom_children_pool.shrink_to(target_cap);
        }
        if self.blossom_edges_pool.capacity() > target_cap.saturating_add(target_cap / 4) {
            self.blossom_edges_pool.shrink_to(target_cap);
        }
        self.unreclaimed_dead_blossoms = 0;
        self.unreclaimed_dead_pool_entries = 0;
        self.gc_runs += 1;
    }

    #[inline]
    pub fn current_radius(&self, r: u32, time: i32) -> i32 {
        let ri = r as usize;
        match self.state[ri] {
            STATE_PLUS => self.radius_offset[ri] + time,
            STATE_MINUS => self.radius_offset[ri] - time,
            _ => self.radius_offset[ri],
        }
    }

    #[inline]
    pub fn top_owner_of(&self, v: u32) -> u32 {
        self.top_owner[v as usize].wrapping_sub(1)
    }

    #[inline]
    pub fn set_top_owner(&mut self, v: u32, r: u32) {
        debug_assert!(r == NONE_U32 || r < u32::MAX - 1);
        self.top_owner[v as usize] = r.wrapping_add(1);
    }

    #[inline]
    pub fn vertex_excess(&self, v: u32, time: i32) -> i32 {
        let vi = v as usize;
        let top = self.top_owner[vi].wrapping_sub(1);
        if top == NONE_U32 {
            return 0;
        }
        self.frozen_excess[vi] + self.current_radius(top, time)
    }

    #[inline]
    pub fn set_region_state(&mut self, r: u32, new_state: u8, time: i32) {
        let ri = r as usize;
        let cur_r = self.current_radius(r, time);
        self.state[ri] = new_state;
        self.radius_offset[ri] = match new_state {
            STATE_PLUS => cur_r - time,
            STATE_MINUS => cur_r + time,
            _ => cur_r,
        };
        self.shrink_gen[ri] = self.shrink_gen[ri].wrapping_add(1);
    }

    #[inline]
    pub fn checked_current_radius(&self, r: u32, time: i32) -> Result<i64, WarpError> {
        let ri = r as usize;
        let off = i64::from(self.radius_offset[ri]);
        let t = i64::from(time);
        match self.state[ri] {
            STATE_PLUS => off.checked_add(t).ok_or(WarpError::WeightOverflow),
            STATE_MINUS => off.checked_sub(t).ok_or(WarpError::WeightOverflow),
            _ => Ok(off),
        }
    }

    #[inline]
    pub fn checked_vertex_excess(&self, v: u32, time: i32) -> Result<i64, WarpError> {
        let vi = v as usize;
        let top = self.top_owner[vi].wrapping_sub(1);
        if top == NONE_U32 {
            return Ok(0);
        }
        let rad = self.checked_current_radius(top, time)?;
        i64::from(self.frozen_excess[vi])
            .checked_add(rad)
            .ok_or(WarpError::WeightOverflow)
    }

    #[inline]
    pub fn checked_set_region_state(
        &mut self,
        r: u32,
        new_state: u8,
        time: i32,
    ) -> Result<(), WarpError> {
        let ri = r as usize;
        let cur_r = self.checked_current_radius(r, time)?;
        let t = i64::from(time);
        let new_off = match new_state {
            STATE_PLUS => cur_r.checked_sub(t).ok_or(WarpError::WeightOverflow)?,
            STATE_MINUS => cur_r.checked_add(t).ok_or(WarpError::WeightOverflow)?,
            _ => cur_r,
        };
        let off_i32 = i32::try_from(new_off).map_err(|_| WarpError::WeightOverflow)?;
        self.state[ri] = new_state;
        self.radius_offset[ri] = off_i32;
        self.shrink_gen[ri] = self.shrink_gen[ri].wrapping_add(1);
        Ok(())
    }

    #[inline]
    pub fn unlink_from_tree_list(&mut self, r: u32) {
        let ri = r as usize;
        let old_tid = self.in_tree_list[ri];
        if old_tid == NONE_U32 {
            return;
        }
        let prev = self.tree_prev[ri];
        let next = self.tree_next[ri];
        if prev == NONE_U32 {
            let ti = old_tid as usize;
            if self.tree_head[ti] == r {
                self.tree_head[ti] = next;
            }
        } else if self.in_tree_list[prev as usize] == old_tid {
            self.tree_next[prev as usize] = next;
        }
        if next != NONE_U32 && self.in_tree_list[next as usize] == old_tid {
            self.tree_prev[next as usize] = prev;
        }
        self.tree_prev[ri] = NONE_U32;
        self.tree_next[ri] = NONE_U32;
        self.in_tree_list[ri] = NONE_U32;
    }

    #[inline]
    pub fn add_to_tree_list(&mut self, tid: u32, r: u32) {
        let ri = r as usize;
        let cur_tid = self.in_tree_list[ri];
        if cur_tid == tid {
            return;
        }
        if cur_tid != NONE_U32 {
            self.unlink_from_tree_list(r);
        }
        let ti = tid as usize;
        let old_head = self.tree_head[ti];
        self.tree_prev[ri] = NONE_U32;
        self.tree_next[ri] = old_head;
        self.in_tree_list[ri] = tid;
        if old_head != NONE_U32 && self.in_tree_list[old_head as usize] == tid {
            self.tree_prev[old_head as usize] = r;
        }
        self.tree_head[ti] = r;
    }

    #[inline]
    pub fn direct_child_containing(&self, blossom: u32, leaf: u32) -> u32 {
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
    pub fn tree_parent_top(&self, r: u32) -> u32 {
        let p = self.tree_parent[r as usize];
        if p == NONE_U32 {
            return NONE_U32;
        }
        let peer_leaf = self.parent_peer_leaf[r as usize];
        let peer_node = self.leaf_node[peer_leaf as usize];
        self.top_owner[peer_node as usize].wrapping_sub(1)
    }

    #[inline]
    pub fn next_lca_epoch(&mut self) -> u32 {
        self.lca_epoch = self.lca_epoch.wrapping_add(1);
        if self.lca_epoch == 0 {
            self.lca_stamp.fill(0);
            self.lca_epoch = 1;
        }
        self.lca_epoch
    }

    #[inline]
    pub fn next_lca_epoch_pair(&mut self) -> (u32, u32) {
        if self.lca_epoch >= u32::MAX - 1 {
            self.lca_stamp.fill(0);
            self.lca_epoch = 0;
        }
        let a = self.lca_epoch + 1;
        let b = self.lca_epoch + 2;
        self.lca_epoch = b;
        (a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certificate::verify_primal_dual_certificate;
    use crate::grid::ImplicitGrid;
    use crate::serial_blossom::solve_serial;
    use crate::types::{NodeId, SolverConfig, Topology, WeightMode};

    #[test]
    fn ensure_bounded_push_cap_uses_1_125x_growth_above_64k() {
        let mut v: Vec<u32> = Vec::with_capacity(70_000);
        v.resize(70_000, 1);
        let old_cap = v.capacity();
        assert!(old_cap >= 65_536);
        ensure_bounded_push_cap(&mut v, 1);
        v.push(2);
        let new_cap = v.capacity();
        assert!(new_cap > old_cap);
        assert!(
            new_cap <= old_cap + (old_cap / 8).max(4096) + 64,
            "expected ~1.125x growth, got {} -> {}",
            old_cap,
            new_cap
        );
        assert!(new_cap < old_cap + old_cap / 2);
    }

    #[test]
    fn solver_arena_dead_blossom_gc_reclaims_slots_and_pools() {
        let w = 224u32;
        let h = 224u32;
        let topo = Topology::TorusGrid2D {
            width: w,
            height: h,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let mut defects = Vec::new();
        let mut state = 0xDEAD_BEEF_1234_5678u64;
        for u in 0..(w * h) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if (state & 1) == 0 {
                defects.push(NodeId(u));
            }
        }
        if (defects.len() & 1) != 0 {
            defects.pop();
        }

        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut arena = SolverArena::new((w * h) as usize, cfg.bucket_queue_radix);
        let (sol, cert_opt) = solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &cfg,
            &mut arena,
            &defects,
            None,
            true,
        )
        .expect("serial solve");
        let cert = cert_opt.expect("cert");
        verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &sol,
            &cert,
        )
        .expect("valid cert");

        let naive_len = (arena.num_defects as usize) + (sol.stats.blossoms_created as usize);
        let live_blossoms = arena.state[(arena.num_defects as usize)..]
            .iter()
            .filter(|&&s| s != STATE_DEAD)
            .count();
        assert!(sol.stats.blossoms_expanded > 8_000);
        assert!(arena.gc_runs >= 2);
        assert!(
            arena.state.len() + (sol.stats.blossoms_expanded as usize) / 2 < naive_len,
            "state.len()={} naive_len={} defects={} created={} expanded={} live={} gc_runs={}",
            arena.state.len(),
            naive_len,
            arena.num_defects,
            sol.stats.blossoms_created,
            sol.stats.blossoms_expanded,
            live_blossoms,
            arena.gc_runs
        );
        assert!(
            arena.blossom_children_pool.len() < (sol.stats.blossoms_created as usize) * 2,
            "pool_len={} created={}",
            arena.blossom_children_pool.len(),
            sol.stats.blossoms_created
        );
    }

    #[test]
    fn solver_arena_cross_tree_tree_head_unlink_and_gc_safety() {
        let mut arena = SolverArena::new(16, 64);
        let a = arena.push_region(0, STATE_PLUS, 0, 0, NONE_U32);
        let c = arena.push_region(1, STATE_PLUS, 0, 1, NONE_U32);
        let d = arena.push_region(2, STATE_PLUS, 0, 2, NONE_U32);
        let e = arena.push_region(3, STATE_PLUS, 0, 3, NONE_U32);
        arena.num_defects = 4;
        let b = arena.push_region(NONE_U32, STATE_MINUS, 0, NONE_U32, NONE_U32);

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
            cur = arena.tree_next[cur as usize];
        }
        assert_eq!(list1, vec![a, c]);
        assert_eq!(arena.tree_prev[a as usize], NONE_U32);
        assert_eq!(arena.tree_next[a as usize], c);
        assert_eq!(arena.tree_prev[c as usize], a);
        assert_eq!(arena.tree_next[c as usize], NONE_U32);
        assert_eq!(arena.tree_prev[b as usize], NONE_U32);
        assert_eq!(arena.tree_next[b as usize], d);
        assert_eq!(arena.tree_prev[d as usize], b);

        arena.state[b as usize] = STATE_DEAD;
        arena.unreclaimed_dead_blossoms = 1;
        arena.tree_next[a as usize] = b;

        arena.gc_dead_blossoms();

        assert_eq!(arena.tree_next[a as usize], NONE_U32);
        assert_eq!(arena.in_tree_list[b as usize], NONE_U32);

        let mut list2 = Vec::new();
        let mut cur2 = arena.tree_head[tid2 as usize];
        while cur2 != NONE_U32 {
            list2.push(cur2);
            cur2 = arena.tree_next[cur2 as usize];
        }
        assert_eq!(list2, vec![d, e]);
        assert!(arena.free_blossom_ids.contains(&b));
        assert_eq!(arena.tree_prev[d as usize], NONE_U32);
        assert_eq!(arena.tree_next[d as usize], e);
        assert_eq!(arena.tree_prev[e as usize], d);
        assert_eq!(arena.tree_next[e as usize], NONE_U32);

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
        assert_eq!(arena.tree_next[n0 as usize], n2);
        assert_eq!(arena.tree_prev[n2 as usize], n0);
        assert_eq!(arena.tree_prev[n1 as usize], NONE_U32);
        assert_eq!(arena.tree_next[n1 as usize], NONE_U32);
        assert_eq!(arena.in_tree_list[n1 as usize], NONE_U32);

        arena.unlink_from_tree_list(n0);
        assert_eq!(arena.tree_head[tid3 as usize], n2);
        assert_eq!(arena.tree_prev[n2 as usize], NONE_U32);
        assert_eq!(arena.tree_next[n2 as usize], n3);
        assert_eq!(arena.tree_prev[n3 as usize], n2);

        arena.unlink_from_tree_list(n3);
        assert_eq!(arena.tree_head[tid3 as usize], n2);
        assert_eq!(arena.tree_prev[n2 as usize], NONE_U32);
        assert_eq!(arena.tree_next[n2 as usize], NONE_U32);

        arena.unlink_from_tree_list(n2);
        assert_eq!(arena.tree_head[tid3 as usize], NONE_U32);
    }

    #[test]
    fn solver_arena_multi_solve_reuse_and_warm_snapshot_after_gc() {
        let l = 224u32;
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let gen_defs = |seed: u64| -> Vec<NodeId> {
            let mut s = seed;
            let mut out = Vec::new();
            for u in 0..(l * l) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                if (s & 1) == 0 {
                    out.push(NodeId(u));
                }
            }
            if (out.len() & 1) != 0 {
                out.pop();
            }
            out
        };
        let defs1 = gen_defs(0x1111_2222_3333_4444);
        let defs2 = gen_defs(0x5555_6666_7777_8888);

        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = crate::WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
            .expect("serial solver");
        let (sol1, cert1) = solver
            .solve_with_certificate(&defs1, None)
            .expect("solve 1");
        solver
            .verify_certificate(&defs1, None, &sol1, &cert1)
            .expect("cert 1");

        let (sol2, warm2) = solver
            .solve_with_warm_state(&defs2, None)
            .expect("solve 2 with warm");
        let mut defs3 = defs2.clone();
        for u in 0..32u32 {
            let n = NodeId(u * l + u);
            if let Some(pos) = defs3.iter().position(|&d| d == n) {
                defs3.swap_remove(pos);
            } else {
                defs3.push(n);
            }
        }
        if (defs3.len() & 1) != 0 {
            defs3.pop();
        }
        let (sol3_warm, _warm3, cert3) = solver
            .re_solve_incremental_with_certificate(&warm2, &defs3, None)
            .expect("incremental warm from serial gc");
        solver
            .verify_certificate(&defs3, None, &sol3_warm, &cert3)
            .expect("cert 3");
        let (sol3_cold, _) = solver
            .solve_with_certificate(&defs3, None)
            .expect("cold 3");
        assert_eq!(sol3_warm.total_weight, sol3_cold.total_weight);
        assert_eq!(sol2.dual_objective_2x, (sol2.total_weight as i64) * 2);

        let mut arena = SolverArena::new((l * l) as usize, cfg.bucket_queue_radix);
        let (s_a, c_a) =
            solve_serial(&grid, WeightMode::UnitWeight, &cfg, &mut arena, &defs1, None, true)
                .expect("arena solve 1");
        assert!(arena.gc_runs() >= 2);
        verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defs1,
            None,
            &s_a,
            &c_a.expect("c_a"),
        )
        .expect("verify a");
        let (s_b, c_b) =
            solve_serial(&grid, WeightMode::UnitWeight, &cfg, &mut arena, &defs2, None, true)
                .expect("arena solve 2");
        assert!(arena.gc_runs() >= 2);
        verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defs2,
            None,
            &s_b,
            &c_b.expect("c_b"),
        )
        .expect("verify b");
    }

    #[test]
    fn solver_arena_zero_page_raw_top_owner_and_clear_invariants() {
        let mut arena = SolverArena::new(64, 64);
        assert!(arena.top_owner.iter().all(|&x| x == 0));
        assert!(arena.source_leaf.iter().all(|&x| x == 0));
        assert!(arena.vert_next.iter().all(|&x| x == 0));
        assert!(arena.frozen_excess.iter().all(|&x| x == 0));
        assert_eq!(arena.top_owner_of(0), NONE_U32);
        arena.set_top_owner(0, 0);
        assert_eq!(arena.top_owner[0], 1);
        assert_eq!(arena.top_owner_of(0), 0);
        arena.set_top_owner(0, NONE_U32);
        assert_eq!(arena.top_owner[0], 0);
        assert_eq!(arena.top_owner_of(0), NONE_U32);

        let grid = ImplicitGrid::new(Topology::TorusGrid2D {
            width: 8,
            height: 8,
        })
        .expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let defects = [NodeId(0), NodeId(3), NodeId(16), NodeId(21)];
        let _ = solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &cfg,
            &mut arena,
            &defects,
            None,
            false,
        )
        .expect("solve");
        arena.clear_previous_solve();
        assert!(arena.top_owner.iter().all(|&x| x == 0));
        assert!(arena.source_leaf.iter().all(|&x| x == 0));
        assert!(arena.vert_next.iter().all(|&x| x == 0));
        assert!(arena.frozen_excess.iter().all(|&x| x == 0));
    }

    #[test]
    fn solver_arena_gc_physical_pool_order_with_recycled_lower_id() {
        let mut arena = SolverArena::new(32, 64);
        arena.num_defects = 4;
        for i in 0..4u32 {
            let r = arena.push_region(i, STATE_FROZEN, 0, NONE_U32, NONE_U32);
            assert_eq!(r, i);
        }
        let b0 = arena.alloc_blossom_region(STATE_FROZEN, 0, NONE_U32);
        let b1 = arena.alloc_blossom_region(STATE_FROZEN, 0, NONE_U32);
        let s0 = arena.blossom_children_pool.len() as u32;
        arena.blossom_children_pool.extend_from_slice(&[10, 11, 12]);
        arena
            .blossom_edges_pool
            .extend_from_slice(&[(10, 11), (11, 12), (12, 10)]);
        arena.blossom_span[b0 as usize] = (s0, 3);
        let s1 = arena.blossom_children_pool.len() as u32;
        arena
            .blossom_children_pool
            .extend_from_slice(&[20, 21, 22, 23, 24]);
        arena
            .blossom_edges_pool
            .extend_from_slice(&[(20, 21), (21, 22), (22, 23), (23, 24), (24, 20)]);
        arena.blossom_span[b1 as usize] = (s1, 5);
        arena.live_pool_entries = 8;

        arena.state[b0 as usize] = STATE_DEAD;
        arena.live_pool_entries -= 3;
        arena.free_blossom_ids.push(b0);
        arena.unreclaimed_dead_blossoms = 1;
        arena.unreclaimed_dead_pool_entries = 3;

        let b_recycled = arena.alloc_blossom_region(STATE_FROZEN, 0, NONE_U32);
        assert_eq!(b_recycled, b0);
        let s_rec = arena.blossom_children_pool.len() as u32;
        arena
            .blossom_children_pool
            .extend_from_slice(&[30, 31, 32, 33]);
        arena
            .blossom_edges_pool
            .extend_from_slice(&[(30, 31), (31, 32), (32, 33), (33, 30)]);
        arena.blossom_span[b_recycled as usize] = (s_rec, 4);
        arena.live_pool_entries += 4;
        assert!(arena.blossom_span[b_recycled as usize].0 > arena.blossom_span[b1 as usize].0);

        arena.gc_dead_blossoms();
        assert_eq!(arena.blossom_span[b1 as usize], (0, 5));
        assert_eq!(arena.blossom_span[b_recycled as usize], (5, 4));
        assert_eq!(
            &arena.blossom_children_pool[..],
            &[20, 21, 22, 23, 24, 30, 31, 32, 33]
        );
        assert_eq!(
            &arena.blossom_edges_pool[..],
            &[
                (20, 21),
                (21, 22),
                (22, 23),
                (23, 24),
                (24, 20),
                (30, 31),
                (31, 32),
                (32, 33),
                (33, 30),
            ]
        );
    }
}
