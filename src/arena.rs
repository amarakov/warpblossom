use crate::bucket_queue::CircularBucketQueue;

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
    pub top_owner: Vec<u32>,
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
    pub edge_queue: CircularBucketQueue<u64>,
    pub shrink_queue: CircularBucketQueue<u64>,
    pub free_blossom_ids: Vec<u32>,
    pub unreclaimed_dead_blossoms: u32,
    pub unreclaimed_dead_pool_entries: usize,
    pub gc_runs: u32,
}

impl SolverArena {
    pub fn new(num_nodes: usize, bucket_radix: usize) -> Self {
        Self {
            num_nodes,
            num_defects: 0,
            top_owner: vec![NONE_U32; num_nodes],
            owner: vec![NONE_U32; num_nodes],
            source_leaf: vec![NONE_U32; num_nodes],
            vert_next: vec![NONE_U32; num_nodes],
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
            edge_queue: CircularBucketQueue::new(bucket_radix),
            shrink_queue: CircularBucketQueue::new(bucket_radix),
            free_blossom_ids: Vec::new(),
            unreclaimed_dead_blossoms: 0,
            unreclaimed_dead_pool_entries: 0,
            gc_runs: 0,
        }
    }

    pub fn clear_previous_solve(&mut self) {
        for r in 0..self.owned_head.len() {
            let mut v = self.owned_head[r];
            while v != NONE_U32 {
                let vi = v as usize;
                let next = self.vert_next[vi];
                self.top_owner[vi] = NONE_U32;
                self.owner[vi] = NONE_U32;
                self.source_leaf[vi] = NONE_U32;
                self.vert_next[vi] = NONE_U32;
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
        self.edge_queue.clear();
        self.shrink_queue.clear();
        self.free_blossom_ids.clear();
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
        let reg_threshold = (self.num_defects / 12).clamp(2_048, 524_288);
        let pool_threshold = (reg_threshold as usize).saturating_mul(8);
        self.unreclaimed_dead_blossoms >= reg_threshold
            || self.unreclaimed_dead_pool_entries >= pool_threshold
    }

    pub fn gc_dead_blossoms(&mut self) {
        let n_reg = self.state.len();
        let n_def = self.num_defects as usize;
        if n_reg <= n_def {
            self.unreclaimed_dead_blossoms = 0;
            self.unreclaimed_dead_pool_entries = 0;
            return;
        }

        for tid in 0..self.tree_head.len() {
            let mut prev = NONE_U32;
            let mut cur = self.tree_head[tid];
            while cur != NONE_U32 {
                let ci = cur as usize;
                let next = self.tree_next[ci];
                if self.state[ci] == STATE_DEAD {
                    if prev == NONE_U32 {
                        self.tree_head[tid] = next;
                    } else {
                        self.tree_next[prev as usize] = next;
                    }
                    self.tree_next[ci] = NONE_U32;
                    self.in_tree_list[ci] = NONE_U32;
                    self.tree_id[ci] = NONE_U32;
                    self.tree_parent[ci] = NONE_U32;
                } else {
                    prev = cur;
                }
                cur = next;
            }
        }

        let mut live_pool_len = 0usize;
        for r in n_def..n_reg {
            if self.state[r] != STATE_DEAD {
                live_pool_len += self.blossom_span[r].1 as usize;
            }
        }

        let pool_headroom = (live_pool_len / 8).max(1024);
        let mut new_children = Vec::with_capacity(live_pool_len + pool_headroom);
        let mut new_edges = Vec::with_capacity(live_pool_len + pool_headroom);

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
                self.in_tree_list[r] = NONE_U32;
                self.lca_stamp[r] = 0;
                self.blossom_span[r] = (0, 0);
                self.free_blossom_ids.push(r as u32);
            } else {
                let (old_start, len) = self.blossom_span[r];
                let s = old_start as usize;
                let l = len as usize;
                let new_start = new_children.len() as u32;
                new_children.extend_from_slice(&self.blossom_children_pool[s..s + l]);
                new_edges.extend_from_slice(&self.blossom_edges_pool[s..s + l]);
                self.blossom_span[r] = (new_start, len);
            }
        }
        self.free_blossom_ids.reverse();

        self.blossom_children_pool = new_children;
        self.blossom_edges_pool = new_edges;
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
    pub fn vertex_excess(&self, v: u32, time: i32) -> i32 {
        let vi = v as usize;
        let top = self.top_owner[vi];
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
    pub fn add_to_tree_list(&mut self, tid: u32, r: u32) {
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
        self.top_owner[peer_node as usize]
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
        assert!(arena.gc_runs >= 3);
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
}
