use crate::bucket_queue::CircularBucketQueue;

pub const NONE_U32: u32 = u32::MAX;
pub const BOUNDARY_SENTINEL: u32 = u32::MAX - 1;

pub const STATE_FROZEN: u8 = 0;
pub const STATE_PLUS: u8 = 1;
pub const STATE_MINUS: u8 = 2;
pub const STATE_DEAD: u8 = 3;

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
