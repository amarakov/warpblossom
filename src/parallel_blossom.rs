use crate::arena::{
    BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_MINUS, STATE_PLUS,
};
use crate::bucket_queue::CircularBucketQueue;
use crate::grid::{ImplicitGrid, DIR_BOUNDARY, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP};
use crate::traits::{DualGridMetric, MwpmBackend};
use crate::types::{
    BlossomDualEntry, BlossomId, DualCertificate, GridEdgeWeights, MatchedPair, MatchingSolution,
    NodeId, SolveStats, SolverConfig, Topology, WarpError, WeightMode,
};
use crate::warm_start::WarmArenaSnapshot;
use crate::WarpBlossomSolver;
use rayon::prelude::*;
use std::time::Instant;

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

    #[inline]
    const fn local_to_global(self, local: u32, global_w: u32) -> u32 {
        let tw = self.width();
        let gx = self.x0 + (local % tw);
        let gy = self.y0 + (local / tw);
        gy * global_w + gx
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TileStep {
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
const fn pack_edge_event(u: u32, dir: u8) -> u64 {
    ((u as u64) << 3) | (dir as u64)
}

#[inline]
const fn unpack_edge_event(packed: u64) -> (u32, u8) {
    ((packed >> 3) as u32, (packed & 7) as u8)
}

#[inline]
const fn pack_shrink_event(r: u32, gen: u32) -> u64 {
    ((r as u64) << 32) | (gen as u64)
}

#[inline]
const fn unpack_shrink_event(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
}

#[inline]
const fn tile_step<const IS_TORUS: bool>(
    rect: TileRect,
    global_w: u32,
    global_h: u32,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    u_local: u32,
    dir: u8,
) -> TileStep {
    let tw = rect.width();
    let th = rect.height();
    let lx = u_local % tw;
    let ly = u_local / tw;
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

#[inline]
const fn tile_is_global_perimeter(
    rect: TileRect,
    global_w: u32,
    global_h: u32,
    u_local: u32,
) -> bool {
    let tw = rect.width();
    let gx = rect.x0 + (u_local % tw);
    let gy = rect.y0 + (u_local / tw);
    gx == 0 || gx + 1 == global_w || gy == 0 || gy + 1 == global_h
}

#[inline]
fn tile_dir_weight_2x<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    rect: TileRect,
    u_local: u32,
    dir: u8,
    edge_weights: Option<&GridEdgeWeights>,
) -> i32 {
    if UNIT_WEIGHT || dir == DIR_BOUNDARY {
        return 2;
    }
    let gu = rect.local_to_global(u_local, grid.width());
    grid.dir_weight_2x::<IS_TORUS, false>(gu, dir, edge_weights)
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
    let w_2x = tile_dir_weight_2x::<IS_TORUS, false>(grid, rect, u_local, dir, edge_weights);
    (w_2x >> 1) & !1
}

pub(crate) struct TileArena {
    pub(crate) rect: TileRect,
    pub(crate) num_nodes: usize,
    pub(crate) num_defects: u32,
    pub(crate) owner: Vec<u32>,
    pub(crate) source_leaf: Vec<u32>,
    pub(crate) vert_next: Vec<u32>,
    pub(crate) frozen_excess: Vec<i32>,
    pub(crate) defect_region: Vec<u32>,
    pub(crate) leaf_node: Vec<u32>,
    pub(crate) parent_blossom: Vec<u32>,
    pub(crate) uf_parent: Vec<u32>,
    pub(crate) uf_offset: Vec<i32>,
    pub(crate) state: Vec<u8>,
    pub(crate) radius_offset: Vec<i32>,
    pub(crate) owned_head: Vec<u32>,
    pub(crate) match_region: Vec<u32>,
    pub(crate) match_my_leaf: Vec<u32>,
    pub(crate) match_peer_leaf: Vec<u32>,
    pub(crate) tree_id: Vec<u32>,
    pub(crate) tree_parent: Vec<u32>,
    pub(crate) parent_my_leaf: Vec<u32>,
    pub(crate) parent_peer_leaf: Vec<u32>,
    pub(crate) tree_next: Vec<u32>,
    pub(crate) in_tree_list: Vec<u32>,
    pub(crate) shrink_gen: Vec<u32>,
    pub(crate) lca_stamp: Vec<u32>,
    pub(crate) lca_epoch: u32,
    pub(crate) blossom_span: Vec<(u32, u32)>,
    pub(crate) blossom_children_pool: Vec<u32>,
    pub(crate) blossom_edges_pool: Vec<(u32, u32)>,
    pub(crate) tree_root_region: Vec<u32>,
    pub(crate) tree_head: Vec<u32>,
    pub(crate) stalled_roots: Vec<u32>,
    pub(crate) dfs_stack: Vec<u32>,
    pub(crate) uf_stack: Vec<(u32, i32)>,
    pub(crate) path_a: Vec<u32>,
    pub(crate) path_b: Vec<u32>,
    pub(crate) new_children: Vec<u32>,
    pub(crate) new_edges: Vec<(u32, u32)>,
    pub(crate) requeue_regions: Vec<u32>,
    pub(crate) edge_queue: CircularBucketQueue<u64>,
    pub(crate) shrink_queue: CircularBucketQueue<u64>,
    pub(crate) seam_queue: CircularBucketQueue<u64>,
    pub(crate) stats: SolveStats,
}

impl TileArena {
    pub(crate) fn new(rect: TileRect, bucket_radix: usize, defect_cap: usize) -> Self {
        let num_nodes = rect.num_nodes() as usize;
        let reg_cap = defect_cap.saturating_add(defect_cap / 8);
        let q_radix = bucket_radix.max(256);
        Self {
            rect,
            num_nodes,
            num_defects: 0,
            owner: vec![NONE_U32; num_nodes],
            source_leaf: vec![NONE_U32; num_nodes],
            vert_next: vec![NONE_U32; num_nodes],
            frozen_excess: vec![0; num_nodes],
            defect_region: vec![NONE_U32; num_nodes],
            leaf_node: Vec::with_capacity(reg_cap),
            parent_blossom: Vec::with_capacity(reg_cap),
            uf_parent: Vec::with_capacity(reg_cap),
            uf_offset: Vec::with_capacity(reg_cap),
            state: Vec::with_capacity(reg_cap),
            radius_offset: Vec::with_capacity(reg_cap),
            owned_head: Vec::with_capacity(reg_cap),
            match_region: Vec::with_capacity(reg_cap),
            match_my_leaf: Vec::with_capacity(reg_cap),
            match_peer_leaf: Vec::with_capacity(reg_cap),
            tree_id: Vec::with_capacity(reg_cap),
            tree_parent: Vec::with_capacity(reg_cap),
            parent_my_leaf: Vec::with_capacity(reg_cap),
            parent_peer_leaf: Vec::with_capacity(reg_cap),
            tree_next: Vec::with_capacity(reg_cap),
            in_tree_list: Vec::with_capacity(reg_cap),
            shrink_gen: Vec::with_capacity(reg_cap),
            lca_stamp: Vec::with_capacity(reg_cap),
            lca_epoch: 0,
            blossom_span: Vec::with_capacity(reg_cap),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            tree_root_region: Vec::new(),
            tree_head: Vec::new(),
            stalled_roots: Vec::new(),
            dfs_stack: Vec::new(),
            uf_stack: Vec::new(),
            path_a: Vec::new(),
            path_b: Vec::new(),
            new_children: Vec::new(),
            new_edges: Vec::new(),
            requeue_regions: Vec::new(),
            edge_queue: CircularBucketQueue::new(q_radix),
            shrink_queue: CircularBucketQueue::new(q_radix),
            seam_queue: CircularBucketQueue::new(q_radix),
            stats: SolveStats::default(),
        }
    }

    #[inline]
    pub(crate) fn is_blossom(&self, r: u32) -> bool {
        self.leaf_node[r as usize] == NONE_U32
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
        self.leaf_node.push(leaf);
        self.parent_blossom.push(NONE_U32);
        self.uf_parent.push(NONE_U32);
        self.uf_offset.push(0);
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
    fn current_radius(&self, r: u32, time: i32) -> i32 {
        let ri = r as usize;
        match self.state[ri] {
            STATE_PLUS => self.radius_offset[ri] + time,
            STATE_MINUS => self.radius_offset[ri] - time,
            _ => self.radius_offset[ri],
        }
    }

    #[inline]
    fn find_top_and_offset(&mut self, r: u32) -> (u32, i32) {
        let ri = r as usize;
        let p = self.uf_parent[ri];
        if p == NONE_U32 {
            return (r, 0);
        }
        if self.state[p as usize] != STATE_DEAD && self.uf_parent[p as usize] == NONE_U32 {
            return (p, self.uf_offset[ri]);
        }
        self.find_top_and_offset_slow(r)
    }

    fn find_top_and_offset_slow(&mut self, start_r: u32) -> (u32, i32) {
        self.uf_stack.clear();
        let mut cur = start_r;
        let (top, mut acc) = loop {
            let ci = cur as usize;
            let p = self.uf_parent[ci];
            if p == NONE_U32 {
                break (cur, 0i32);
            }
            if self.state[p as usize] != STATE_DEAD {
                self.uf_stack.push((cur, self.uf_offset[ci]));
                cur = p;
            } else {
                let pb = self.parent_blossom[ci];
                if pb == NONE_U32 {
                    self.uf_parent[ci] = NONE_U32;
                    self.uf_offset[ci] = 0;
                    break (cur, 0i32);
                }
                let r_cur = self.radius_offset[ci];
                self.uf_parent[ci] = pb;
                self.uf_offset[ci] = r_cur;
                self.uf_stack.push((cur, r_cur));
                cur = pb;
            }
        };
        while let Some((node, edge_off)) = self.uf_stack.pop() {
            acc += edge_off;
            let ni = node as usize;
            self.uf_parent[ni] = top;
            self.uf_offset[ni] = acc;
        }
        (top, acc)
    }

    #[inline]
    pub(crate) fn vertex_top_and_excess(&mut self, v: u32, time: i32) -> (u32, i32) {
        let vi = v as usize;
        let own = self.owner[vi];
        if own == NONE_U32 {
            return (NONE_U32, 0);
        }
        let (top, off) = self.find_top_and_offset(own);
        let ex = self.frozen_excess[vi] + off + self.current_radius(top, time);
        (top, ex)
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
        self.shrink_gen[ri] = self.shrink_gen[ri].wrapping_add(1);
    }

    #[inline]
    pub(crate) fn add_to_tree_list(&mut self, tid: u32, r: u32) {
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
    fn tree_parent_top(&mut self, r: u32) -> u32 {
        let p = self.tree_parent[r as usize];
        if p == NONE_U32 {
            return NONE_U32;
        }
        let peer_leaf = self.parent_peer_leaf[r as usize];
        self.find_top_and_offset(peer_leaf).0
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
}

pub fn choose_tile_grid(width: u32, height: u32, config: &SolverConfig) -> (u32, u32) {
    if let Some((req_tx, req_ty)) = config.tile_grid {
        let max_tx = (width / 4).max(1);
        let max_ty = (height / 4).max(1);
        return (req_tx.clamp(1, max_tx), req_ty.clamp(1, max_ty));
    }
    if config.parallel_threads <= 1 || width < 8 || height < 8 {
        return (1, 1);
    }
    let threads = (config.parallel_threads as u32).min(64);
    let min_dim = width.min(height);
    let target_tiles = if min_dim >= 700 && threads >= 8 {
        (threads * 2).next_power_of_two()
    } else if min_dim < 128 {
        threads.min(4).next_power_of_two()
    } else {
        threads.next_power_of_two()
    };
    let mut tx = 1u32;
    let mut ty = 1u32;
    while tx * ty < target_tiles {
        let can_x = width / (tx * 2) >= 4;
        let can_y = height / (ty * 2) >= 4;
        if !can_x && !can_y {
            break;
        }
        if can_y && (!can_x || height * tx >= width * ty) {
            ty *= 2;
        } else {
            tx *= 2;
        }
    }
    (tx, ty)
}

pub fn should_use_parallel(grid: &ImplicitGrid, config: &SolverConfig, defect_count: usize) -> bool {
    if defect_count == 0 {
        return false;
    }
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
    grid.validate_edge_weights(weight_mode, edge_weights)?;
    let is_torus = grid.is_torus();
    let open_boundary = grid.has_open_boundary();
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    let run = || match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => solve_parallel_typed::<true, false, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, false, true) => solve_parallel_typed::<false, false, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, true, true) => solve_parallel_typed::<false, true, true>(
            grid,
            config,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (true, false, false) => solve_parallel_typed::<true, false, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, false, false) => solve_parallel_typed::<false, false, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, true, false) => solve_parallel_typed::<false, true, false>(
            grid,
            config,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (true, true, _) => Err(WarpError::InvalidDimensions),
    };

    if let Some(pool) = thread_pool {
        pool.install(run)
    } else {
        run()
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
            Some(WarmArenaSnapshot::empty(w, h, edge_weights))
        } else {
            None
        };
        return Ok((sol, cert, snap));
    }

    let (tx, ty) = choose_tile_grid(w, h, config);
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
    let mut tile_defects: Vec<Vec<u32>> = (0..num_tiles)
        .map(|_| Vec::with_capacity(avg_per_tile + 16))
        .collect();

    let w_u64 = u64::from(w);
    let h_u64 = u64::from(h);
    let tx_u64 = u64::from(tx);
    let ty_u64 = u64::from(ty);

    for &d in defects {
        if d.0 >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
        let gx = d.0 % w;
        let gy = d.0 / w;
        let mut ix = ((u64::from(gx) * tx_u64) / w_u64) as usize;
        if ix + 1 < tx_usize && gx >= x_cuts[ix + 1] {
            ix += 1;
        }
        let mut iy = ((u64::from(gy) * ty_u64) / h_u64) as usize;
        if iy + 1 < ty_usize && gy >= y_cuts[iy + 1] {
            iy += 1;
        }
        let tw = x_cuts[ix + 1] - x_cuts[ix];
        let local_id = (gy - y_cuts[iy]) * tw + (gx - x_cuts[ix]);
        tile_defects[iy * tx_usize + ix].push(local_id);
    }

    let root_arena = solve_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        config,
        edge_weights,
        &x_cuts,
        &y_cuts,
        tx_usize,
        &tile_defects,
        0,
        tx_usize,
        0,
        ty_usize,
    )?;

    debug_assert_eq!(root_arena.rect, TileRect { x0: 0, x1: w, y0: 0, y1: h });
    debug_assert!(root_arena.stalled_roots.is_empty());

    let (pairs, total_weight, homology_winding) =
        extract_matching_tiled::<IS_TORUS, UNIT_WEIGHT>(grid, &root_arena);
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

    let snap = if build_warm_snapshot {
        Some(WarmArenaSnapshot::from_tile_arena(
            root_arena,
            if UNIT_WEIGHT { None } else { edge_weights },
        ))
    } else {
        None
    };

    Ok((sol, cert, snap))
}

#[allow(clippy::too_many_arguments)]
fn solve_subtree<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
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
) -> Result<TileArena, WarpError> {
    let nx = ix1 - ix0;
    let ny = iy1 - iy0;

    if nx == 1 && ny == 1 {
        let rect = TileRect {
            x0: x_cuts[ix0],
            x1: x_cuts[ix1],
            y0: y_cuts[iy0],
            y1: y_cuts[iy1],
        };
        let local_defects = &tile_defects[iy0 * tx_total + ix0];
        return solve_leaf_tile::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            edge_weights,
            rect,
            local_defects,
        );
    }

    let rect_w = x_cuts[ix1] - x_cuts[ix0];
    let rect_h = y_cuts[iy1] - y_cuts[iy0];
    let split_y = ny > 1 && (nx == 1 || rect_h >= rect_w);

    let mut merged = if split_y {
        let im = iy0 + ny / 2;
        let (top_res, bot_res) = rayon::join(
            || {
                solve_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    edge_weights,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    tile_defects,
                    ix0,
                    ix1,
                    iy0,
                    im,
                )
            },
            || {
                solve_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    edge_weights,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    tile_defects,
                    ix0,
                    ix1,
                    im,
                    iy1,
                )
            },
        );
        merge_tiles_y(top_res?, bot_res?)
    } else {
        let im = ix0 + nx / 2;
        let (left_res, right_res) = rayon::join(
            || {
                solve_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    edge_weights,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    tile_defects,
                    ix0,
                    im,
                    iy0,
                    iy1,
                )
            },
            || {
                solve_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    edge_weights,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    tile_defects,
                    im,
                    ix1,
                    iy0,
                    iy1,
                )
            },
        );
        merge_tiles_x(left_res?, right_res?)
    };

    resume_merged_arena::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(grid, edge_weights, &mut merged)?;

    Ok(merged)
}

fn solve_leaf_tile<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    edge_weights: Option<&GridEdgeWeights>,
    rect: TileRect,
    local_defects: &[u32],
) -> Result<TileArena, WarpError> {
    let mut arena = TileArena::new(rect, config.bucket_queue_radix, local_defects.len());
    if local_defects.is_empty() {
        return Ok(arena);
    }

    for (idx, &d_local) in local_defects.iter().enumerate() {
        let di = d_local as usize;
        if arena.defect_region[di] != NONE_U32 {
            return Err(WarpError::DuplicateDefect);
        }
        let r = idx as u32;
        arena.defect_region[di] = r;
        arena.push_region(d_local, STATE_PLUS, 0, d_local, NONE_U32);
        arena.owner[di] = r;
        arena.source_leaf[di] = r;
        arena.vert_next[di] = NONE_U32;
        arena.frozen_excess[di] = 0;
        arena.num_defects = r + 1;
    }

    if UNIT_WEIGHT && config.enable_dist1_prematch {
        arena.stats.dist1_prematched_pairs = prematch_distance_1_tiled(&mut arena);
    }

    let n_def = arena.num_defects;
    let mut unmatched_trees = 0u32;
    for r in 0..n_def {
        if arena.match_region[r as usize] == NONE_U32 {
            let tid = arena.tree_root_region.len() as u32;
            arena.tree_root_region.push(r);
            arena.tree_head.push(NONE_U32);
            arena.tree_id[r as usize] = tid;
            arena.add_to_tree_list(tid, r);
            unmatched_trees += 1;
        }
    }

    if unmatched_trees == 0 {
        return Ok(arena);
    }

    let allow_wrap_x = IS_TORUS && rect.x0 == 0 && rect.x1 == grid.width();
    let allow_wrap_y = IS_TORUS && rect.y0 == 0 && rect.y1 == grid.height();

    let start_time = 0i32;
    for r in 0..n_def {
        if arena.state[r as usize] == STATE_PLUS {
            let u = arena.leaf_node[r as usize];
            schedule_outgoing_vertex_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                &mut arena,
                allow_wrap_x,
                allow_wrap_y,
                u,
                start_time,
            );
        }
    }

    run_blossom_loop::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        &mut arena,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )?;

    Ok(arena)
}

fn prematch_distance_1_tiled(arena: &mut TileArena) -> u32 {
    let n_def = arena.num_defects as usize;
    let rect = arena.rect;
    let tw = rect.width();
    let th = rect.height();
    let mut paired = 0u32;

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        let lx = u % tw;
        let ly = u / tw;
        let mut deg = 0u32;
        let mut last_nbr_r = NONE_U32;
        let nbrs = [
            if lx > 0 { Some(u - 1) } else { None },
            if lx + 1 < tw { Some(u + 1) } else { None },
            if ly > 0 { Some(u - tw) } else { None },
            if ly + 1 < th { Some(u + tw) } else { None },
        ];
        for nbr in nbrs.into_iter().flatten() {
            let vr = arena.defect_region[nbr as usize];
            if vr != NONE_U32 && vr != (r as u32) && arena.match_region[vr as usize] == NONE_U32 {
                deg += 1;
                last_nbr_r = vr;
            }
        }
        if deg == 1 && last_nbr_r != NONE_U32 {
            pair_dist1_tiled(arena, r as u32, last_nbr_r);
            paired += 1;
        }
    }

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        let lx = u % tw;
        let ly = u / tw;
        let nbrs = [
            if lx > 0 { Some(u - 1) } else { None },
            if lx + 1 < tw { Some(u + 1) } else { None },
            if ly > 0 { Some(u - tw) } else { None },
            if ly + 1 < th { Some(u + tw) } else { None },
        ];
        for nbr in nbrs.into_iter().flatten() {
            let vr = arena.defect_region[nbr as usize];
            if vr != NONE_U32 && vr != (r as u32) && arena.match_region[vr as usize] == NONE_U32 {
                pair_dist1_tiled(arena, r as u32, vr);
                paired += 1;
                break;
            }
        }
    }

    paired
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
    arena.match_my_leaf[i1] = r1;
    arena.match_peer_leaf[i1] = r2;
    arena.match_region[i2] = r1;
    arena.match_my_leaf[i2] = r2;
    arena.match_peer_leaf[i2] = r1;
    arena.tree_id[i1] = NONE_U32;
    arena.tree_id[i2] = NONE_U32;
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
const fn remap_node_add(v: u32, off: u32) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        v + off
    }
}

#[inline]
const fn remap_node_left_x(v: u32, lw: u32, tw: u32) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        (v / lw) * tw + (v % lw)
    }
}

#[inline]
const fn remap_node_right_x(v: u32, rw: u32, lw: u32, tw: u32) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        (v / rw) * tw + lw + (v % rw)
    }
}

pub(crate) fn merge_tiles_y(mut top: TileArena, bot: TileArena) -> TileArena {
    debug_assert_eq!(top.rect.x0, bot.rect.x0);
    debug_assert_eq!(top.rect.x1, bot.rect.x1);
    debug_assert_eq!(top.rect.y1, bot.rect.y0);

    let top_nodes = top.num_nodes as u32;
    let bot_nodes = bot.num_nodes;
    let r_off = top.state.len() as u32;
    let bot_regs = bot.state.len();
    let new_r_len = top.state.len() + bot_regs;
    let pool_off = top.blossom_children_pool.len() as u32;

    top.rect.y1 = bot.rect.y1;
    top.num_nodes += bot_nodes;
    top.num_defects += bot.num_defects;

    if bot_nodes >= 32_768 {
        let top_owner = &mut top.owner;
        let top_source_leaf = &mut top.source_leaf;
        let top_vert_next = &mut top.vert_next;
        let top_frozen_excess = &mut top.frozen_excess;
        let top_defect_region = &mut top.defect_region;
        rayon::join(
            || {
                rayon::join(
                    || {
                        top_owner.reserve(bot_nodes);
                        top_owner.extend(bot.owner.iter().map(|&v| remap_reg(v, r_off)));
                    },
                    || {
                        top_source_leaf.reserve(bot_nodes);
                        top_source_leaf
                            .extend(bot.source_leaf.iter().map(|&v| remap_reg(v, r_off)));
                    },
                );
            },
            || {
                rayon::join(
                    || {
                        top_vert_next.reserve(bot_nodes);
                        top_vert_next
                            .extend(bot.vert_next.iter().map(|&v| remap_node_add(v, top_nodes)));
                    },
                    || {
                        top_frozen_excess.extend_from_slice(&bot.frozen_excess);
                        top_defect_region.reserve(bot_nodes);
                        top_defect_region
                            .extend(bot.defect_region.iter().map(|&v| remap_reg(v, r_off)));
                    },
                );
            },
        );
    } else {
        top.owner.reserve(bot_nodes);
        top.owner
            .extend(bot.owner.iter().map(|&v| remap_reg(v, r_off)));

        top.source_leaf.reserve(bot_nodes);
        top.source_leaf
            .extend(bot.source_leaf.iter().map(|&v| remap_reg(v, r_off)));

        top.vert_next.reserve(bot_nodes);
        top.vert_next
            .extend(bot.vert_next.iter().map(|&v| remap_node_add(v, top_nodes)));

        top.frozen_excess.extend_from_slice(&bot.frozen_excess);

        top.defect_region.reserve(bot_nodes);
        top.defect_region
            .extend(bot.defect_region.iter().map(|&v| remap_reg(v, r_off)));
    }

    top.leaf_node.reserve(bot_regs);
    top.leaf_node
        .extend(bot.leaf_node.iter().map(|&v| remap_node_add(v, top_nodes)));

    top.parent_blossom.reserve(bot_regs);
    top.parent_blossom
        .extend(bot.parent_blossom.iter().map(|&v| remap_reg(v, r_off)));

    top.uf_parent.reserve(bot_regs);
    top.uf_parent
        .extend(bot.uf_parent.iter().map(|&v| remap_reg(v, r_off)));

    top.uf_offset.extend_from_slice(&bot.uf_offset);

    top.state.extend_from_slice(&bot.state);
    top.radius_offset.extend_from_slice(&bot.radius_offset);

    top.owned_head.reserve(bot_regs);
    top.owned_head
        .extend(bot.owned_head.iter().map(|&v| remap_node_add(v, top_nodes)));

    top.match_region.reserve(bot_regs);
    top.match_region
        .extend(bot.match_region.iter().map(|&v| remap_match_reg(v, r_off)));

    top.match_my_leaf.reserve(bot_regs);
    top.match_my_leaf
        .extend(bot.match_my_leaf.iter().map(|&v| remap_reg(v, r_off)));

    top.match_peer_leaf.reserve(bot_regs);
    top.match_peer_leaf
        .extend(bot.match_peer_leaf.iter().map(|&v| remap_reg(v, r_off)));

    top.tree_id.resize(new_r_len, NONE_U32);
    top.tree_parent.resize(new_r_len, NONE_U32);
    top.parent_my_leaf.resize(new_r_len, NONE_U32);
    top.parent_peer_leaf.resize(new_r_len, NONE_U32);
    top.tree_next.resize(new_r_len, NONE_U32);
    top.in_tree_list.resize(new_r_len, NONE_U32);
    top.shrink_gen.resize(new_r_len, 0);
    top.lca_stamp.resize(new_r_len, 0);
    top.lca_epoch = top.lca_epoch.max(bot.lca_epoch);

    top.blossom_span.reserve(bot_regs);
    top.blossom_span.extend(
        bot.blossom_span
            .iter()
            .map(|&(s, l)| if l > 0 { (s + pool_off, l) } else { (0, 0) }),
    );

    top.blossom_children_pool
        .reserve(bot.blossom_children_pool.len());
    top.blossom_children_pool
        .extend(bot.blossom_children_pool.iter().map(|&c| c + r_off));

    top.blossom_edges_pool.reserve(bot.blossom_edges_pool.len());
    top.blossom_edges_pool
        .extend(bot.blossom_edges_pool.iter().map(|&(u, v)| (u + r_off, v + r_off)));

    let mut stalled = Vec::with_capacity(top.stalled_roots.len() + bot.stalled_roots.len());
    for &r in &top.stalled_roots {
        let ri = r as usize;
        if top.match_region[ri] == NONE_U32
            && top.parent_blossom[ri] == NONE_U32
            && top.state[ri] != STATE_DEAD
        {
            stalled.push(r);
        }
    }
    for &r in &bot.stalled_roots {
        let rm = r + r_off;
        let ri = rm as usize;
        if top.match_region[ri] == NONE_U32
            && top.parent_blossom[ri] == NONE_U32
            && top.state[ri] != STATE_DEAD
        {
            stalled.push(rm);
        }
    }
    top.stalled_roots = stalled;

    top.stats.dist1_prematched_pairs += bot.stats.dist1_prematched_pairs;
    top.stats.blossoms_created += bot.stats.blossoms_created;
    top.stats.blossoms_expanded += bot.stats.blossoms_expanded;
    top.stats.augmentations += bot.stats.augmentations;
    top.stats.tile_merge_rounds = top.stats.tile_merge_rounds.max(bot.stats.tile_merge_rounds) + 1;

    top.tree_root_region.clear();
    top.tree_head.clear();
    top.edge_queue.clear();
    top.shrink_queue.clear();
    top.seam_queue.clear();

    top
}

fn merge_row_reg(
    left: &[u32],
    right: &[u32],
    lw: usize,
    rw: usize,
    th: usize,
    r_off: u32,
) -> Vec<u32> {
    let tw = lw + rw;
    let total = tw * th;
    let mut out = vec![NONE_U32; total];
    if total >= 32_768 {
        out.par_chunks_mut(tw).enumerate().for_each(|(ry, row)| {
            let l_src = &left[ry * lw..ry * lw + lw];
            let r_src = &right[ry * rw..ry * rw + rw];
            row[..lw].copy_from_slice(l_src);
            for i in 0..rw {
                row[lw + i] = remap_reg(r_src[i], r_off);
            }
        });
    } else {
        for ry in 0..th {
            let dst = &mut out[ry * tw..ry * tw + tw];
            let l_src = &left[ry * lw..ry * lw + lw];
            let r_src = &right[ry * rw..ry * rw + rw];
            dst[..lw].copy_from_slice(l_src);
            for i in 0..rw {
                dst[lw + i] = remap_reg(r_src[i], r_off);
            }
        }
    }
    out
}

fn merge_row_vert_next(
    left: &[u32],
    right: &[u32],
    lw: usize,
    rw: usize,
    th: usize,
) -> Vec<u32> {
    let tw = lw + rw;
    let total = tw * th;
    let lw_u32 = lw as u32;
    let rw_u32 = rw as u32;
    let tw_u32 = tw as u32;
    let mut out = vec![NONE_U32; total];
    if total >= 32_768 {
        out.par_chunks_mut(tw).enumerate().for_each(|(ry, row)| {
            let l_src = &left[ry * lw..ry * lw + lw];
            let r_src = &right[ry * rw..ry * rw + rw];
            for i in 0..lw {
                row[i] = remap_node_left_x(l_src[i], lw_u32, tw_u32);
            }
            for i in 0..rw {
                row[lw + i] = remap_node_right_x(r_src[i], rw_u32, lw_u32, tw_u32);
            }
        });
    } else {
        for ry in 0..th {
            let dst = &mut out[ry * tw..ry * tw + tw];
            let l_src = &left[ry * lw..ry * lw + lw];
            let r_src = &right[ry * rw..ry * rw + rw];
            for i in 0..lw {
                dst[i] = remap_node_left_x(l_src[i], lw_u32, tw_u32);
            }
            for i in 0..rw {
                dst[lw + i] = remap_node_right_x(r_src[i], rw_u32, lw_u32, tw_u32);
            }
        }
    }
    out
}

fn merge_row_i32(left: &[i32], right: &[i32], lw: usize, rw: usize, th: usize) -> Vec<i32> {
    let tw = lw + rw;
    let total = tw * th;
    let mut out = vec![0i32; total];
    if total >= 32_768 {
        out.par_chunks_mut(tw).enumerate().for_each(|(ry, row)| {
            row[..lw].copy_from_slice(&left[ry * lw..ry * lw + lw]);
            row[lw..tw].copy_from_slice(&right[ry * rw..ry * rw + rw]);
        });
    } else {
        for ry in 0..th {
            let dst = &mut out[ry * tw..ry * tw + tw];
            dst[..lw].copy_from_slice(&left[ry * lw..ry * lw + lw]);
            dst[lw..tw].copy_from_slice(&right[ry * rw..ry * rw + rw]);
        }
    }
    out
}

pub(crate) fn merge_tiles_x(mut left: TileArena, right: TileArena) -> TileArena {
    debug_assert_eq!(left.rect.y0, right.rect.y0);
    debug_assert_eq!(left.rect.y1, right.rect.y1);
    debug_assert_eq!(left.rect.x1, right.rect.x0);

    let lw = left.rect.width();
    let rw = right.rect.width();
    let tw = lw + rw;
    let th = left.rect.height();
    let lw_usize = lw as usize;
    let rw_usize = rw as usize;
    let th_usize = th as usize;
    let r_off = left.state.len() as u32;
    let right_regs = right.state.len();
    let new_r_len = left.state.len() + right_regs;
    let pool_off = left.blossom_children_pool.len() as u32;

    left.rect.x1 = right.rect.x1;
    left.num_nodes = (tw * th) as usize;
    left.num_defects += right.num_defects;

    left.owner = merge_row_reg(
        &left.owner,
        &right.owner,
        lw_usize,
        rw_usize,
        th_usize,
        r_off,
    );
    left.source_leaf = merge_row_reg(
        &left.source_leaf,
        &right.source_leaf,
        lw_usize,
        rw_usize,
        th_usize,
        r_off,
    );
    left.vert_next = merge_row_vert_next(
        &left.vert_next,
        &right.vert_next,
        lw_usize,
        rw_usize,
        th_usize,
    );
    left.frozen_excess = merge_row_i32(
        &left.frozen_excess,
        &right.frozen_excess,
        lw_usize,
        rw_usize,
        th_usize,
    );
    left.defect_region = merge_row_reg(
        &left.defect_region,
        &right.defect_region,
        lw_usize,
        rw_usize,
        th_usize,
        r_off,
    );

    for v in &mut left.leaf_node {
        *v = remap_node_left_x(*v, lw, tw);
    }
    left.leaf_node.reserve(right_regs);
    left.leaf_node.extend(
        right
            .leaf_node
            .iter()
            .map(|&v| remap_node_right_x(v, rw, lw, tw)),
    );

    left.parent_blossom.reserve(right_regs);
    left.parent_blossom
        .extend(right.parent_blossom.iter().map(|&v| remap_reg(v, r_off)));

    left.uf_parent.reserve(right_regs);
    left.uf_parent
        .extend(right.uf_parent.iter().map(|&v| remap_reg(v, r_off)));

    left.uf_offset.extend_from_slice(&right.uf_offset);

    left.state.extend_from_slice(&right.state);
    left.radius_offset.extend_from_slice(&right.radius_offset);

    for v in &mut left.owned_head {
        *v = remap_node_left_x(*v, lw, tw);
    }
    left.owned_head.reserve(right_regs);
    left.owned_head.extend(
        right
            .owned_head
            .iter()
            .map(|&v| remap_node_right_x(v, rw, lw, tw)),
    );

    left.match_region.reserve(right_regs);
    left.match_region.extend(
        right
            .match_region
            .iter()
            .map(|&v| remap_match_reg(v, r_off)),
    );

    left.match_my_leaf.reserve(right_regs);
    left.match_my_leaf
        .extend(right.match_my_leaf.iter().map(|&v| remap_reg(v, r_off)));

    left.match_peer_leaf.reserve(right_regs);
    left.match_peer_leaf
        .extend(right.match_peer_leaf.iter().map(|&v| remap_reg(v, r_off)));

    left.tree_id.resize(new_r_len, NONE_U32);
    left.tree_parent.resize(new_r_len, NONE_U32);
    left.parent_my_leaf.resize(new_r_len, NONE_U32);
    left.parent_peer_leaf.resize(new_r_len, NONE_U32);
    left.tree_next.resize(new_r_len, NONE_U32);
    left.in_tree_list.resize(new_r_len, NONE_U32);
    left.shrink_gen.resize(new_r_len, 0);
    left.lca_stamp.resize(new_r_len, 0);
    left.lca_epoch = left.lca_epoch.max(right.lca_epoch);

    left.blossom_span.reserve(right_regs);
    left.blossom_span.extend(
        right
            .blossom_span
            .iter()
            .map(|&(s, l)| if l > 0 { (s + pool_off, l) } else { (0, 0) }),
    );

    left.blossom_children_pool
        .reserve(right.blossom_children_pool.len());
    left.blossom_children_pool
        .extend(right.blossom_children_pool.iter().map(|&c| c + r_off));

    left.blossom_edges_pool
        .reserve(right.blossom_edges_pool.len());
    left.blossom_edges_pool.extend(
        right
            .blossom_edges_pool
            .iter()
            .map(|&(u, v)| (u + r_off, v + r_off)),
    );

    let mut stalled = Vec::with_capacity(left.stalled_roots.len() + right.stalled_roots.len());
    for &r in &left.stalled_roots {
        let ri = r as usize;
        if left.match_region[ri] == NONE_U32
            && left.parent_blossom[ri] == NONE_U32
            && left.state[ri] != STATE_DEAD
        {
            stalled.push(r);
        }
    }
    for &r in &right.stalled_roots {
        let rm = r + r_off;
        let ri = rm as usize;
        if left.match_region[ri] == NONE_U32
            && left.parent_blossom[ri] == NONE_U32
            && left.state[ri] != STATE_DEAD
        {
            stalled.push(rm);
        }
    }
    left.stalled_roots = stalled;

    left.stats.dist1_prematched_pairs += right.stats.dist1_prematched_pairs;
    left.stats.blossoms_created += right.stats.blossoms_created;
    left.stats.blossoms_expanded += right.stats.blossoms_expanded;
    left.stats.augmentations += right.stats.augmentations;
    left.stats.tile_merge_rounds = left
        .stats
        .tile_merge_rounds
        .max(right.stats.tile_merge_rounds)
        + 1;

    left.tree_root_region.clear();
    left.tree_head.clear();
    left.edge_queue.clear();
    left.shrink_queue.clear();
    left.seam_queue.clear();

    left
}

pub(crate) fn resume_merged_arena<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
) -> Result<(), WarpError> {
    if arena.stalled_roots.is_empty() {
        return Ok(());
    }

    let allow_wrap_x = IS_TORUS && arena.rect.x0 == 0 && arena.rect.x1 == grid.width();
    let allow_wrap_y = IS_TORUS && arena.rect.y0 == 0 && arena.rect.y1 == grid.height();

    let start_time = if UNIT_WEIGHT { 1 } else { 0 };
    arena.edge_queue.advance_to(start_time);
    arena.shrink_queue.advance_to(start_time);
    arena.seam_queue.advance_to(start_time);

    let to_activate = std::mem::take(&mut arena.stalled_roots);
    let mut activated: Vec<u32> = Vec::with_capacity(to_activate.len());
    let mut unmatched_trees = 0u32;

    for r in to_activate {
        let ri = r as usize;
        if arena.match_region[ri] == NONE_U32
            && arena.parent_blossom[ri] == NONE_U32
            && arena.state[ri] != STATE_DEAD
            && arena.state[ri] != STATE_PLUS
        {
            let tid = arena.tree_root_region.len() as u32;
            arena.tree_root_region.push(r);
            arena.tree_head.push(NONE_U32);
            arena.tree_id[ri] = tid;
            arena.add_to_tree_list(tid, r);
            arena.set_region_state(r, STATE_PLUS, start_time);
            activated.push(r);
            unmatched_trees += 1;
        }
    }

    if unmatched_trees == 0 {
        return Ok(());
    }

    for r in activated {
        schedule_region_as_plus_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            r,
            start_time,
        );
    }

    run_blossom_loop::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )
}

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
    mut unmatched_trees: u32,
) -> Result<(), WarpError> {
    let mut time = start_time;

    while unmatched_trees > 0 {
        let t_edge = arena.edge_queue.peek_next_time(time);
        let t_shrink = arena.shrink_queue.peek_next_time(time);
        let t_seam = arena.seam_queue.peek_next_time(time);
        let mut next_t = i32::MAX;
        if let Some(t) = t_edge {
            if t < next_t {
                next_t = t;
            }
        }
        if let Some(t) = t_shrink {
            if t < next_t {
                next_t = t;
            }
        }
        if let Some(t) = t_seam {
            if t < next_t {
                next_t = t;
            }
        }
        if next_t == i32::MAX {
            return Err(WarpError::CertificateInvalid);
        }
        time = next_t;
        arena.edge_queue.advance_to(time);
        arena.shrink_queue.advance_to(time);
        arena.seam_queue.advance_to(time);

        while unmatched_trees > 0 {
            if let Some(packed) = arena.shrink_queue.pop_at(time) {
                handle_shrink_event_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    edge_weights,
                    arena,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                );
            } else if let Some(packed) = arena.edge_queue.pop_at(time) {
                handle_edge_event_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    edge_weights,
                    arena,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                    &mut unmatched_trees,
                );
            } else if let Some(packed) = arena.seam_queue.pop_at(time) {
                handle_seam_event_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    edge_weights,
                    arena,
                    allow_wrap_x,
                    allow_wrap_y,
                    packed,
                    time,
                    &mut unmatched_trees,
                );
            } else {
                break;
            }
        }
    }

    Ok(())
}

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
) {
    let (ru, ex_u) = arena.vertex_top_and_excess(u, time);
    debug_assert!(ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS);
    let rect = arena.rect;
    let gw = grid.width();
    let gh = grid.height();

    for dir in 0..4u8 {
        match tile_step::<IS_TORUS>(rect, gw, gh, allow_wrap_x, allow_wrap_y, u, dir) {
            TileStep::Interior(v) => {
                let (rv, ex_v) = arena.vertex_top_and_excess(v, time);
                if rv == ru {
                    continue;
                }
                let w_2x =
                    tile_dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(grid, rect, u, dir, edge_weights);
                if rv == NONE_U32 {
                    let dt = w_2x - ex_u;
                    debug_assert!(dt >= 0);
                    arena.edge_queue.push(time + dt, pack_edge_event(u, dir));
                } else {
                    let sv = arena.state[rv as usize];
                    if sv == STATE_FROZEN {
                        let dt = w_2x - ex_u - ex_v;
                        debug_assert!(dt >= 0);
                        arena.edge_queue.push(time + dt, pack_edge_event(u, dir));
                    } else if sv == STATE_PLUS {
                        let slack = w_2x - ex_u - ex_v;
                        debug_assert!(slack >= 0 && (slack & 1) == 0);
                        arena
                            .edge_queue
                            .push(time + (slack >> 1), pack_edge_event(u, dir));
                    }
                }
            }
            TileStep::SeamBarrier => {
                let cap = seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(grid, rect, u, dir, edge_weights);
                let dt = cap - ex_u;
                debug_assert!(dt >= 0);
                arena.seam_queue.push(time + dt, pack_edge_event(u, dir));
            }
            TileStep::NoEdge => {}
        }
    }

    if OPEN_BOUNDARY && tile_is_global_perimeter(rect, gw, gh, u) {
        let w_2x =
            tile_dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(grid, rect, u, DIR_BOUNDARY, edge_weights);
        let dt = w_2x - ex_u;
        debug_assert!(dt >= 0);
        arena
            .edge_queue
            .push(time + dt, pack_edge_event(u, DIR_BOUNDARY));
    }
}

#[allow(clippy::too_many_arguments)]
fn schedule_region_as_plus_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    root_r: u32,
    time: i32,
) {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            schedule_outgoing_vertex_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                arena,
                allow_wrap_x,
                allow_wrap_y,
                v,
                time,
            );
            v = arena.vert_next[v as usize];
        }
        if arena.is_blossom(r) {
            let (start, len) = arena.blossom_span[r as usize];
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                arena.dfs_stack.push(arena.blossom_children_pool[s + i]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn notify_plus_neighbors_of_frozen_region_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    root_r: u32,
    time: i32,
) {
    let rect = arena.rect;
    let gw = grid.width();
    let gh = grid.height();
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let (_, ex_v) = arena.vertex_top_and_excess(v, time);
            for dir in 0..4u8 {
                if let TileStep::Interior(u) =
                    tile_step::<IS_TORUS>(rect, gw, gh, allow_wrap_x, allow_wrap_y, v, dir)
                {
                    let (ru, ex_u) = arena.vertex_top_and_excess(u, time);
                    if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                        let opp = opposite_dir(dir);
                        let w_2x = tile_dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(
                            grid,
                            rect,
                            u,
                            opp,
                            edge_weights,
                        );
                        let dt = w_2x - ex_u - ex_v;
                        debug_assert!(dt >= 0);
                        arena.edge_queue.push(time + dt, pack_edge_event(u, opp));
                    }
                }
            }
            v = arena.vert_next[v as usize];
        }
        if arena.is_blossom(r) {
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
fn schedule_shrink_event_tiled(arena: &mut TileArena, r: u32, time: i32) {
    let ri = r as usize;
    debug_assert_eq!(arena.state[ri], STATE_MINUS);
    let head = arena.owned_head[ri];
    let dt = if head != NONE_U32 && head != arena.leaf_node[ri] {
        arena.frozen_excess[head as usize] + arena.current_radius(r, time)
    } else {
        arena.current_radius(r, time)
    };
    debug_assert!(dt >= 0);
    let gen = arena.shrink_gen[ri];
    arena.shrink_queue.push(time + dt, pack_shrink_event(r, gen));
}

#[allow(clippy::too_many_arguments)]
fn handle_shrink_event_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u64,
    time: i32,
) {
    let (r, gen) = unpack_shrink_event(packed);
    let ri = r as usize;
    if arena.shrink_gen[ri] != gen
        || arena.state[ri] != STATE_MINUS
        || arena.parent_blossom[ri] != NONE_U32
    {
        return;
    }

    let head = arena.owned_head[ri];
    if head != NONE_U32 && head != arena.leaf_node[ri] {
        debug_assert_eq!(
            arena.frozen_excess[head as usize] + arena.current_radius(r, time),
            0
        );
        let hi = head as usize;
        arena.owned_head[ri] = arena.vert_next[hi];
        arena.vert_next[hi] = NONE_U32;
        arena.owner[hi] = NONE_U32;
        arena.source_leaf[hi] = NONE_U32;
        arena.frozen_excess[hi] = 0;

        let rect = arena.rect;
        let gw = grid.width();
        let gh = grid.height();
        for dir in 0..4u8 {
            if let TileStep::Interior(u) =
                tile_step::<IS_TORUS>(rect, gw, gh, allow_wrap_x, allow_wrap_y, head, dir)
            {
                let (ru, ex_u) = arena.vertex_top_and_excess(u, time);
                if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                    let opp = opposite_dir(dir);
                    let w_2x = tile_dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(
                        grid,
                        rect,
                        u,
                        opp,
                        edge_weights,
                    );
                    let dt = w_2x - ex_u;
                    debug_assert!(dt >= 0);
                    arena.edge_queue.push(time + dt, pack_edge_event(u, opp));
                }
            }
        }

        arena.shrink_gen[ri] = arena.shrink_gen[ri].wrapping_add(1);
        schedule_shrink_event_tiled(arena, r, time);
        return;
    }

    debug_assert_eq!(arena.current_radius(r, time), 0);
    if arena.is_blossom(r) {
        expand_blossom_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        );
        arena.stats.blossoms_expanded += 1;
    } else {
        let u_reg = arena.match_region[ri];
        let w_reg = arena.tree_parent_top(r);
        let leaf_u = arena.match_peer_leaf[ri];
        let leaf_w = arena.parent_peer_leaf[ri];
        shrink_blossom_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            u_reg,
            w_reg,
            leaf_u,
            leaf_w,
            time,
        );
        arena.stats.blossoms_created += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_seam_event_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u64,
    time: i32,
    unmatched_trees: &mut u32,
) {
    let (u, dir) = unpack_edge_event(packed);
    let (ru, ex_u) = arena.vertex_top_and_excess(u, time);
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return;
    }

    let cap = seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(grid, arena.rect, u, dir, edge_weights);
    if ex_u < cap {
        arena.seam_queue.push(time + (cap - ex_u), packed);
        return;
    }
    debug_assert_eq!(ex_u, cap);

    let tid = arena.tree_id[ru as usize];
    let root_r = arena.tree_root_region[tid as usize];
    debug_assert!(root_r != NONE_U32);

    freeze_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        tid,
        time,
    );
    arena.stalled_roots.push(root_r);
    *unmatched_trees -= 1;
}

#[allow(clippy::too_many_arguments)]
fn handle_edge_event_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    packed: u64,
    time: i32,
    unmatched_trees: &mut u32,
) {
    let (u, dir) = unpack_edge_event(packed);
    let ui = u as usize;
    let (ru, ex_u) = arena.vertex_top_and_excess(u, time);
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return;
    }

    let rect = arena.rect;
    let w_2x = tile_dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(grid, rect, u, dir, edge_weights);

    if OPEN_BOUNDARY && dir == DIR_BOUNDARY {
        if ex_u < w_2x {
            arena
                .edge_queue
                .push(time + (w_2x - ex_u), pack_edge_event(u, DIR_BOUNDARY));
            return;
        }
        debug_assert_eq!(ex_u, w_2x);
        let leaf_u = arena.source_leaf[ui];
        augment_to_boundary_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            ru,
            leaf_u,
            time,
        );
        *unmatched_trees -= 1;
        arena.stats.augmentations += 1;
        return;
    }

    let TileStep::Interior(v) =
        tile_step::<IS_TORUS>(rect, grid.width(), grid.height(), allow_wrap_x, allow_wrap_y, u, dir)
    else {
        return;
    };
    let vi = v as usize;
    let (rv, ex_v) = arena.vertex_top_and_excess(v, time);
    if rv == ru {
        return;
    }

    if rv == NONE_U32 {
        if ex_u < w_2x {
            arena
                .edge_queue
                .push(time + (w_2x - ex_u), pack_edge_event(u, dir));
            return;
        }
        debug_assert_eq!(ex_u, w_2x);
        let cur_r = arena.current_radius(ru, time);
        arena.owner[vi] = ru;
        arena.source_leaf[vi] = arena.source_leaf[ui];
        arena.frozen_excess[vi] = -cur_r;
        arena.vert_next[vi] = arena.owned_head[ru as usize];
        arena.owned_head[ru as usize] = v;
        schedule_outgoing_vertex_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            v,
            time,
        );
        return;
    }

    let sv = arena.state[rv as usize];
    if sv == STATE_MINUS {
        return;
    }

    let slack = w_2x - ex_u - ex_v;
    if slack > 0 {
        if sv == STATE_FROZEN {
            arena.edge_queue.push(time + slack, pack_edge_event(u, dir));
        } else {
            debug_assert_eq!(slack & 1, 0);
            arena
                .edge_queue
                .push(time + (slack >> 1), pack_edge_event(u, dir));
        }
        return;
    }
    debug_assert_eq!(slack, 0);

    let leaf_u = arena.source_leaf[ui];
    let leaf_v = arena.source_leaf[vi];

    if sv == STATE_FROZEN {
        let mv = arena.match_region[rv as usize];
        if mv == NONE_U32 || (OPEN_BOUNDARY && mv == BOUNDARY_SENTINEL) {
            augment_into_frozen_endpoint_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                arena,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
            );
            *unmatched_trees -= 1;
            arena.stats.augmentations += 1;
        } else {
            grow_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                arena,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
            );
        }
    } else {
        let tid_u = arena.tree_id[ru as usize];
        let tid_v = arena.tree_id[rv as usize];
        if tid_u != tid_v {
            augment_two_trees_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                arena,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
            );
            *unmatched_trees -= 2;
            arena.stats.augmentations += 1;
        } else {
            shrink_blossom_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                arena,
                allow_wrap_x,
                allow_wrap_y,
                ru,
                rv,
                leaf_u,
                leaf_v,
                time,
            );
            arena.stats.blossoms_created += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grow_tree_tiled<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    plus_r: u32,
    plus_leaf: u32,
    frozen_r: u32,
    frozen_leaf: u32,
    time: i32,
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
    arena.set_region_state(frozen_r, STATE_MINUS, time);
    arena.add_to_tree_list(tid, frozen_r);
    schedule_shrink_event_tiled(arena, frozen_r, time);

    arena.tree_id[mi] = tid;
    arena.tree_parent[mi] = frozen_r;
    arena.parent_my_leaf[mi] = arena.match_my_leaf[mi];
    arena.parent_peer_leaf[mi] = arena.match_peer_leaf[mi];
    arena.set_region_state(mate_r, STATE_PLUS, time);
    arena.add_to_tree_list(tid, mate_r);
    schedule_region_as_plus_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        mate_r,
        time,
    );
}

fn rebase_blossom_tiled(arena: &mut TileArena, root_b: u32, root_leaf: u32) {
    let mut stack: Vec<(u32, u32)> = Vec::new();
    stack.push((root_b, root_leaf));

    while let Some((b, new_base_leaf)) = stack.pop() {
        if !arena.is_blossom(b) {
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
            let mut i = 1usize;
            while i < l {
                let c1 = arena.blossom_children_pool[s + i];
                let c2 = arena.blossom_children_pool[s + i + 1];
                let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
                if arena.is_blossom(c1) {
                    stack.push((c1, u_leaf));
                }
                if arena.is_blossom(c2) {
                    stack.push((c2, v_leaf));
                }
                i += 2;
            }
        }
        let base_c = arena.blossom_children_pool[s];
        if arena.is_blossom(base_c) {
            stack.push((base_c, new_base_leaf));
        }
    }
}

fn augment_tree_path_tiled(
    arena: &mut TileArena,
    start_plus: u32,
    init_mate: u32,
    init_my_leaf: u32,
    init_peer_leaf: u32,
) {
    let mut cur = start_plus;
    let mut new_mate = init_mate;
    let mut my_leaf = init_my_leaf;
    let mut peer_leaf = init_peer_leaf;

    loop {
        let ci = cur as usize;
        let old_mate = arena.match_region[ci];
        arena.match_region[ci] = new_mate;
        arena.match_my_leaf[ci] = my_leaf;
        arena.match_peer_leaf[ci] = peer_leaf;
        rebase_blossom_tiled(arena, cur, my_leaf);

        if old_mate == NONE_U32 {
            break;
        }
        let oi = old_mate as usize;
        let next_plus = arena.tree_parent_top(old_mate);
        let om_leaf = arena.parent_my_leaf[oi];
        let np_leaf = arena.parent_peer_leaf[oi];
        arena.match_region[oi] = next_plus;
        arena.match_my_leaf[oi] = om_leaf;
        arena.match_peer_leaf[oi] = np_leaf;
        rebase_blossom_tiled(arena, old_mate, om_leaf);

        new_mate = old_mate;
        my_leaf = np_leaf;
        peer_leaf = om_leaf;
        cur = next_plus;
    }
}

#[allow(clippy::too_many_arguments)]
fn freeze_tree_tiled<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    tid: u32,
    time: i32,
) {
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
        notify_plus_neighbors_of_frozen_region_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn augment_two_trees_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    r2: u32,
    leaf2: u32,
    time: i32,
) {
    let tid1 = arena.tree_id[r1 as usize];
    let tid2 = arena.tree_id[r2 as usize];
    augment_tree_path_tiled(arena, r1, r2, leaf1, leaf2);
    augment_tree_path_tiled(arena, r2, r1, leaf2, leaf1);
    freeze_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        tid1,
        time,
    );
    freeze_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        tid2,
        time,
    );
}

#[allow(clippy::too_many_arguments)]
fn augment_to_boundary_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    time: i32,
) {
    let tid1 = arena.tree_id[r1 as usize];
    augment_tree_path_tiled(arena, r1, BOUNDARY_SENTINEL, leaf1, NONE_U32);
    freeze_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        tid1,
        time,
    );
}

#[allow(clippy::too_many_arguments)]
fn augment_into_frozen_endpoint_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    leaf1: u32,
    rv: u32,
    leaf_v: u32,
    time: i32,
) {
    let tid1 = arena.tree_id[r1 as usize];
    let vi = rv as usize;
    arena.match_region[vi] = r1;
    arena.match_my_leaf[vi] = leaf_v;
    arena.match_peer_leaf[vi] = leaf1;
    rebase_blossom_tiled(arena, rv, leaf_v);
    augment_tree_path_tiled(arena, r1, rv, leaf1, leaf_v);
    freeze_tree_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        edge_weights,
        arena,
        allow_wrap_x,
        allow_wrap_y,
        tid1,
        time,
    );
}

#[allow(clippy::too_many_arguments)]
fn shrink_blossom_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    r1: u32,
    r2: u32,
    leaf1: u32,
    leaf2: u32,
    time: i32,
) {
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
    let pa_len = arena.path_a.len();
    for i in 0..pa_len {
        let c = arena.path_a[i];
        arena.new_children.push(c);
        if i + 1 < pa_len {
            let next = arena.path_a[i + 1] as usize;
            arena
                .new_edges
                .push((arena.parent_peer_leaf[next], arena.parent_my_leaf[next]));
        } else {
            arena.new_edges.push((leaf1, leaf2));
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
    }

    let cycle_len = arena.new_children.len();
    debug_assert!(cycle_len >= 3 && (cycle_len & 1) == 1);

    let b = arena.push_region(NONE_U32, STATE_PLUS, -time, NONE_U32, tid);
    let bi = b as usize;

    let pool_start = arena.blossom_children_pool.len() as u32;
    for i in 0..cycle_len {
        arena.blossom_children_pool.push(arena.new_children[i]);
        arena.blossom_edges_pool.push(arena.new_edges[i]);
    }
    arena.blossom_span[bi] = (pool_start, cycle_len as u32);

    let li = lca as usize;
    arena.tree_parent[bi] = arena.tree_parent_top(lca);
    arena.parent_my_leaf[bi] = arena.parent_my_leaf[li];
    arena.parent_peer_leaf[bi] = arena.parent_peer_leaf[li];
    arena.match_region[bi] = arena.match_region[li];
    arena.match_my_leaf[bi] = arena.match_my_leaf[li];
    arena.match_peer_leaf[bi] = arena.match_peer_leaf[li];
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
        arena.uf_parent[ci] = b;
        arena.uf_offset[ci] = r_c;
    }

    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let c = arena.requeue_regions[idx];
        schedule_region_as_plus_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            c,
            time,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_blossom_tiled<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    arena: &mut TileArena,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
    b: u32,
    time: i32,
) {
    let bi = b as usize;
    let tid = arena.tree_id[bi];
    let par = arena.tree_parent_top(b);
    let par_my_leaf = arena.parent_my_leaf[bi];
    let par_peer_leaf = arena.parent_peer_leaf[bi];
    let mate = arena.match_region[bi];
    let mate_my_leaf = arena.match_my_leaf[bi];
    let mate_peer_leaf = arena.match_peer_leaf[bi];

    arena.set_region_state(b, STATE_DEAD, time);

    let (start, len) = arena.blossom_span[bi];
    let s = start as usize;
    let m = len as usize;

    for i in 0..m {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        arena.parent_blossom[ci] = NONE_U32;
        arena.uf_parent[ci] = NONE_U32;
        arena.uf_offset[ci] = 0;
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

    let mut requeue_plus: Vec<u32> = Vec::new();
    let mut requeue_frozen: Vec<u32> = Vec::new();

    if j == 0 {
        let c0i = c0 as usize;
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = par;
        arena.parent_my_leaf[c0i] = par_my_leaf;
        arena.parent_peer_leaf[c0i] = par_peer_leaf;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_tiled(arena, c0, time);

        let mut i = 1usize;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled(arena, c1, c2, u_leaf, v_leaf, time);
            requeue_frozen.push(c1);
            requeue_frozen.push(c2);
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

            arena.tree_id[mci] = tid;
            if k == j {
                arena.tree_parent[mci] = par;
                arena.parent_my_leaf[mci] = par_my_leaf;
                arena.parent_peer_leaf[mci] = par_peer_leaf;
            } else {
                let prev_plus = arena.blossom_children_pool[s + k + 1];
                let (u_prev, v_prev) = arena.blossom_edges_pool[s + k];
                arena.tree_parent[mci] = prev_plus;
                arena.parent_my_leaf[mci] = u_prev;
                arena.parent_peer_leaf[mci] = v_prev;
            }
            arena.match_region[mci] = plus_c;
            arena.match_my_leaf[mci] = m_leaf;
            arena.match_peer_leaf[mci] = p_leaf;
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event_tiled(arena, minus_c, time);

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            requeue_plus.push(plus_c);

            k -= 2;
        }

        let c0i = c0 as usize;
        let c1 = arena.blossom_children_pool[s + 1];
        let (u0, v1) = arena.blossom_edges_pool[s];
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = c1;
        arena.parent_my_leaf[c0i] = u0;
        arena.parent_peer_leaf[c0i] = v1;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_tiled(arena, c0, time);

        let mut i = j + 1;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled(arena, c1, c2, u_leaf, v_leaf, time);
            requeue_frozen.push(c1);
            requeue_frozen.push(c2);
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

            arena.tree_id[mci] = tid;
            if k == j {
                arena.tree_parent[mci] = par;
                arena.parent_my_leaf[mci] = par_my_leaf;
                arena.parent_peer_leaf[mci] = par_peer_leaf;
            } else {
                let prev_plus = arena.blossom_children_pool[s + k - 1];
                let (prev_leaf, my_leaf) = arena.blossom_edges_pool[s + k - 1];
                arena.tree_parent[mci] = prev_plus;
                arena.parent_my_leaf[mci] = my_leaf;
                arena.parent_peer_leaf[mci] = prev_leaf;
            }
            arena.match_region[mci] = plus_c;
            arena.match_my_leaf[mci] = m_leaf;
            arena.match_peer_leaf[mci] = p_leaf;
            arena.set_region_state(minus_c, STATE_MINUS, time);
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event_tiled(arena, minus_c, time);

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            arena.set_region_state(plus_c, STATE_PLUS, time);
            arena.add_to_tree_list(tid, plus_c);
            requeue_plus.push(plus_c);

            k += 2;
        }

        let c0i = c0 as usize;
        let last_c = arena.blossom_children_pool[s + m - 1];
        let (last_leaf, u0) = arena.blossom_edges_pool[s + m - 1];
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = last_c;
        arena.parent_my_leaf[c0i] = u0;
        arena.parent_peer_leaf[c0i] = last_leaf;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        arena.set_region_state(c0, STATE_MINUS, time);
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event_tiled(arena, c0, time);

        let mut i = 1usize;
        while i < j {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair_tiled(arena, c1, c2, u_leaf, v_leaf, time);
            requeue_frozen.push(c1);
            requeue_frozen.push(c2);
            i += 2;
        }
    }

    for r in requeue_plus {
        schedule_region_as_plus_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        );
    }
    for r in requeue_frozen {
        notify_plus_neighbors_of_frozen_region_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            arena,
            allow_wrap_x,
            allow_wrap_y,
            r,
            time,
        );
    }
}

#[inline]
fn freeze_expanded_pair_tiled(
    arena: &mut TileArena,
    c1: u32,
    c2: u32,
    u_leaf: u32,
    v_leaf: u32,
    time: i32,
) {
    let i1 = c1 as usize;
    let i2 = c2 as usize;
    arena.tree_id[i1] = NONE_U32;
    arena.tree_parent[i1] = NONE_U32;
    arena.match_region[i1] = c2;
    arena.match_my_leaf[i1] = u_leaf;
    arena.match_peer_leaf[i1] = v_leaf;
    arena.set_region_state(c1, STATE_FROZEN, time);

    arena.tree_id[i2] = NONE_U32;
    arena.tree_parent[i2] = NONE_U32;
    arena.match_region[i2] = c1;
    arena.match_my_leaf[i2] = v_leaf;
    arena.match_peer_leaf[i2] = u_leaf;
    arena.set_region_state(c2, STATE_FROZEN, time);
}

fn leaf_dual_sum_below_lca_tiled(arena: &TileArena, leaf_a: u32, leaf_b: u32) -> i32 {
    let mut sum = 0i32;
    let mut anc_a: Vec<u32> = Vec::new();
    let mut cur = leaf_a;
    while cur != NONE_U32 {
        anc_a.push(cur);
        cur = arena.parent_blossom[cur as usize];
    }
    let mut lca = NONE_U32;
    let mut cur_b = leaf_b;
    while cur_b != NONE_U32 {
        if anc_a.contains(&cur_b) {
            lca = cur_b;
            break;
        }
        sum += arena.radius_offset[cur_b as usize];
        cur_b = arena.parent_blossom[cur_b as usize];
    }
    for &r in &anc_a {
        if r == lca {
            break;
        }
        sum += arena.radius_offset[r as usize];
    }
    sum
}

fn leaf_dual_sum_total_tiled(arena: &TileArena, leaf: u32) -> i32 {
    let mut sum = 0i32;
    let mut cur = leaf;
    while cur != NONE_U32 {
        sum += arena.radius_offset[cur as usize];
        cur = arena.parent_blossom[cur as usize];
    }
    sum
}

pub(crate) fn extract_matching_tiled<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &TileArena,
) -> (Vec<MatchedPair>, u64, Option<[bool; 2]>) {
    let n_regions = arena.state.len();
    let mut pairs = Vec::with_capacity((arena.num_defects as usize).div_ceil(2));
    let mut unpack_stack: Vec<u32> = Vec::new();
    let mut total_weight = 0u64;
    let mut winding = [false, false];

    for r in 0..n_regions {
        if arena.parent_blossom[r] != NONE_U32 || arena.state[r] == STATE_DEAD {
            continue;
        }
        let m = arena.match_region[r];
        if m == BOUNDARY_SENTINEL {
            let leaf = arena.match_my_leaf[r];
            let u = NodeId(arena.leaf_node[leaf as usize]);
            let weight = if UNIT_WEIGHT {
                grid.boundary_distance(u.0)
            } else {
                (leaf_dual_sum_total_tiled(arena, leaf) / 2) as u32
            };
            pairs.push(MatchedPair {
                u,
                v: None,
                weight,
                torus_crossing: [false, false],
            });
            total_weight += u64::from(weight);
            unpack_stack.push(r as u32);
        } else if (r as u32) < m {
            let lu = arena.match_my_leaf[r];
            let lv = arena.match_peer_leaf[r];
            let u = NodeId(arena.leaf_node[lu as usize]);
            let v = NodeId(arena.leaf_node[lv as usize]);
            let (weight, crossing) = if UNIT_WEIGHT {
                grid.manhattan_distance(u, v)
            } else {
                let w = (leaf_dual_sum_below_lca_tiled(arena, lu, lv) / 2) as u32;
                let (_, c) = grid.manhattan_distance(u, v);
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
            total_weight += u64::from(weight);
            unpack_stack.push(r as u32);
            unpack_stack.push(m);
        }
    }

    while let Some(b) = unpack_stack.pop() {
        if !arena.is_blossom(b) {
            continue;
        }
        let (start, len) = arena.blossom_span[b as usize];
        let s = start as usize;
        let l = len as usize;
        unpack_stack.push(arena.blossom_children_pool[s]);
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
                let w = (leaf_dual_sum_below_lca_tiled(arena, lu, lv) / 2) as u32;
                let (_, c) = grid.manhattan_distance(u, v);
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
            total_weight += u64::from(weight);
            unpack_stack.push(c1);
            unpack_stack.push(c2);
            i += 2;
        }
    }

    let homology_winding = if IS_TORUS { Some(winding) } else { None };
    (pairs, total_weight, homology_winding)
}

pub(crate) fn compute_dual_objective_2x_tiled(arena: &TileArena) -> i64 {
    let mut sum = 0i64;
    for r in 0..arena.state.len() {
        if arena.state[r] != STATE_DEAD {
            sum += i64::from(arena.radius_offset[r]);
        }
    }
    sum
}

fn collect_blossom_member_defects_tiled(arena: &TileArena, blossom: u32) -> Vec<NodeId> {
    let mut members = Vec::new();
    let mut stack = vec![blossom];
    while let Some(r) = stack.pop() {
        if !arena.is_blossom(r) {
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

pub(crate) fn build_dual_certificate_tiled(
    arena: &TileArena,
    num_nodes: usize,
    primal_weight: u64,
    dual_objective_2x: i64,
) -> DualCertificate {
    let mut node_duals_2x = vec![0i32; num_nodes];
    let n_regions = arena.state.len();
    for r in 0..n_regions {
        let leaf = arena.leaf_node[r];
        if leaf != NONE_U32 {
            node_duals_2x[leaf as usize] = arena.radius_offset[r];
        }
    }

    let mut active_parent = vec![NONE_U32; n_regions];
    for (r, slot) in active_parent.iter_mut().enumerate() {
        if arena.leaf_node[r] != NONE_U32
            || arena.state[r] == STATE_DEAD
            || arena.radius_offset[r] <= 0
        {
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
    for (r, &p) in active_parent.iter().enumerate() {
        if arena.leaf_node[r] != NONE_U32
            || arena.state[r] == STATE_DEAD
            || arena.radius_offset[r] <= 0
        {
            continue;
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects_tiled(arena, r as u32);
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
