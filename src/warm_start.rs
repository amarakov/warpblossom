use crate::arena::{
    SolverArena, BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_PLUS,
};
use crate::grid::{ImplicitGrid, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP};
use crate::parallel_blossom::{
    build_dual_certificate_tiled, compute_dual_objective_2x_tiled, extract_matching_tiled,
    merge_tiles_x, merge_tiles_y, pair_dist1_tiled, resume_merged_arena, run_blossom_loop,
    schedule_outgoing_vertex_tiled, seam_cap_2x, solve_parallel_inner, TileArena, TileRect,
};
use crate::traits::DualGridMetric;
use crate::types::{
    BlossomDualEntry, BlossomId, DualCertificate, GridEdgeWeights, MatchingSolution, NodeId,
    SeamAxis, SeamShift, SolveStats, SolverConfig, Topology, WarmState, WarpError, WeightMode,
    WindowPlacement,
};
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Debug)]
pub(crate) struct WarmArenaSnapshot {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) num_defects: u32,
    pub(crate) owner: Vec<u32>,
    pub(crate) source_leaf: Vec<u32>,
    pub(crate) vert_next: Vec<u32>,
    pub(crate) frozen_excess: Vec<i32>,
    pub(crate) defect_region: Vec<u32>,
    pub(crate) leaf_node: Vec<u32>,
    pub(crate) parent_blossom: Vec<u32>,
    pub(crate) state: Vec<u8>,
    pub(crate) radius_offset: Vec<i32>,
    pub(crate) owned_head: Vec<u32>,
    pub(crate) match_region: Vec<u32>,
    pub(crate) match_my_leaf: Vec<u32>,
    pub(crate) match_peer_leaf: Vec<u32>,
    pub(crate) blossom_span: Vec<(u32, u32)>,
    pub(crate) blossom_children_pool: Vec<u32>,
    pub(crate) blossom_edges_pool: Vec<(u32, u32)>,
    pub(crate) edge_weights: Option<GridEdgeWeights>,
}

fn compress_uf_forest(
    parent_blossom: &[u32],
    state: &[u8],
    radius_offset: &[i32],
) -> (Vec<u32>, Vec<i32>) {
    let n = state.len();
    let mut uf_parent = vec![NONE_U32; n];
    let mut uf_offset = vec![0i32; n];
    let mut done = vec![0u8; n];
    let mut chain: Vec<u32> = Vec::new();

    for r in 0..n {
        if done[r] != 0 || state[r] == STATE_DEAD {
            continue;
        }
        chain.clear();
        let mut cur = r;
        while done[cur] == 0 && parent_blossom[cur] != NONE_U32 {
            chain.push(cur as u32);
            cur = parent_blossom[cur] as usize;
        }
        let (top, mut acc) = if parent_blossom[cur] == NONE_U32 {
            uf_parent[cur] = NONE_U32;
            uf_offset[cur] = 0;
            done[cur] = 1;
            (cur as u32, 0i32)
        } else {
            let t = if uf_parent[cur] == NONE_U32 {
                cur as u32
            } else {
                uf_parent[cur]
            };
            (t, uf_offset[cur])
        };
        while let Some(node) = chain.pop() {
            let ni = node as usize;
            acc += radius_offset[ni];
            uf_parent[ni] = top;
            uf_offset[ni] = acc;
            done[ni] = 1;
        }
    }

    (uf_parent, uf_offset)
}

fn compress_kept_uf_forest(
    parent_blossom: &[u32],
    state: &[u8],
    peel: &[u8],
    radius_offset: &[i32],
) -> (Vec<u32>, Vec<i32>) {
    let n = state.len();
    let mut top_of = vec![NONE_U32; n];
    let mut uf_offset = vec![0i32; n];
    let mut done = vec![0u8; n];
    let mut chain: Vec<u32> = Vec::new();

    for r in 0..n {
        if done[r] != 0 || state[r] == STATE_DEAD || peel[r] != 0 {
            continue;
        }
        chain.clear();
        let mut cur = r;
        while done[cur] == 0 {
            let p = parent_blossom[cur];
            if p == NONE_U32 || peel[p as usize] != 0 {
                break;
            }
            chain.push(cur as u32);
            cur = p as usize;
        }
        let (top, mut acc) = if done[cur] != 0 {
            (top_of[cur], uf_offset[cur])
        } else {
            top_of[cur] = cur as u32;
            uf_offset[cur] = 0;
            done[cur] = 1;
            (cur as u32, 0i32)
        };
        while let Some(node) = chain.pop() {
            let ni = node as usize;
            acc += radius_offset[ni];
            top_of[ni] = top;
            uf_offset[ni] = acc;
            done[ni] = 1;
        }
    }

    (top_of, uf_offset)
}

impl WarmArenaSnapshot {
    pub(crate) fn empty(
        width: u32,
        height: u32,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Self {
        let n_nodes = (width as usize) * (height as usize);
        Self {
            width,
            height,
            num_defects: 0,
            owner: vec![NONE_U32; n_nodes],
            source_leaf: vec![NONE_U32; n_nodes],
            vert_next: vec![NONE_U32; n_nodes],
            frozen_excess: vec![0; n_nodes],
            defect_region: vec![NONE_U32; n_nodes],
            leaf_node: Vec::new(),
            parent_blossom: Vec::new(),
            state: Vec::new(),
            radius_offset: Vec::new(),
            owned_head: Vec::new(),
            match_region: Vec::new(),
            match_my_leaf: Vec::new(),
            match_peer_leaf: Vec::new(),
            blossom_span: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            edge_weights: edge_weights.cloned(),
        }
    }

    pub(crate) fn from_tile_arena(
        arena: TileArena,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Self {
        Self {
            width: arena.rect.x1 - arena.rect.x0,
            height: arena.rect.y1 - arena.rect.y0,
            num_defects: arena.num_defects,
            owner: arena.owner,
            source_leaf: arena.source_leaf,
            vert_next: arena.vert_next,
            frozen_excess: arena.frozen_excess,
            defect_region: arena.defect_region,
            leaf_node: arena.leaf_node,
            parent_blossom: arena.parent_blossom,
            state: arena.state,
            radius_offset: arena.radius_offset,
            owned_head: arena.owned_head,
            match_region: arena.match_region,
            match_my_leaf: arena.match_my_leaf,
            match_peer_leaf: arena.match_peer_leaf,
            blossom_span: arena.blossom_span,
            blossom_children_pool: arena.blossom_children_pool,
            blossom_edges_pool: arena.blossom_edges_pool,
            edge_weights: edge_weights.cloned(),
        }
    }

    pub(crate) fn from_solver_arena(
        arena: &SolverArena,
        width: u32,
        height: u32,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Self {
        let (_uf_parent, uf_offset) =
            compress_uf_forest(&arena.parent_blossom, &arena.state, &arena.radius_offset);
        let n_nodes = arena.num_nodes;
        let mut frozen_excess = vec![0i32; n_nodes];
        for (v, slot) in frozen_excess.iter_mut().enumerate().take(n_nodes) {
            let own = arena.owner[v];
            if own != NONE_U32 {
                *slot = arena.frozen_excess[v] - uf_offset[own as usize];
            }
        }
        Self {
            width,
            height,
            num_defects: arena.num_defects,
            owner: arena.owner.clone(),
            source_leaf: arena.source_leaf.clone(),
            vert_next: arena.vert_next.clone(),
            frozen_excess,
            defect_region: arena.defect_region.clone(),
            leaf_node: arena.leaf_node.clone(),
            parent_blossom: arena.parent_blossom.clone(),
            state: arena.state.clone(),
            radius_offset: arena.radius_offset.clone(),
            owned_head: arena.owned_head.clone(),
            match_region: arena.match_region.clone(),
            match_my_leaf: arena.match_my_leaf.clone(),
            match_peer_leaf: arena.match_peer_leaf.clone(),
            blossom_span: arena.blossom_span.clone(),
            blossom_children_pool: arena.blossom_children_pool.clone(),
            blossom_edges_pool: arena.blossom_edges_pool.clone(),
            edge_weights: edge_weights.cloned(),
        }
    }
}

fn collect_blossom_member_defects_snap(snap: &WarmArenaSnapshot, blossom: u32) -> Vec<NodeId> {
    let mut members = Vec::new();
    let mut stack = vec![blossom];
    while let Some(r) = stack.pop() {
        let leaf = snap.leaf_node[r as usize];
        if leaf != NONE_U32 {
            members.push(NodeId(leaf));
        } else {
            let (start, len) = snap.blossom_span[r as usize];
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                stack.push(snap.blossom_children_pool[s + i]);
            }
        }
    }
    members
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_warm_state_from_snapshot(
    topology: Topology,
    weight_mode: WeightMode,
    defects: &[NodeId],
    sol: &MatchingSolution,
    snap: WarmArenaSnapshot,
    placement: Option<WindowPlacement>,
    last_retained_pairs: u32,
    last_dissolved_pairs: u32,
    last_retained_defects: u32,
    last_released_defects: u32,
) -> WarmState {
    let (w, h) = topology.dimensions();
    let n_nodes = (w as usize) * (h as usize);

    let mut node_duals_2x = vec![0i32; n_nodes];
    let n_regions = snap.state.len();
    for r in 0..n_regions {
        let leaf = snap.leaf_node[r];
        if leaf != NONE_U32 {
            node_duals_2x[leaf as usize] = snap.radius_offset[r];
        }
    }

    let mut mate_node = vec![NodeId::NONE; n_nodes];
    for p in &sol.pairs {
        if let Some(v) = p.v {
            mate_node[p.u.index()] = v;
            mate_node[v.index()] = p.u;
        }
    }

    let mut defect_flags = vec![0u64; n_nodes.div_ceil(64)];
    for &d in defects {
        let idx = d.index();
        defect_flags[idx >> 6] |= 1u64 << (idx & 63);
    }

    let mut active_parent = vec![NONE_U32; n_regions];
    for (r, slot) in active_parent.iter_mut().enumerate() {
        if snap.leaf_node[r] != NONE_U32 || snap.state[r] == STATE_DEAD || snap.radius_offset[r] <= 0
        {
            continue;
        }
        let mut p = snap.parent_blossom[r];
        while p != NONE_U32
            && (snap.state[p as usize] == STATE_DEAD || snap.radius_offset[p as usize] <= 0)
        {
            p = snap.parent_blossom[p as usize];
        }
        *slot = p;
    }

    let mut blossom_duals = Vec::new();
    for (r, &p) in active_parent.iter().enumerate() {
        if snap.leaf_node[r] != NONE_U32 || snap.state[r] == STATE_DEAD || snap.radius_offset[r] <= 0
        {
            continue;
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects_snap(&snap, r as u32);
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(r as u32),
            z_2x: snap.radius_offset[r] as u32,
            parent: parent_id,
            member_nodes,
        });
    }

    let effective_placement = match (placement, topology) {
        (Some(p), _) => Some(p),
        (None, Topology::TorusGrid2D { width, height }) => {
            Some(WindowPlacement::from_origin(width, height, 0, 0))
        }
        (None, Topology::PlanarGrid2D { .. }) => None,
    };

    WarmState {
        topology,
        weight_mode,
        node_duals_2x,
        mate_node,
        blossom_duals,
        defect_flags,
        placement: effective_placement,
        snapshot: snap,
        last_retained_pairs,
        last_dissolved_pairs,
        last_retained_defects,
        last_released_defects,
    }
}

struct AxisTables {
    old_x_to_new_x: Vec<u32>,
    old_y_to_new_y: Vec<u32>,
    new_x_to_old_x: Vec<u32>,
    new_y_to_old_y: Vec<u32>,
    old_x_seam_dirty: Vec<bool>,
    old_y_seam_dirty: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
fn build_axis_1d(
    torus_len: u32,
    old_len: u32,
    old_origin: u32,
    old_is_torus: bool,
    old_open: bool,
    new_len: u32,
    new_origin: u32,
    new_is_torus: bool,
    new_open: bool,
) -> (Vec<u32>, Vec<u32>, Vec<bool>) {
    let old_l = old_len as usize;
    let new_l = new_len as usize;
    let mut old_to_new = vec![NONE_U32; old_l];
    let mut new_to_old = vec![NONE_U32; new_l];

    for gx in 0..new_len {
        let tx = (new_origin + gx) % torus_len;
        let dx = if tx >= old_origin {
            tx - old_origin
        } else {
            tx + torus_len - old_origin
        };
        if dx < old_len {
            new_to_old[gx as usize] = dx;
            old_to_new[dx as usize] = gx;
        }
    }

    let mut old_dirty = vec![false; old_l];
    for ox in 0..old_len {
        let gx = old_to_new[ox as usize];
        if gx == NONE_U32 {
            old_dirty[ox as usize] = true;
            continue;
        }

        let old_prev = if ox > 0 {
            Some(ox - 1)
        } else if old_is_torus {
            Some(old_len - 1)
        } else {
            None
        };
        let new_prev = if gx > 0 {
            Some(gx - 1)
        } else if new_is_torus {
            Some(new_len - 1)
        } else {
            None
        };
        let prev_ok = match (old_prev, new_prev) {
            (None, None) => true,
            (Some(op), Some(np)) => old_to_new[op as usize] == np,
            _ => false,
        };

        let old_next = if ox + 1 < old_len {
            Some(ox + 1)
        } else if old_is_torus {
            Some(0)
        } else {
            None
        };
        let new_next = if gx + 1 < new_len {
            Some(gx + 1)
        } else if new_is_torus {
            Some(0)
        } else {
            None
        };
        let next_ok = match (old_next, new_next) {
            (None, None) => true,
            (Some(on), Some(nn)) => old_to_new[on as usize] == nn,
            _ => false,
        };

        let old_perim = old_open && (ox == 0 || ox + 1 == old_len);
        let new_perim = new_open && (gx == 0 || gx + 1 == new_len);

        if !prev_ok || !next_ok || old_perim != new_perim {
            old_dirty[ox as usize] = true;
        }
    }

    (old_to_new, new_to_old, old_dirty)
}

#[allow(clippy::too_many_arguments)]
fn build_axis_tables(
    old_topo: Topology,
    new_topo: Topology,
    old_placement: WindowPlacement,
    new_placement: WindowPlacement,
    shift: Option<&SeamShift>,
) -> AxisTables {
    let (old_w, old_h) = old_topo.dimensions();
    let (new_w, new_h) = new_topo.dimensions();
    let old_is_torus = old_topo.is_torus();
    let new_is_torus = new_topo.is_torus();
    let old_open = old_topo.has_open_boundary();
    let new_open = new_topo.has_open_boundary();

    let (old_x_to_new_x, new_x_to_old_x, mut old_x_seam_dirty) = build_axis_1d(
        new_placement.torus_width,
        old_w,
        old_placement.origin_x,
        old_is_torus,
        old_open,
        new_w,
        new_placement.origin_x,
        new_is_torus,
        new_open,
    );

    let (old_y_to_new_y, new_y_to_old_y, mut old_y_seam_dirty) = build_axis_1d(
        new_placement.torus_height,
        old_h,
        old_placement.origin_y,
        old_is_torus,
        old_open,
        new_h,
        new_placement.origin_y,
        new_is_torus,
        new_open,
    );

    if let Some(sh) = shift {
        if sh.dirty_margin > 0 {
            let m = sh.dirty_margin;
            match sh.axis {
                SeamAxis::VerticalX => {
                    for &idx in &[sh.old_seam_index, sh.new_seam_index] {
                        if idx < old_w {
                            let lo = idx.saturating_sub(m);
                            let hi = (idx + m).min(old_w - 1);
                            for x in lo..=hi {
                                old_x_seam_dirty[x as usize] = true;
                            }
                        }
                    }
                }
                SeamAxis::HorizontalY => {
                    for &idx in &[sh.old_seam_index, sh.new_seam_index] {
                        if idx < old_h {
                            let lo = idx.saturating_sub(m);
                            let hi = (idx + m).min(old_h - 1);
                            for y in lo..=hi {
                                old_y_seam_dirty[y as usize] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    AxisTables {
        old_x_to_new_x,
        old_y_to_new_y,
        new_x_to_old_x,
        new_y_to_old_y,
        old_x_seam_dirty,
        old_y_seam_dirty,
    }
}

#[inline]
fn old_dir_weight_2x(
    old_is_torus: bool,
    old_w: u32,
    old_h: u32,
    u: u32,
    dir: u8,
    ew: &GridEdgeWeights,
) -> i32 {
    let w = old_w as usize;
    let h = old_h as usize;
    let x = (u % old_w) as usize;
    let y = (u / old_w) as usize;
    let raw = if old_is_torus {
        match dir {
            DIR_LEFT => {
                let lx = if x == 0 { w - 1 } else { x - 1 };
                ew.horizontal[y * w + lx]
            }
            DIR_RIGHT => ew.horizontal[y * w + x],
            DIR_UP => {
                let uy = if y == 0 { h - 1 } else { y - 1 };
                ew.vertical[uy * w + x]
            }
            _ => ew.vertical[y * w + x],
        }
    } else {
        match dir {
            DIR_LEFT => ew.horizontal[y * (w - 1) + (x - 1)],
            DIR_RIGHT => ew.horizontal[y * (w - 1) + x],
            DIR_UP => ew.vertical[(y - 1) * w + x],
            _ => ew.vertical[y * w + x],
        }
    };
    i32::from(raw) * 2
}

#[inline]
const fn remap_opt_reg(v: u32, map: &[u32]) -> u32 {
    if v == NONE_U32 {
        NONE_U32
    } else {
        map[v as usize]
    }
}

#[inline]
const fn remap_match_opt(v: u32, map: &[u32]) -> u32 {
    if v == NONE_U32 || v == BOUNDARY_SENTINEL {
        v
    } else {
        map[v as usize]
    }
}

#[inline]
fn map_old_node_to_new(
    u_old: u32,
    old_w: u32,
    new_w: u32,
    old_x_to_new_x: &[u32],
    old_y_to_new_y: &[u32],
) -> u32 {
    let ox = (u_old % old_w) as usize;
    let oy = (u_old / old_w) as usize;
    let gx = old_x_to_new_x[ox];
    let gy = old_y_to_new_y[oy];
    debug_assert!(gx != NONE_U32 && gy != NONE_U32);
    gy * new_w + gx
}

#[inline]
fn map_old_node_to_tile_local(
    u_old: u32,
    old_w: u32,
    rect: TileRect,
    old_x_to_new_x: &[u32],
    old_y_to_new_y: &[u32],
) -> u32 {
    let ox = (u_old % old_w) as usize;
    let oy = (u_old / old_w) as usize;
    let gx = old_x_to_new_x[ox];
    let gy = old_y_to_new_y[oy];
    let tw = rect.x1 - rect.x0;
    debug_assert!(gx >= rect.x0 && gx < rect.x1 && gy >= rect.y0 && gy < rect.y1);
    (gy - rect.y0) * tw + (gx - rect.x0)
}

#[inline]
fn mark_peel(r: u32, peel: &mut [u8], worklist: &mut Vec<u32>) {
    let ri = r as usize;
    if peel[ri] == 0 {
        peel[ri] = 1;
        worklist.push(r);
    }
}

fn drain_peel_worklist(
    snap: &WarmArenaSnapshot,
    partner: &[u32],
    peel: &mut [u8],
    worklist: &mut Vec<u32>,
) {
    while let Some(r) = worklist.pop() {
        let ri = r as usize;
        let p = snap.parent_blossom[ri];
        if p != NONE_U32 {
            mark_peel(p, peel, worklist);
        }
        let mate = partner[ri];
        if mate != NONE_U32 {
            mark_peel(mate, peel, worklist);
        }
        if snap.leaf_node[ri] == NONE_U32 {
            let (s, l) = snap.blossom_span[ri];
            if l > 0 {
                let c0 = snap.blossom_children_pool[s as usize];
                mark_peel(c0, peel, worklist);
            }
        }
    }
}

fn choose_warm_tile_grid(
    new_w: u32,
    new_h: u32,
    released_est: u32,
    config: &SolverConfig,
) -> (u32, u32) {
    if config.parallel_threads <= 1 || released_est < 200 || new_w < 64 || new_h < 64 {
        return (1, 1);
    }
    if let Some((rx, ry)) = config.tile_grid {
        let max_tx = (new_w / 16).max(1);
        let max_ty = (new_h / 16).max(1);
        return (rx.clamp(1, max_tx), ry.clamp(1, max_ty));
    }
    let threads = (config.parallel_threads as u32).min(64);
    let min_dim = new_w.min(new_h);
    let target_tiles = if min_dim >= 150 && threads >= 4 && released_est >= (min_dim * 2).max(400) {
        4u32
    } else if min_dim >= 80 && threads >= 2 && released_est >= min_dim.max(200) {
        2u32
    } else {
        1u32
    };
    let mut tx = 1u32;
    let mut ty = 1u32;
    while tx * ty < target_tiles {
        let can_x = new_w / (tx * 2) >= 24;
        let can_y = new_h / (ty * 2) >= 24;
        if !can_x && !can_y {
            break;
        }
        if can_y && (!can_x || new_h * tx >= new_w * ty) {
            ty *= 2;
        } else {
            tx *= 2;
        }
    }
    (tx, ty)
}

fn build_warm_axis_cuts(len: u32, t: u32, new_to_old: &[u32]) -> Vec<u32> {
    let mut cuts = Vec::with_capacity((t as usize) + 1);
    cuts.push(0);
    for i in 1..t {
        let mut c = ((u64::from(i) * u64::from(len)) / u64::from(t)) as u32;
        if (c as usize) < new_to_old.len() {
            let near_empty = |pos: u32| -> bool {
                let lo = pos.saturating_sub(4) as usize;
                let hi = (pos + 4).min(len - 1) as usize;
                (lo..=hi).any(|k| new_to_old[k] == NONE_U32)
            };
            if near_empty(c) {
                let prev = *cuts.last().unwrap();
                let next_lim = (((u64::from(i + 1) * u64::from(len)) / u64::from(t)) as u32)
                    .saturating_sub(12);
                if c + 12 < next_lim && !near_empty(c + 12) {
                    c += 12;
                } else if c > prev + 24 && !near_empty(c - 12) {
                    c -= 12;
                }
            }
        }
        cuts.push(c);
    }
    cuts.push(len);
    cuts
}

#[inline]
fn find_cut_bucket(coord: u32, cuts: &[u32]) -> usize {
    let mut lo = 0usize;
    let mut hi = cuts.len() - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if coord < cuts[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_incremental_warm(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: &WarmState,
    shift: Option<&SeamShift>,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    if warm_state.weight_mode != weight_mode {
        return Err(WarpError::TopologyMismatch);
    }
    let old_dims = warm_state.topology.dimensions();
    let new_dims = grid.topology().dimensions();
    if old_dims != new_dims {
        return Err(WarpError::TopologyMismatch);
    }
    let placement = warm_state
        .placement
        .unwrap_or_else(|| WindowPlacement::from_origin(new_dims.0, new_dims.1, 0, 0));
    let extra_dirty = shift.map(|s| s.dirty_nodes.as_slice()).unwrap_or(&[]);

    solve_mapped_warm(
        grid,
        weight_mode,
        config,
        warm_state,
        placement,
        placement,
        shift,
        extra_dirty,
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_window_warm(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: &WarmState,
    new_placement: WindowPlacement,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    if warm_state.weight_mode != weight_mode {
        return Err(WarpError::TopologyMismatch);
    }
    let (new_w, new_h) = grid.topology().dimensions();
    if new_placement.torus_width == 0
        || new_placement.torus_height == 0
        || new_w > new_placement.torus_width
        || new_h > new_placement.torus_height
    {
        return Err(WarpError::TopologyMismatch);
    }

    let old_placement = match (warm_state.topology, warm_state.placement) {
        (Topology::TorusGrid2D { width, height }, _) => {
            if width != new_placement.torus_width || height != new_placement.torus_height {
                return Err(WarpError::TopologyMismatch);
            }
            WindowPlacement::from_origin(width, height, 0, 0)
        }
        (Topology::PlanarGrid2D { width, height, .. }, Some(p)) => {
            if p.torus_width != new_placement.torus_width
                || p.torus_height != new_placement.torus_height
                || width > p.torus_width
                || height > p.torus_height
            {
                return Err(WarpError::TopologyMismatch);
            }
            p
        }
        (Topology::PlanarGrid2D { .. }, None) => {
            return Err(WarpError::TopologyMismatch);
        }
    };

    solve_mapped_warm(
        grid,
        weight_mode,
        config,
        warm_state,
        old_placement,
        new_placement,
        None,
        &[],
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_mapped_warm(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: &WarmState,
    old_placement: WindowPlacement,
    new_placement: WindowPlacement,
    shift: Option<&SeamShift>,
    extra_dirty_new_nodes: &[NodeId],
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    grid.validate_edge_weights(weight_mode, new_edge_weights)?;
    let is_torus = grid.is_torus();
    let open_boundary = grid.has_open_boundary();
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    let run = || match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => solve_mapped_warm_typed::<true, false, true>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (false, false, true) => solve_mapped_warm_typed::<false, false, true>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (false, true, true) => solve_mapped_warm_typed::<false, true, true>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (true, false, false) => solve_mapped_warm_typed::<true, false, false>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
        (false, false, false) => solve_mapped_warm_typed::<false, false, false>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
        (false, true, false) => solve_mapped_warm_typed::<false, true, false>(
            grid,
            weight_mode,
            config,
            warm_state,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
        (true, true, _) => Err(WarpError::InvalidDimensions),
    };

    if let Some(pool) = thread_pool {
        pool.install(run)
    } else {
        run()
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_mapped_warm_typed<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: &WarmState,
    old_placement: WindowPlacement,
    new_placement: WindowPlacement,
    shift: Option<&SeamShift>,
    extra_dirty_new_nodes: &[NodeId],
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    let start_instant = Instant::now();
    let new_w = grid.width();
    let new_h = grid.height();
    let new_w_usize = new_w as usize;
    let new_h_usize = new_h as usize;
    let n_new = grid.num_nodes();
    let n_new_usize = n_new as usize;

    if !OPEN_BOUNDARY && (new_defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    let mut new_defect_mask = vec![0u8; n_new_usize];
    for &d in new_defects {
        if d.0 >= n_new {
            return Err(WarpError::OutOfBoundsNode);
        }
        let di = d.0 as usize;
        if new_defect_mask[di] != 0 {
            return Err(WarpError::DuplicateDefect);
        }
        new_defect_mask[di] = 1;
    }

    if new_defects.is_empty() {
        let snap = &warm_state.snapshot;
        let old_pairs = count_total_pairs_in_snapshot(snap);
        let stats = SolveStats {
            num_nodes: n_new,
            num_defects: 0,
            warm_start_unmatched_paths: old_pairs,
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
                node_duals_2x: vec![0; n_new_usize],
                blossom_duals: Vec::new(),
                primal_weight: 0,
                dual_objective_2x: 0,
            })
        } else {
            None
        };
        let empty_snap = WarmArenaSnapshot::empty(
            new_w,
            new_h,
            if UNIT_WEIGHT { None } else { new_edge_weights },
        );
        let next_warm = build_warm_state_from_snapshot(
            grid.topology(),
            weight_mode,
            new_defects,
            &sol,
            empty_snap,
            Some(new_placement),
            0,
            old_pairs,
            0,
            0,
        );
        return Ok((sol, next_warm, cert));
    }

    let snap = &warm_state.snapshot;
    let old_w = snap.width;
    let old_h = snap.height;
    let old_w_usize = old_w as usize;
    let old_h_usize = old_h as usize;
    let old_n_reg = snap.state.len();

    if snap.num_defects == 0 || old_n_reg == 0 {
        let (sol, cert, snap_opt) = solve_parallel_inner(
            grid,
            weight_mode,
            config,
            new_defects,
            new_edge_weights,
            build_certificate,
            true,
            None,
        )?;
        let fresh_snap = snap_opt.ok_or(WarpError::CertificateInvalid)?;
        let next_warm = build_warm_state_from_snapshot(
            grid.topology(),
            weight_mode,
            new_defects,
            &sol,
            fresh_snap,
            Some(new_placement),
            0,
            0,
            0,
            new_defects.len() as u32,
        );
        return Ok((sol, next_warm, cert));
    }

    let tables = build_axis_tables(
        warm_state.topology,
        grid.topology(),
        old_placement,
        new_placement,
        shift,
    );

    let mut partner = vec![NONE_U32; old_n_reg];
    for r in 0..old_n_reg {
        if snap.state[r] == STATE_DEAD {
            continue;
        }
        if snap.parent_blossom[r] == NONE_U32 {
            let m = snap.match_region[r];
            if m != NONE_U32 && m != BOUNDARY_SENTINEL {
                partner[r] = m;
            }
        }
        if snap.leaf_node[r] == NONE_U32 {
            let (s, l) = snap.blossom_span[r];
            let so = s as usize;
            let lo = l as usize;
            let mut i = 1usize;
            while i + 1 < lo {
                let c1 = snap.blossom_children_pool[so + i];
                let c2 = snap.blossom_children_pool[so + i + 1];
                partner[c1 as usize] = c2;
                partner[c2 as usize] = c1;
                i += 2;
            }
        }
    }

    let mut peel = vec![0u8; old_n_reg];
    let mut worklist: Vec<u32> = Vec::new();

    if !config.warm_start_retain_blossoms {
        for r in 0..old_n_reg {
            if snap.state[r] != STATE_DEAD && snap.leaf_node[r] == NONE_U32 {
                mark_peel(r as u32, &mut peel, &mut worklist);
            }
        }
    }

    for &d_new in extra_dirty_new_nodes {
        if d_new.0 < n_new {
            let gx = (d_new.0 % new_w) as usize;
            let gy = (d_new.0 / new_w) as usize;
            let ox = tables.new_x_to_old_x[gx];
            let oy = tables.new_y_to_old_y[gy];
            if ox != NONE_U32 && oy != NONE_U32 {
                let u_old = (oy as usize) * old_w_usize + (ox as usize);
                let own = snap.owner[u_old];
                if own != NONE_U32 {
                    mark_peel(own, &mut peel, &mut worklist);
                }
            }
        }
    }

    for (oy, &is_dirty_y) in tables.old_y_seam_dirty.iter().enumerate() {
        if !is_dirty_y {
            continue;
        }
        let row_base = oy * old_w_usize;
        for ox in 0..old_w_usize {
            let own = snap.owner[row_base + ox];
            if own != NONE_U32 {
                mark_peel(own, &mut peel, &mut worklist);
            }
        }
    }
    for (ox, &is_dirty_x) in tables.old_x_seam_dirty.iter().enumerate() {
        if !is_dirty_x {
            continue;
        }
        for oy in 0..old_h_usize {
            let own = snap.owner[oy * old_w_usize + ox];
            if own != NONE_U32 {
                mark_peel(own, &mut peel, &mut worklist);
            }
        }
    }

    for r in 0..old_n_reg {
        let leaf = snap.leaf_node[r];
        if leaf == NONE_U32 || snap.state[r] == STATE_DEAD || peel[r] != 0 {
            continue;
        }
        let ox = (leaf % old_w) as usize;
        let oy = (leaf / old_w) as usize;
        if tables.old_x_seam_dirty[ox] || tables.old_y_seam_dirty[oy] {
            mark_peel(r as u32, &mut peel, &mut worklist);
            continue;
        }
        let gx = tables.old_x_to_new_x[ox] as usize;
        let gy = tables.old_y_to_new_y[oy] as usize;
        if new_defect_mask[gy * new_w_usize + gx] == 0 {
            mark_peel(r as u32, &mut peel, &mut worklist);
        }
    }

    for &d_new in new_defects {
        let gx = (d_new.0 % new_w) as usize;
        let gy = (d_new.0 / new_w) as usize;
        let ox = tables.new_x_to_old_x[gx];
        let oy = tables.new_y_to_old_y[gy];
        if ox != NONE_U32 && oy != NONE_U32 {
            let u_old = (oy as usize) * old_w_usize + (ox as usize);
            if snap.defect_region[u_old] == NONE_U32 {
                let own = snap.owner[u_old];
                if own != NONE_U32 {
                    mark_peel(own, &mut peel, &mut worklist);
                }
            }
        }
    }

    if !UNIT_WEIGHT {
        let old_is_torus = warm_state.topology.is_torus();
        if let Some(old_ew) = snap.edge_weights.as_ref() {
            for gy in 0..new_h_usize {
                let oy = tables.new_y_to_old_y[gy];
                if oy == NONE_U32 || tables.old_y_seam_dirty[oy as usize] {
                    continue;
                }
                let old_row = (oy as usize) * old_w_usize;
                let new_row = gy * new_w_usize;
                for gx in 0..new_w_usize {
                    let ox = tables.new_x_to_old_x[gx];
                    if ox == NONE_U32 || tables.old_x_seam_dirty[ox as usize] {
                        continue;
                    }
                    let u_old = old_row + (ox as usize);
                    let own = snap.owner[u_old];
                    if own == NONE_U32 || peel[own as usize] != 0 {
                        continue;
                    }
                    let v_new = (new_row + gx) as u32;
                    let u_old_u32 = u_old as u32;
                    for dir in 0..4u8 {
                        if grid.neighbor_dir::<IS_TORUS>(v_new, dir).is_some() {
                            let w_new =
                                grid.dir_weight_2x::<IS_TORUS, false>(v_new, dir, new_edge_weights);
                            let w_old =
                                old_dir_weight_2x(old_is_torus, old_w, old_h, u_old_u32, dir, old_ew);
                            if w_new != w_old {
                                mark_peel(own, &mut peel, &mut worklist);
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            peel.fill(1);
            worklist.clear();
        }
    }

    drain_peel_worklist(snap, &partner, &mut peel, &mut worklist);

    let mut pre_retained_defects = 0u32;
    for (r, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[r] != STATE_DEAD && snap.leaf_node[r] != NONE_U32 && is_peeled == 0 {
            pre_retained_defects += 1;
        }
    }
    let pre_released_defects = (new_defects.len() as u32) - pre_retained_defects;
    let (tx, ty) = choose_warm_tile_grid(new_w, new_h, pre_released_defects, config);

    let arena = if tx * ty > 1 {
        let x_cuts = build_warm_axis_cuts(new_w, tx, &tables.new_x_to_old_x);
        let y_cuts = build_warm_axis_cuts(new_h, ty, &tables.new_y_to_old_y);
        let actual_tx = x_cuts.len() - 1;
        let actual_ty = y_cuts.len() - 1;

        enforce_warm_tile_cuts::<IS_TORUS, UNIT_WEIGHT>(
            grid,
            new_edge_weights,
            snap,
            &tables,
            &partner,
            &x_cuts,
            &y_cuts,
            &mut peel,
            &mut worklist,
        );

        let (retained_pairs, dissolved_pairs, retained_defects) =
            count_peel_stats(snap, &peel);
        let released_defects = (new_defects.len() as u32) - retained_defects;

        let kept_any = snap
            .state
            .iter()
            .zip(peel.iter())
            .any(|(&st, &pl)| st != STATE_DEAD && pl == 0);

        if !kept_any {
            let (mut sol, cert, snap_opt) = solve_parallel_inner(
                grid,
                weight_mode,
                config,
                new_defects,
                new_edge_weights,
                build_certificate,
                true,
                None,
            )?;
            sol.stats.warm_start_unmatched_paths = dissolved_pairs;
            sol.stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
            let fresh_snap = snap_opt.ok_or(WarpError::CertificateInvalid)?;
            let next_warm = build_warm_state_from_snapshot(
                grid.topology(),
                weight_mode,
                new_defects,
                &sol,
                fresh_snap,
                Some(new_placement),
                0,
                dissolved_pairs,
                0,
                released_defects,
            );
            return Ok((sol, next_warm, cert));
        }

        let root_arena = solve_warm_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            new_edge_weights,
            snap,
            &tables,
            &peel,
            new_defects,
            &x_cuts,
            &y_cuts,
            actual_tx,
            actual_ty,
        )?;
        (
            root_arena,
            retained_pairs,
            dissolved_pairs,
            retained_defects,
            released_defects,
        )
    } else {
        let (retained_pairs, dissolved_pairs, retained_defects) =
            count_peel_stats(snap, &peel);
        let released_defects = (new_defects.len() as u32) - retained_defects;

        let mut old_to_new_reg = vec![NONE_U32; old_n_reg];
        let mut kept_reg_count = 0u32;
        for (r, slot) in old_to_new_reg.iter_mut().enumerate().take(old_n_reg) {
            if snap.state[r] != STATE_DEAD && peel[r] == 0 {
                *slot = kept_reg_count;
                kept_reg_count += 1;
            }
        }

        if kept_reg_count == 0 {
            let (mut sol, cert, snap_opt) = solve_parallel_inner(
                grid,
                weight_mode,
                config,
                new_defects,
                new_edge_weights,
                build_certificate,
                true,
                None,
            )?;
            sol.stats.warm_start_unmatched_paths = dissolved_pairs;
            sol.stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;
            let fresh_snap = snap_opt.ok_or(WarpError::CertificateInvalid)?;
            let next_warm = build_warm_state_from_snapshot(
                grid.topology(),
                weight_mode,
                new_defects,
                &sol,
                fresh_snap,
                Some(new_placement),
                0,
                dissolved_pairs,
                0,
                released_defects,
            );
            return Ok((sol, next_warm, cert));
        }

        let single_arena = solve_warm_single_tile::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            new_edge_weights,
            snap,
            &tables,
            &peel,
            &old_to_new_reg,
            kept_reg_count,
            new_defects,
            released_defects,
        )?;
        (
            single_arena,
            retained_pairs,
            dissolved_pairs,
            retained_defects,
            released_defects,
        )
    };

    let (arena, retained_pairs, dissolved_pairs, retained_defects, released_defects) = arena;

    let (pairs, total_weight, homology_winding) =
        extract_matching_tiled::<IS_TORUS, UNIT_WEIGHT>(grid, &arena);
    let dual_objective_2x = compute_dual_objective_2x_tiled(&arena);
    let mut stats = arena.stats;
    stats.num_nodes = n_new;
    stats.num_defects = new_defects.len() as u32;
    stats.warm_start_unmatched_paths = dissolved_pairs;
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
            &arena,
            n_new_usize,
            total_weight,
            dual_objective_2x,
        ))
    } else {
        None
    };

    let next_snap = WarmArenaSnapshot::from_tile_arena(
        arena,
        if UNIT_WEIGHT { None } else { new_edge_weights },
    );
    let next_warm = build_warm_state_from_snapshot(
        grid.topology(),
        weight_mode,
        new_defects,
        &sol,
        next_snap,
        Some(new_placement),
        retained_pairs,
        dissolved_pairs,
        retained_defects,
        released_defects,
    );

    Ok((sol, next_warm, cert))
}

fn count_peel_stats(snap: &WarmArenaSnapshot, peel: &[u8]) -> (u32, u32, u32) {
    let old_n_reg = snap.state.len();
    let mut retained_pairs = 0u32;
    let mut dissolved_pairs = 0u32;
    let mut retained_defects = 0u32;
    for r in 0..old_n_reg {
        if snap.state[r] == STATE_DEAD {
            continue;
        }
        if snap.leaf_node[r] != NONE_U32 {
            if peel[r] == 0 {
                retained_defects += 1;
            }
        } else {
            let (s, l) = snap.blossom_span[r];
            let so = s as usize;
            let lo = l as usize;
            let mut i = 1usize;
            while i + 1 < lo {
                let c1 = snap.blossom_children_pool[so + i];
                if peel[c1 as usize] == 0 {
                    retained_pairs += 1;
                } else {
                    dissolved_pairs += 1;
                }
                i += 2;
            }
        }
        if snap.parent_blossom[r] == NONE_U32 {
            let m = snap.match_region[r];
            if m == BOUNDARY_SENTINEL || (m != NONE_U32 && (r as u32) < m) {
                if peel[r] == 0 {
                    retained_pairs += 1;
                } else {
                    dissolved_pairs += 1;
                }
            }
        }
    }
    (retained_pairs, dissolved_pairs, retained_defects)
}

#[allow(clippy::too_many_arguments)]
fn enforce_warm_tile_cuts<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    new_edge_weights: Option<&GridEdgeWeights>,
    snap: &WarmArenaSnapshot,
    tables: &AxisTables,
    partner: &[u32],
    x_cuts: &[u32],
    y_cuts: &[u32],
    peel: &mut [u8],
    worklist: &mut Vec<u32>,
) {
    let new_w = grid.width();
    let new_h = grid.height();
    let old_w_usize = snap.width as usize;
    let tx = x_cuts.len() - 1;
    let ty = y_cuts.len() - 1;
    let full_rect = TileRect {
        x0: 0,
        x1: new_w,
        y0: 0,
        y1: new_h,
    };

    let mut cut_edges: Vec<(u32, u8, u32, u8)> = Vec::new();
    for &xc in &x_cuts[1..tx] {
        for gy in 0..new_h {
            let va = gy * new_w + (xc - 1);
            let vb = gy * new_w + xc;
            cut_edges.push((va, DIR_RIGHT, vb, DIR_LEFT));
        }
    }
    if IS_TORUS && tx > 1 {
        for gy in 0..new_h {
            let va = gy * new_w + (new_w - 1);
            let vb = gy * new_w;
            cut_edges.push((va, DIR_RIGHT, vb, DIR_LEFT));
        }
    }
    for &yc in &y_cuts[1..ty] {
        for gx in 0..new_w {
            let va = (yc - 1) * new_w + gx;
            let vb = yc * new_w + gx;
            cut_edges.push((va, DIR_DOWN, vb, DIR_UP));
        }
    }
    if IS_TORUS && ty > 1 {
        for gx in 0..new_w {
            let va = (new_h - 1) * new_w + gx;
            let vb = gx;
            cut_edges.push((va, DIR_DOWN, vb, DIR_UP));
        }
    }

    loop {
        let (kept_top, kept_uf_offset) =
            compress_kept_uf_forest(&snap.parent_blossom, &snap.state, peel, &snap.radius_offset);

        let mut added = false;
        for &(va, dira, vb, dirb) in &cut_edges {
            let gxa = (va % new_w) as usize;
            let gya = (va / new_w) as usize;
            let oxa = tables.new_x_to_old_x[gxa];
            let oya = tables.new_y_to_old_y[gya];
            let ua_opt = if oxa != NONE_U32 && oya != NONE_U32 {
                Some((oya as usize) * old_w_usize + (oxa as usize))
            } else {
                None
            };

            let gxb = (vb % new_w) as usize;
            let gyb = (vb / new_w) as usize;
            let oxb = tables.new_x_to_old_x[gxb];
            let oyb = tables.new_y_to_old_y[gyb];
            let ub_opt = if oxb != NONE_U32 && oyb != NONE_U32 {
                Some((oyb as usize) * old_w_usize + (oxb as usize))
            } else {
                None
            };

            let own_a = ua_opt
                .map(|u| snap.owner[u])
                .filter(|&o| o != NONE_U32 && peel[o as usize] == 0);
            let own_b = ub_opt
                .map(|u| snap.owner[u])
                .filter(|&o| o != NONE_U32 && peel[o as usize] == 0);

            if let (Some(ua), Some(oa)) = (ua_opt, own_a) {
                let ta = kept_top[oa as usize];
                let ex_a = snap.frozen_excess[ua]
                    + kept_uf_offset[oa as usize]
                    + snap.radius_offset[ta as usize];
                let cap_a =
                    seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(grid, full_rect, va, dira, new_edge_weights);
                if ex_a > cap_a {
                    mark_peel(oa, peel, worklist);
                    added = true;
                }
            }
            if let (Some(ub), Some(ob)) = (ub_opt, own_b) {
                let tb = kept_top[ob as usize];
                let ex_b = snap.frozen_excess[ub]
                    + kept_uf_offset[ob as usize]
                    + snap.radius_offset[tb as usize];
                let cap_b =
                    seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(grid, full_rect, vb, dirb, new_edge_weights);
                if ex_b > cap_b {
                    mark_peel(ob, peel, worklist);
                    added = true;
                }
            }
            if let (Some(oa), Some(ob)) = (own_a, own_b) {
                if peel[oa as usize] == 0 && peel[ob as usize] == 0 {
                    let ta = kept_top[oa as usize];
                    let tb = kept_top[ob as usize];
                    if ta == tb || partner[ta as usize] == tb {
                        mark_peel(oa, peel, worklist);
                        mark_peel(ob, peel, worklist);
                        added = true;
                    }
                }
            }
        }

        if !added {
            break;
        }
        drain_peel_worklist(snap, partner, peel, worklist);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_tiled<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    new_edge_weights: Option<&GridEdgeWeights>,
    snap: &WarmArenaSnapshot,
    tables: &AxisTables,
    peel: &[u8],
    new_defects: &[NodeId],
    x_cuts: &[u32],
    y_cuts: &[u32],
    tx: usize,
    ty: usize,
) -> Result<TileArena, WarpError> {
    let old_n_reg = snap.state.len();
    let old_w = snap.width;
    let new_w = grid.width();
    let num_tiles = tx * ty;

    let (kept_top, _) =
        compress_kept_uf_forest(&snap.parent_blossom, &snap.state, peel, &snap.radius_offset);

    let mut tile_of_top = vec![NONE_U32; old_n_reg];
    for (r, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[r] == STATE_DEAD || is_peeled != 0 {
            continue;
        }
        let leaf = snap.leaf_node[r];
        if leaf != NONE_U32 {
            let ox = (leaf % old_w) as usize;
            let oy = (leaf / old_w) as usize;
            let gx = tables.old_x_to_new_x[ox];
            let gy = tables.old_y_to_new_y[oy];
            let ix = find_cut_bucket(gx, x_cuts);
            let iy = find_cut_bucket(gy, y_cuts);
            let tid = (iy * tx + ix) as u32;
            tile_of_top[kept_top[r] as usize] = tid;
        }
    }

    let mut old_to_local_reg = vec![NONE_U32; old_n_reg];
    let mut tile_kept_regs: Vec<Vec<u32>> = (0..num_tiles).map(|_| Vec::new()).collect();
    for (r, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[r] == STATE_DEAD || is_peeled != 0 {
            continue;
        }
        let top = kept_top[r] as usize;
        let tid = tile_of_top[top] as usize;
        let local_id = tile_kept_regs[tid].len() as u32;
        tile_kept_regs[tid].push(r as u32);
        old_to_local_reg[r] = local_id;
    }

    let mut tile_peeled_blossoms: Vec<Vec<(u32, u32, u32, u32)>> =
        (0..num_tiles).map(|_| Vec::new()).collect();
    for (old_b, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[old_b] == STATE_DEAD || snap.leaf_node[old_b] != NONE_U32 || is_peeled == 0 {
            continue;
        }
        let (s_old, l_old) = snap.blossom_span[old_b];
        let so = s_old as usize;
        let lo = l_old as usize;
        let mut i = 1usize;
        while i + 1 < lo {
            let c1 = snap.blossom_children_pool[so + i];
            let lc1 = old_to_local_reg[c1 as usize];
            if lc1 != NONE_U32 {
                let c2 = snap.blossom_children_pool[so + i + 1];
                let lc2 = old_to_local_reg[c2 as usize];
                let (u_leaf, v_leaf) = snap.blossom_edges_pool[so + i];
                let lu = old_to_local_reg[u_leaf as usize];
                let lv = old_to_local_reg[v_leaf as usize];
                let tid = tile_of_top[kept_top[c1 as usize] as usize] as usize;
                debug_assert_eq!(tid, tile_of_top[kept_top[c2 as usize] as usize] as usize);
                tile_peeled_blossoms[tid].push((lc1, lc2, lu, lv));
            }
            i += 2;
        }
    }

    let old_w_usize = snap.width as usize;
    let mut tile_released_defects: Vec<Vec<u32>> = (0..num_tiles).map(|_| Vec::new()).collect();
    for &d_new in new_defects {
        let gx = d_new.0 % new_w;
        let gy = d_new.0 / new_w;
        let ox = tables.new_x_to_old_x[gx as usize];
        let oy = tables.new_y_to_old_y[gy as usize];
        let kept = if ox != NONE_U32 && oy != NONE_U32 {
            let dr = snap.defect_region[(oy as usize) * old_w_usize + (ox as usize)];
            dr != NONE_U32 && old_to_local_reg[dr as usize] != NONE_U32
        } else {
            false
        };
        if !kept {
            let ix = find_cut_bucket(gx, x_cuts);
            let iy = find_cut_bucket(gy, y_cuts);
            let tw = x_cuts[ix + 1] - x_cuts[ix];
            let local_node = (gy - y_cuts[iy]) * tw + (gx - x_cuts[ix]);
            tile_released_defects[iy * tx + ix].push(local_node);
        }
    }

    solve_warm_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        config,
        new_edge_weights,
        snap,
        tables,
        peel,
        &old_to_local_reg,
        &tile_kept_regs,
        &tile_peeled_blossoms,
        &tile_released_defects,
        x_cuts,
        y_cuts,
        tx,
        0,
        tx,
        0,
        ty,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_subtree<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    new_edge_weights: Option<&GridEdgeWeights>,
    snap: &WarmArenaSnapshot,
    tables: &AxisTables,
    peel: &[u8],
    old_to_local_reg: &[u32],
    tile_kept_regs: &[Vec<u32>],
    tile_promoted_pairs: &[Vec<(u32, u32, u32, u32)>],
    tile_released_defects: &[Vec<u32>],
    x_cuts: &[u32],
    y_cuts: &[u32],
    tx_total: usize,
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
        let tid = iy0 * tx_total + ix0;
        return solve_warm_leaf_tile::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            new_edge_weights,
            snap,
            tables,
            peel,
            old_to_local_reg,
            &tile_kept_regs[tid],
            &tile_promoted_pairs[tid],
            &tile_released_defects[tid],
            rect,
        );
    }

    let rect_w = x_cuts[ix1] - x_cuts[ix0];
    let rect_h = y_cuts[iy1] - y_cuts[iy0];
    let split_y = ny > 1 && (nx == 1 || rect_h >= rect_w);

    let mut merged = if split_y {
        let im = iy0 + ny / 2;
        let (top_res, bot_res) = rayon::join(
            || {
                solve_warm_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    new_edge_weights,
                    snap,
                    tables,
                    peel,
                    old_to_local_reg,
                    tile_kept_regs,
                    tile_promoted_pairs,
                    tile_released_defects,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    ix0,
                    ix1,
                    iy0,
                    im,
                )
            },
            || {
                solve_warm_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    new_edge_weights,
                    snap,
                    tables,
                    peel,
                    old_to_local_reg,
                    tile_kept_regs,
                    tile_promoted_pairs,
                    tile_released_defects,
                    x_cuts,
                    y_cuts,
                    tx_total,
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
                solve_warm_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    new_edge_weights,
                    snap,
                    tables,
                    peel,
                    old_to_local_reg,
                    tile_kept_regs,
                    tile_promoted_pairs,
                    tile_released_defects,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    ix0,
                    im,
                    iy0,
                    iy1,
                )
            },
            || {
                solve_warm_subtree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    config,
                    new_edge_weights,
                    snap,
                    tables,
                    peel,
                    old_to_local_reg,
                    tile_kept_regs,
                    tile_promoted_pairs,
                    tile_released_defects,
                    x_cuts,
                    y_cuts,
                    tx_total,
                    im,
                    ix1,
                    iy0,
                    iy1,
                )
            },
        );
        merge_tiles_x(left_res?, right_res?)
    };

    resume_merged_arena::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        new_edge_weights,
        &mut merged,
    )?;

    Ok(merged)
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_leaf_tile<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    new_edge_weights: Option<&GridEdgeWeights>,
    snap: &WarmArenaSnapshot,
    tables: &AxisTables,
    peel: &[u8],
    old_to_local_reg: &[u32],
    kept_regs: &[u32],
    promoted_pairs: &[(u32, u32, u32, u32)],
    released_local_defects: &[u32],
    rect: TileRect,
) -> Result<TileArena, WarpError> {
    let old_w = snap.width;
    let old_w_usize = old_w as usize;
    let tw = rect.x1 - rect.x0;
    let th = rect.y1 - rect.y0;
    let tw_usize = tw as usize;
    let th_usize = th as usize;
    let kr = kept_regs.len();
    let est_cap = kr + released_local_defects.len() + 32;
    let mut arena = TileArena::new(rect, config.bucket_queue_radix, est_cap);

    arena.leaf_node.resize(kr, NONE_U32);
    arena.parent_blossom.resize(kr, NONE_U32);
    arena.uf_parent.resize(kr, NONE_U32);
    arena.uf_offset.resize(kr, 0);
    arena.state.resize(kr, STATE_FROZEN);
    arena.radius_offset.resize(kr, 0);
    arena.owned_head.resize(kr, NONE_U32);
    arena.match_region.resize(kr, NONE_U32);
    arena.match_my_leaf.resize(kr, NONE_U32);
    arena.match_peer_leaf.resize(kr, NONE_U32);
    arena.tree_id.resize(kr, NONE_U32);
    arena.tree_parent.resize(kr, NONE_U32);
    arena.parent_my_leaf.resize(kr, NONE_U32);
    arena.parent_peer_leaf.resize(kr, NONE_U32);
    arena.tree_next.resize(kr, NONE_U32);
    arena.in_tree_list.resize(kr, NONE_U32);
    arena.shrink_gen.resize(kr, 0);
    arena.lca_stamp.resize(kr, 0);
    arena.blossom_span.resize(kr, (0, 0));

    let mut kept_leaf_count = 0u32;
    for (local_i, &old_r_u32) in kept_regs.iter().enumerate() {
        let old_r = old_r_u32 as usize;
        let old_leaf = snap.leaf_node[old_r];
        if old_leaf != NONE_U32 {
            kept_leaf_count += 1;
            arena.leaf_node[local_i] = map_old_node_to_tile_local(
                old_leaf,
                old_w,
                rect,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            );
        }
        let old_p = snap.parent_blossom[old_r];
        arena.parent_blossom[local_i] = if old_p == NONE_U32 || peel[old_p as usize] != 0 {
            NONE_U32
        } else {
            old_to_local_reg[old_p as usize]
        };
        arena.radius_offset[local_i] = snap.radius_offset[old_r];
        let old_head = snap.owned_head[old_r];
        if old_head != NONE_U32 {
            arena.owned_head[local_i] = map_old_node_to_tile_local(
                old_head,
                old_w,
                rect,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            );
        }
        if old_p == NONE_U32 {
            arena.match_region[local_i] =
                remap_match_opt(snap.match_region[old_r], old_to_local_reg);
            arena.match_my_leaf[local_i] =
                remap_opt_reg(snap.match_my_leaf[old_r], old_to_local_reg);
            arena.match_peer_leaf[local_i] =
                remap_opt_reg(snap.match_peer_leaf[old_r], old_to_local_reg);
        }
        if old_leaf == NONE_U32 {
            let (s_old, l_old) = snap.blossom_span[old_r];
            let pool_start = arena.blossom_children_pool.len() as u32;
            let so = s_old as usize;
            let lo = l_old as usize;
            for i in 0..lo {
                let c = snap.blossom_children_pool[so + i];
                let (ea, eb) = snap.blossom_edges_pool[so + i];
                arena.blossom_children_pool.push(old_to_local_reg[c as usize]);
                arena.blossom_edges_pool.push((
                    old_to_local_reg[ea as usize],
                    old_to_local_reg[eb as usize],
                ));
            }
            arena.blossom_span[local_i] = (pool_start, l_old);
        }
    }

    for &(lc1, lc2, lu, lv) in promoted_pairs {
        let i1 = lc1 as usize;
        let i2 = lc2 as usize;
        arena.match_region[i1] = lc2;
        arena.match_my_leaf[i1] = lu;
        arena.match_peer_leaf[i1] = lv;
        arena.match_region[i2] = lc1;
        arena.match_my_leaf[i2] = lv;
        arena.match_peer_leaf[i2] = lu;
    }

    let (uf_p, uf_o) = compress_uf_forest(
        &arena.parent_blossom[..kr],
        &arena.state[..kr],
        &arena.radius_offset[..kr],
    );
    arena.uf_parent[..kr].copy_from_slice(&uf_p);
    arena.uf_offset[..kr].copy_from_slice(&uf_o);

    for ly in 0..th_usize {
        let gy = (rect.y0 as usize) + ly;
        let oy = tables.new_y_to_old_y[gy];
        if oy == NONE_U32 || tables.old_y_seam_dirty[oy as usize] {
            continue;
        }
        let old_row = (oy as usize) * old_w_usize;
        let local_row = ly * tw_usize;
        for lx in 0..tw_usize {
            let gx = (rect.x0 as usize) + lx;
            let ox = tables.new_x_to_old_x[gx];
            if ox == NONE_U32 {
                continue;
            }
            let u_old = old_row + (ox as usize);
            let old_own = snap.owner[u_old];
            if old_own == NONE_U32 {
                continue;
            }
            let local_own = old_to_local_reg[old_own as usize];
            if local_own == NONE_U32 {
                continue;
            }
            let v_local = local_row + lx;
            arena.owner[v_local] = local_own;
            arena.source_leaf[v_local] = old_to_local_reg[snap.source_leaf[u_old] as usize];
            arena.frozen_excess[v_local] = snap.frozen_excess[u_old];
            let old_vn = snap.vert_next[u_old];
            if old_vn != NONE_U32 {
                arena.vert_next[v_local] = map_old_node_to_tile_local(
                    old_vn,
                    old_w,
                    rect,
                    &tables.old_x_to_new_x,
                    &tables.old_y_to_new_y,
                );
            }
            let old_dr = snap.defect_region[u_old];
            if old_dr != NONE_U32 {
                arena.defect_region[v_local] = old_to_local_reg[old_dr as usize];
            }
        }
    }

    let released_start = arena.state.len() as u32;
    for &d_local in released_local_defects {
        let di = d_local as usize;
        debug_assert_eq!(arena.defect_region[di], NONE_U32);
        debug_assert_eq!(arena.owner[di], NONE_U32);
        let r = arena.push_region(d_local, STATE_PLUS, 0, d_local, NONE_U32);
        arena.defect_region[di] = r;
        arena.owner[di] = r;
        arena.source_leaf[di] = r;
        arena.vert_next[di] = NONE_U32;
        arena.frozen_excess[di] = 0;
    }
    let released_end = arena.state.len() as u32;
    arena.num_defects = kept_leaf_count + (released_end - released_start);

    if released_start == released_end {
        return Ok(arena);
    }

    if UNIT_WEIGHT && config.enable_dist1_prematch {
        arena.stats.dist1_prematched_pairs =
            prematch_released_dist1_tile_local(&mut arena, released_start, released_end);
    }

    let mut unmatched_trees = 0u32;
    for r in released_start..released_end {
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

    for r in released_start..released_end {
        if arena.state[r as usize] == STATE_PLUS {
            let u = arena.leaf_node[r as usize];
            schedule_outgoing_vertex_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                new_edge_weights,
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
        new_edge_weights,
        &mut arena,
        allow_wrap_x,
        allow_wrap_y,
        start_time,
        unmatched_trees,
    )?;

    Ok(arena)
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_single_tile<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    new_edge_weights: Option<&GridEdgeWeights>,
    snap: &WarmArenaSnapshot,
    tables: &AxisTables,
    peel: &[u8],
    old_to_new_reg: &[u32],
    kept_reg_count: u32,
    new_defects: &[NodeId],
    released_defects: u32,
) -> Result<TileArena, WarpError> {
    let old_w = snap.width;
    let old_w_usize = old_w as usize;
    let old_n_reg = snap.state.len();
    let new_w = grid.width();
    let new_h = grid.height();
    let new_w_usize = new_w as usize;
    let new_h_usize = new_h as usize;
    let n_new_usize = grid.num_nodes() as usize;

    let rect = TileRect {
        x0: 0,
        x1: new_w,
        y0: 0,
        y1: new_h,
    };
    let kr = kept_reg_count as usize;
    let est_reg_cap = kr + (released_defects as usize) + 64;
    let mut arena = TileArena::new(rect, config.bucket_queue_radix, est_reg_cap);

    arena.leaf_node.resize(kr, NONE_U32);
    arena.parent_blossom.resize(kr, NONE_U32);
    arena.uf_parent.resize(kr, NONE_U32);
    arena.uf_offset.resize(kr, 0);
    arena.state.resize(kr, STATE_FROZEN);
    arena.radius_offset.resize(kr, 0);
    arena.owned_head.resize(kr, NONE_U32);
    arena.match_region.resize(kr, NONE_U32);
    arena.match_my_leaf.resize(kr, NONE_U32);
    arena.match_peer_leaf.resize(kr, NONE_U32);
    arena.tree_id.resize(kr, NONE_U32);
    arena.tree_parent.resize(kr, NONE_U32);
    arena.parent_my_leaf.resize(kr, NONE_U32);
    arena.parent_peer_leaf.resize(kr, NONE_U32);
    arena.tree_next.resize(kr, NONE_U32);
    arena.in_tree_list.resize(kr, NONE_U32);
    arena.shrink_gen.resize(kr, 0);
    arena.lca_stamp.resize(kr, 0);
    arena.blossom_span.resize(kr, (0, 0));

    for old_r in 0..old_n_reg {
        let new_r = old_to_new_reg[old_r];
        if new_r == NONE_U32 {
            continue;
        }
        let nri = new_r as usize;
        let old_leaf = snap.leaf_node[old_r];
        arena.leaf_node[nri] = if old_leaf == NONE_U32 {
            NONE_U32
        } else {
            map_old_node_to_new(
                old_leaf,
                old_w,
                new_w,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            )
        };
        let old_p = snap.parent_blossom[old_r];
        arena.parent_blossom[nri] = if old_p == NONE_U32 || peel[old_p as usize] != 0 {
            NONE_U32
        } else {
            old_to_new_reg[old_p as usize]
        };
        arena.state[nri] = STATE_FROZEN;
        arena.radius_offset[nri] = snap.radius_offset[old_r];
        let old_head = snap.owned_head[old_r];
        arena.owned_head[nri] = if old_head == NONE_U32 {
            NONE_U32
        } else {
            map_old_node_to_new(
                old_head,
                old_w,
                new_w,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            )
        };
        if old_p == NONE_U32 {
            arena.match_region[nri] = remap_match_opt(snap.match_region[old_r], old_to_new_reg);
            arena.match_my_leaf[nri] = remap_opt_reg(snap.match_my_leaf[old_r], old_to_new_reg);
            arena.match_peer_leaf[nri] =
                remap_opt_reg(snap.match_peer_leaf[old_r], old_to_new_reg);
        }
        if old_leaf == NONE_U32 {
            let (s_old, l_old) = snap.blossom_span[old_r];
            let pool_start = arena.blossom_children_pool.len() as u32;
            let so = s_old as usize;
            let lo = l_old as usize;
            for i in 0..lo {
                let c = snap.blossom_children_pool[so + i];
                let (ea, eb) = snap.blossom_edges_pool[so + i];
                arena.blossom_children_pool.push(old_to_new_reg[c as usize]);
                arena
                    .blossom_edges_pool
                    .push((old_to_new_reg[ea as usize], old_to_new_reg[eb as usize]));
            }
            arena.blossom_span[nri] = (pool_start, l_old);
        }
    }

    for (old_b, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[old_b] == STATE_DEAD || snap.leaf_node[old_b] != NONE_U32 || is_peeled == 0 {
            continue;
        }
        let (s_old, l_old) = snap.blossom_span[old_b];
        let so = s_old as usize;
        let lo = l_old as usize;
        let mut i = 1usize;
        while i + 1 < lo {
            let c1 = snap.blossom_children_pool[so + i];
            let nc1 = old_to_new_reg[c1 as usize];
            if nc1 != NONE_U32 {
                let c2 = snap.blossom_children_pool[so + i + 1];
                let nc2 = old_to_new_reg[c2 as usize];
                debug_assert!(nc2 != NONE_U32);
                let (u_leaf, v_leaf) = snap.blossom_edges_pool[so + i];
                let nu = old_to_new_reg[u_leaf as usize];
                let nv = old_to_new_reg[v_leaf as usize];
                debug_assert!(nu != NONE_U32 && nv != NONE_U32);
                let i1 = nc1 as usize;
                let i2 = nc2 as usize;
                arena.match_region[i1] = nc2;
                arena.match_my_leaf[i1] = nu;
                arena.match_peer_leaf[i1] = nv;
                arena.match_region[i2] = nc1;
                arena.match_my_leaf[i2] = nv;
                arena.match_peer_leaf[i2] = nu;
            }
            i += 2;
        }
    }

    let (new_uf_parent, new_uf_offset) = compress_uf_forest(
        &arena.parent_blossom[..kr],
        &arena.state[..kr],
        &arena.radius_offset[..kr],
    );
    arena.uf_parent[..kr].copy_from_slice(&new_uf_parent);
    arena.uf_offset[..kr].copy_from_slice(&new_uf_offset);

    let use_par_copy = n_new_usize >= 65_536 && config.parallel_threads > 1;
    if use_par_copy {
        let old_x_to_new_x = &tables.old_x_to_new_x;
        let old_y_to_new_y = &tables.old_y_to_new_y;
        let new_x_to_old_x = &tables.new_x_to_old_x;
        let new_y_to_old_y = &tables.new_y_to_old_y;
        let old_y_seam_dirty = &tables.old_y_seam_dirty;

        arena
            .owner
            .par_chunks_mut(new_w_usize)
            .zip(arena.source_leaf.par_chunks_mut(new_w_usize))
            .zip(arena.vert_next.par_chunks_mut(new_w_usize))
            .zip(arena.frozen_excess.par_chunks_mut(new_w_usize))
            .zip(arena.defect_region.par_chunks_mut(new_w_usize))
            .enumerate()
            .for_each(
                |(gy, ((((own_row, src_row), next_row), ex_row), def_row))| {
                    let oy = new_y_to_old_y[gy];
                    if oy == NONE_U32 || old_y_seam_dirty[oy as usize] {
                        return;
                    }
                    let old_row = (oy as usize) * old_w_usize;
                    for gx in 0..new_w_usize {
                        let ox = new_x_to_old_x[gx];
                        if ox == NONE_U32 {
                            continue;
                        }
                        let u_old = old_row + (ox as usize);
                        let old_own = snap.owner[u_old];
                        if old_own == NONE_U32 {
                            continue;
                        }
                        let new_own = old_to_new_reg[old_own as usize];
                        if new_own == NONE_U32 {
                            continue;
                        }
                        own_row[gx] = new_own;
                        src_row[gx] = old_to_new_reg[snap.source_leaf[u_old] as usize];
                        ex_row[gx] = snap.frozen_excess[u_old];
                        let old_vn = snap.vert_next[u_old];
                        if old_vn != NONE_U32 {
                            next_row[gx] = map_old_node_to_new(
                                old_vn,
                                old_w,
                                new_w,
                                old_x_to_new_x,
                                old_y_to_new_y,
                            );
                        }
                        let old_dr = snap.defect_region[u_old];
                        if old_dr != NONE_U32 {
                            def_row[gx] = old_to_new_reg[old_dr as usize];
                        }
                    }
                },
            );
    } else {
        for gy in 0..new_h_usize {
            let oy = tables.new_y_to_old_y[gy];
            if oy == NONE_U32 || tables.old_y_seam_dirty[oy as usize] {
                continue;
            }
            let old_row = (oy as usize) * old_w_usize;
            let new_row = gy * new_w_usize;
            for gx in 0..new_w_usize {
                let ox = tables.new_x_to_old_x[gx];
                if ox == NONE_U32 {
                    continue;
                }
                let u_old = old_row + (ox as usize);
                let old_own = snap.owner[u_old];
                if old_own == NONE_U32 {
                    continue;
                }
                let new_own = old_to_new_reg[old_own as usize];
                if new_own == NONE_U32 {
                    continue;
                }
                let v_new = new_row + gx;
                arena.owner[v_new] = new_own;
                arena.source_leaf[v_new] = old_to_new_reg[snap.source_leaf[u_old] as usize];
                arena.frozen_excess[v_new] = snap.frozen_excess[u_old];
                let old_vn = snap.vert_next[u_old];
                if old_vn != NONE_U32 {
                    arena.vert_next[v_new] = map_old_node_to_new(
                        old_vn,
                        old_w,
                        new_w,
                        &tables.old_x_to_new_x,
                        &tables.old_y_to_new_y,
                    );
                }
                let old_dr = snap.defect_region[u_old];
                if old_dr != NONE_U32 {
                    arena.defect_region[v_new] = old_to_new_reg[old_dr as usize];
                }
            }
        }
    }

    let released_start = arena.state.len() as u32;
    for &d_new in new_defects {
        let di = d_new.0 as usize;
        if arena.defect_region[di] != NONE_U32 {
            continue;
        }
        debug_assert_eq!(arena.owner[di], NONE_U32);
        let r = arena.push_region(d_new.0, STATE_PLUS, 0, d_new.0, NONE_U32);
        arena.defect_region[di] = r;
        arena.owner[di] = r;
        arena.source_leaf[di] = r;
        arena.vert_next[di] = NONE_U32;
        arena.frozen_excess[di] = 0;
    }
    let released_end = arena.state.len() as u32;
    debug_assert_eq!(released_end - released_start, released_defects);
    arena.num_defects = new_defects.len() as u32;

    if released_start < released_end {
        if UNIT_WEIGHT && config.enable_dist1_prematch {
            arena.stats.dist1_prematched_pairs = prematch_released_dist1::<IS_TORUS>(
                grid,
                &mut arena,
                released_start,
                released_end,
            );
        }

        let mut unmatched_trees = 0u32;
        for r in released_start..released_end {
            if arena.match_region[r as usize] == NONE_U32 {
                let tid = arena.tree_root_region.len() as u32;
                arena.tree_root_region.push(r);
                arena.tree_head.push(NONE_U32);
                arena.tree_id[r as usize] = tid;
                arena.add_to_tree_list(tid, r);
                unmatched_trees += 1;
            }
        }

        if unmatched_trees > 0 {
            let allow_wrap_x = IS_TORUS;
            let allow_wrap_y = IS_TORUS;
            let start_time = 0i32;

            for r in released_start..released_end {
                if arena.state[r as usize] == STATE_PLUS {
                    let u = arena.leaf_node[r as usize];
                    schedule_outgoing_vertex_tiled::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                        grid,
                        new_edge_weights,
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
                new_edge_weights,
                &mut arena,
                allow_wrap_x,
                allow_wrap_y,
                start_time,
                unmatched_trees,
            )?;
        }
    }

    Ok(arena)
}

fn prematch_released_dist1_tile_local(
    arena: &mut TileArena,
    released_start: u32,
    released_end: u32,
) -> u32 {
    let n_rel = (released_end - released_start) as usize;
    let tw = arena.rect.x1 - arena.rect.x0;
    let th = arena.rect.y1 - arena.rect.y0;
    let mut eligible = vec![true; n_rel];

    for (idx, is_elig) in eligible.iter_mut().enumerate().take(n_rel) {
        let r = released_start + (idx as u32);
        let u = arena.leaf_node[r as usize];
        let lx = u % tw;
        let ly = u / tw;
        let nbrs = [
            if lx > 0 { Some(u - 1) } else { None },
            if lx + 1 < tw { Some(u + 1) } else { None },
            if ly > 0 { Some(u - tw) } else { None },
            if ly + 1 < th { Some(u + tw) } else { None },
        ];
        for w in nbrs.into_iter().flatten() {
            let own = arena.owner[w as usize];
            if own != NONE_U32 && own < released_start {
                let (_, ex_w) = arena.vertex_top_and_excess(w, 0);
                if ex_w > 1 {
                    *is_elig = false;
                    break;
                }
            }
        }
    }

    let mut paired = 0u32;

    for idx in 0..n_rel {
        if !eligible[idx] {
            continue;
        }
        let r = released_start + (idx as u32);
        if arena.match_region[r as usize] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r as usize];
        let lx = u % tw;
        let ly = u / tw;
        let nbrs = [
            if lx > 0 { Some(u - 1) } else { None },
            if lx + 1 < tw { Some(u + 1) } else { None },
            if ly > 0 { Some(u - tw) } else { None },
            if ly + 1 < th { Some(u + tw) } else { None },
        ];
        let mut deg = 0u32;
        let mut last_nbr_r = NONE_U32;
        for w in nbrs.into_iter().flatten() {
            let vr = arena.defect_region[w as usize];
            if vr >= released_start
                && vr != r
                && vr != NONE_U32
                && eligible[(vr - released_start) as usize]
                && arena.match_region[vr as usize] == NONE_U32
            {
                deg += 1;
                last_nbr_r = vr;
            }
        }
        if deg == 1 && last_nbr_r != NONE_U32 {
            pair_dist1_tiled(arena, r, last_nbr_r);
            paired += 1;
        }
    }

    for idx in 0..n_rel {
        if !eligible[idx] {
            continue;
        }
        let r = released_start + (idx as u32);
        if arena.match_region[r as usize] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r as usize];
        let lx = u % tw;
        let ly = u / tw;
        let nbrs = [
            if lx > 0 { Some(u - 1) } else { None },
            if lx + 1 < tw { Some(u + 1) } else { None },
            if ly > 0 { Some(u - tw) } else { None },
            if ly + 1 < th { Some(u + tw) } else { None },
        ];
        for w in nbrs.into_iter().flatten() {
            let vr = arena.defect_region[w as usize];
            if vr >= released_start
                && vr != r
                && vr != NONE_U32
                && eligible[(vr - released_start) as usize]
                && arena.match_region[vr as usize] == NONE_U32
            {
                pair_dist1_tiled(arena, r, vr);
                paired += 1;
                break;
            }
        }
    }

    paired
}

fn prematch_released_dist1<const IS_TORUS: bool>(
    grid: &ImplicitGrid,
    arena: &mut TileArena,
    released_start: u32,
    released_end: u32,
) -> u32 {
    let n_rel = (released_end - released_start) as usize;
    let mut eligible = vec![true; n_rel];

    for (idx, is_elig) in eligible.iter_mut().enumerate().take(n_rel) {
        let r = released_start + (idx as u32);
        let u = arena.leaf_node[r as usize];
        for dir in 0..4u8 {
            if let Some(w) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                let own = arena.owner[w as usize];
                if own != NONE_U32 && own < released_start {
                    let (_, ex_w) = arena.vertex_top_and_excess(w, 0);
                    if ex_w > 1 {
                        *is_elig = false;
                        break;
                    }
                }
            }
        }
    }

    let mut paired = 0u32;

    for idx in 0..n_rel {
        if !eligible[idx] {
            continue;
        }
        let r = released_start + (idx as u32);
        if arena.match_region[r as usize] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r as usize];
        let mut deg = 0u32;
        let mut last_nbr_r = NONE_U32;
        for dir in 0..4u8 {
            if let Some(w) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                let vr = arena.defect_region[w as usize];
                if vr >= released_start
                    && vr != r
                    && vr != NONE_U32
                    && eligible[(vr - released_start) as usize]
                    && arena.match_region[vr as usize] == NONE_U32
                {
                    deg += 1;
                    last_nbr_r = vr;
                }
            }
        }
        if deg == 1 && last_nbr_r != NONE_U32 {
            pair_dist1_tiled(arena, r, last_nbr_r);
            paired += 1;
        }
    }

    for idx in 0..n_rel {
        if !eligible[idx] {
            continue;
        }
        let r = released_start + (idx as u32);
        if arena.match_region[r as usize] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r as usize];
        for dir in 0..4u8 {
            if let Some(w) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                let vr = arena.defect_region[w as usize];
                if vr >= released_start
                    && vr != r
                    && vr != NONE_U32
                    && eligible[(vr - released_start) as usize]
                    && arena.match_region[vr as usize] == NONE_U32
                {
                    pair_dist1_tiled(arena, r, vr);
                    paired += 1;
                    break;
                }
            }
        }
    }

    paired
}

fn count_total_pairs_in_snapshot(snap: &WarmArenaSnapshot) -> u32 {
    let mut total = 0u32;
    for r in 0..snap.state.len() {
        if snap.state[r] == STATE_DEAD {
            continue;
        }
        if snap.leaf_node[r] == NONE_U32 {
            let (_, len) = snap.blossom_span[r];
            total += len / 2;
        }
        if snap.parent_blossom[r] == NONE_U32 {
            let m = snap.match_region[r];
            if m == BOUNDARY_SENTINEL || (m != NONE_U32 && (r as u32) < m) {
                total += 1;
            }
        }
    }
    total
}
