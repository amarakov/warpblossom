use crate::arena::{
    SolverArena, BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN, STATE_PLUS,
};
use crate::grid::{ImplicitGrid, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP};
use crate::parallel_blossom::{
    build_coord_to_tile_lut, build_dual_certificate_tiled, compute_dual_objective_2x_tiled,
    encode_opt_region, extract_matching_tiled, merge_shared_tiles_mode, pair_dist1_tiled,
    resume_merged_arena_with_backing, run_blossom_loop, run_blossom_loop_with_backing,
    schedule_outgoing_vertex_tiled, schedule_outgoing_vertex_with_backing, seam_cap_2x,
    solve_parallel_inner, CompactBlossomMeta, GlobalNodeArena, GlobalNodeRaw, NodeBacking,
    ParallelExecutor, SharedGlobalBacking, TileArena, TileRect, BLOSSOM_TAG, SINGLETON_TREE_TAG,
};
use crate::traits::DualGridMetric;
use crate::types::{
    BlossomDualEntry, BlossomId, BoundaryMode, DualCertificate, GridEdgeWeights, MatchingSolution,
    NodeId, SeamAxis, SeamShift, SolveStats, SolverConfig, Topology, WarmState, WarpError,
    WeightMode, WindowPlacement,
};
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Debug)]
pub(crate) struct WarmArenaSnapshot {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) num_defects: u32,
    pub(crate) total_pairs: u32,
    pub(crate) owner: Vec<u32>,
    pub(crate) source_leaf: Vec<u32>,
    pub(crate) vert_next: Vec<u32>,
    pub(crate) frozen_excess: Vec<i32>,
    pub(crate) leaf_node: Vec<u32>,
    pub(crate) parent_blossom: Vec<u32>,
    pub(crate) state: Vec<u8>,
    pub(crate) radius_offset: Vec<i32>,
    pub(crate) owned_head: Vec<u32>,
    pub(crate) match_region: Vec<u32>,
    pub(crate) compact_blossom_meta: Vec<CompactBlossomMeta>,
    pub(crate) blossom_children_pool: Vec<u32>,
    pub(crate) blossom_edges_pool: Vec<(u32, u32)>,
    pub(crate) edge_weights: Option<GridEdgeWeights>,
}

fn compress_uf_forest_encoded_into(
    parent_blossom_enc: &[u32],
    state: &[u8],
    radius_offset: &[i32],
    uf_parent_enc: &mut [u32],
    uf_offset: &mut [i32],
) -> Result<(), WarpError> {
    let n = state.len();
    let mut done = vec![0u64; n.div_ceil(64)];
    let mut chain: Vec<u32> = Vec::new();

    for r in 0..n {
        if (done[r >> 6] & (1u64 << (r & 63))) != 0 || state[r] == STATE_DEAD {
            continue;
        }
        if parent_blossom_enc[r] == 0 {
            done[r >> 6] |= 1u64 << (r & 63);
            continue;
        }
        chain.clear();
        let mut cur = r;
        while (done[cur >> 6] & (1u64 << (cur & 63))) == 0 && parent_blossom_enc[cur] != 0 {
            chain.push(cur as u32);
            cur = (parent_blossom_enc[cur] - 1) as usize;
        }
        let (top_enc, mut acc) = if parent_blossom_enc[cur] == 0 {
            done[cur >> 6] |= 1u64 << (cur & 63);
            ((cur as u32) + 1, 0i32)
        } else {
            let t_enc = if uf_parent_enc[cur] == 0 {
                (cur as u32) + 1
            } else {
                uf_parent_enc[cur]
            };
            (t_enc, uf_offset[cur])
        };
        while let Some(node) = chain.pop() {
            let ni = node as usize;
            acc = acc
                .checked_add(radius_offset[ni])
                .ok_or(WarpError::WeightOverflow)?;
            uf_parent_enc[ni] = top_enc;
            if uf_offset[ni] != acc {
                uf_offset[ni] = acc;
            }
            done[ni >> 6] |= 1u64 << (ni & 63);
        }
    }
    Ok(())
}

fn compute_uf_offsets(
    parent_blossom: &[u32],
    state: &[u8],
    radius_offset: &[i32],
) -> Vec<i64> {
    let n = state.len();
    let mut uf_offset = vec![0i64; n];
    let mut done = vec![0u64; n.div_ceil(64)];
    let mut chain: Vec<u32> = Vec::new();

    for r in 0..n {
        if (done[r >> 6] & (1u64 << (r & 63))) != 0 || state[r] == STATE_DEAD {
            continue;
        }
        chain.clear();
        let mut cur = r;
        while (done[cur >> 6] & (1u64 << (cur & 63))) == 0 && parent_blossom[cur] != NONE_U32 {
            chain.push(cur as u32);
            cur = parent_blossom[cur] as usize;
        }
        let mut acc = if parent_blossom[cur] == NONE_U32 {
            uf_offset[cur] = 0;
            done[cur >> 6] |= 1u64 << (cur & 63);
            0i64
        } else {
            uf_offset[cur]
        };
        while let Some(node) = chain.pop() {
            let ni = node as usize;
            acc += i64::from(radius_offset[ni]);
            uf_offset[ni] = acc;
            done[ni >> 6] |= 1u64 << (ni & 63);
        }
    }

    uf_offset
}

#[inline]
fn find_kept_top_and_total_radius_enc(
    parent_blossom_enc: &[u32],
    peel: &[u8],
    radius_offset: &[i32],
    r: u32,
) -> (u32, i64) {
    let mut cur = r;
    let mut total_radius = i64::from(radius_offset[cur as usize]);
    loop {
        let p_enc = parent_blossom_enc[cur as usize];
        if p_enc == 0 {
            return (cur, total_radius);
        }
        let p = p_enc - 1;
        if peel[p as usize] != 0 {
            return (cur, total_radius);
        }
        cur = p;
        total_radius += i64::from(radius_offset[cur as usize]);
    }
}

#[cfg(test)]
#[inline]
fn find_kept_top_and_total_radius(
    parent_blossom: &[u32],
    peel: &[u8],
    radius_offset: &[i32],
    r: u32,
) -> (u32, i64) {
    let mut cur = r;
    let mut total_radius = i64::from(radius_offset[cur as usize]);
    loop {
        let p = parent_blossom[cur as usize];
        if p == NONE_U32 || peel[p as usize] != 0 {
            return (cur, total_radius);
        }
        cur = p;
        total_radius += i64::from(radius_offset[cur as usize]);
    }
}

impl WarmArenaSnapshot {
    #[inline]
    fn is_blossom(&self, r: usize) -> bool {
        let tag = self.leaf_node[r];
        tag != NONE_U32 && (tag & BLOSSOM_TAG) != 0
    }

    #[inline]
    fn is_leaf(&self, r: usize) -> bool {
        (self.leaf_node[r] & BLOSSOM_TAG) == 0
    }

    #[inline]
    fn blossom_span_of(&self, r: usize) -> (u32, u32) {
        let tag = self.leaf_node[r];
        debug_assert!((tag & BLOSSOM_TAG) != 0 && tag != NONE_U32);
        let meta = self.compact_blossom_meta[(tag & !BLOSSOM_TAG) as usize];
        (meta.start, meta.len)
    }

    #[inline]
    fn match_my_leaf_of(&self, r: u32) -> u32 {
        let tag = self.leaf_node[r as usize];
        if (tag & BLOSSOM_TAG) == 0 {
            r
        } else {
            debug_assert!(tag != NONE_U32);
            self.compact_blossom_meta[(tag & !BLOSSOM_TAG) as usize].match_my_leaf
        }
    }

    #[inline]
    fn defect_region_at(&self, v: u32) -> u32 {
        let own = self.owner[v as usize];
        if own != NONE_U32 && self.leaf_node[own as usize] == v {
            own
        } else {
            NONE_U32
        }
    }

    #[inline]
    pub(crate) fn parent_blossom_of(&self, r: usize) -> u32 {
        let enc = self.parent_blossom[r];
        if enc == 0 {
            NONE_U32
        } else {
            enc - 1
        }
    }

    pub(crate) fn empty(
        width: u32,
        height: u32,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Self {
        Self {
            width,
            height,
            num_defects: 0,
            total_pairs: 0,
            owner: Vec::new(),
            source_leaf: Vec::new(),
            vert_next: Vec::new(),
            frozen_excess: Vec::new(),
            leaf_node: Vec::new(),
            parent_blossom: Vec::new(),
            state: Vec::new(),
            radius_offset: Vec::new(),
            owned_head: Vec::new(),
            match_region: Vec::new(),
            compact_blossom_meta: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            edge_weights: edge_weights.cloned(),
        }
    }

    pub(crate) fn from_tile_arena(
        arena: TileArena,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Self {
        let n_reg = arena.state.len();
        let mut parent_blossom = arena.parent_blossom;
        parent_blossom.truncate(n_reg);
        let has_blossoms = arena.live_blossoms > 0 || !arena.compact_blossom_meta.is_empty();
        let total_pairs = count_total_pairs_fields(
            &arena.state,
            &arena.leaf_node,
            &parent_blossom,
            &arena.match_region,
            &arena.compact_blossom_meta,
            has_blossoms,
        );
        Self {
            width: arena.rect.x1 - arena.rect.x0,
            height: arena.rect.y1 - arena.rect.y0,
            num_defects: arena.num_defects,
            total_pairs,
            owner: arena.owner,
            source_leaf: arena.source_leaf,
            vert_next: arena.vert_next,
            frozen_excess: arena.frozen_excess,
            leaf_node: arena.leaf_node,
            parent_blossom,
            state: arena.state,
            radius_offset: arena.radius_offset,
            owned_head: arena.owned_head,
            match_region: arena.match_region,
            compact_blossom_meta: arena.compact_blossom_meta,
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
    ) -> Result<Self, WarpError> {
        let n_nodes = arena.num_nodes;
        let has_blossoms = arena.state.len() > (arena.num_defects as usize);
        let frozen_excess = if !has_blossoms {
            debug_assert!(arena.parent_blossom.iter().all(|&p| p == NONE_U32));
            let mut fe = vec![0i32; n_nodes];
            for (v, slot) in fe.iter_mut().enumerate().take(n_nodes) {
                if arena.owner[v] != NONE_U32 {
                    *slot = arena.frozen_excess[v];
                }
            }
            fe
        } else {
            let uf_offset =
                compute_uf_offsets(&arena.parent_blossom, &arena.state, &arena.radius_offset);
            let mut fe = vec![0i32; n_nodes];
            for (v, slot) in fe.iter_mut().enumerate().take(n_nodes) {
                let own = arena.owner[v];
                if own != NONE_U32 {
                    let diff = i64::from(arena.frozen_excess[v]) - uf_offset[own as usize];
                    *slot = i32::try_from(diff).map_err(|_| WarpError::WeightOverflow)?;
                }
            }
            drop(uf_offset);
            fe
        };
        let n_reg = arena.state.len();
        let mut leaf_node = Vec::with_capacity(n_reg);
        let mut compact_blossom_meta = Vec::new();
        for r in 0..n_reg {
            let ln = arena.leaf_node[r];
            if arena.state[r] == STATE_DEAD {
                leaf_node.push(NONE_U32);
            } else if ln == NONE_U32 {
                let (start, len) = arena.blossom_span[r];
                let meta_idx = compact_blossom_meta.len() as u32;
                compact_blossom_meta.push(CompactBlossomMeta {
                    start,
                    len,
                    match_my_leaf: arena.match_my_leaf[r],
                });
                leaf_node.push(BLOSSOM_TAG | meta_idx);
            } else {
                leaf_node.push(ln);
            }
        }
        let mut parent_blossom = Vec::with_capacity(n_reg);
        for &p in &arena.parent_blossom {
            parent_blossom.push(encode_opt_region(p));
        }
        let total_pairs = count_total_pairs_fields(
            &arena.state,
            &leaf_node,
            &parent_blossom,
            &arena.match_region,
            &compact_blossom_meta,
            has_blossoms,
        );
        Ok(Self {
            width,
            height,
            num_defects: arena.num_defects,
            total_pairs,
            owner: arena.owner.clone(),
            source_leaf: arena.source_leaf.clone(),
            vert_next: arena.vert_next.clone(),
            frozen_excess,
            leaf_node,
            parent_blossom,
            state: arena.state.clone(),
            radius_offset: arena.radius_offset.clone(),
            owned_head: arena.owned_head.clone(),
            match_region: arena.match_region.clone(),
            compact_blossom_meta,
            blossom_children_pool: arena.blossom_children_pool.clone(),
            blossom_edges_pool: arena.blossom_edges_pool.clone(),
            edge_weights: edge_weights.cloned(),
        })
    }
}

fn collect_blossom_member_defects_snap(
    snap: &WarmArenaSnapshot,
    blossom: u32,
    stack: &mut Vec<u32>,
) -> Vec<NodeId> {
    let mut members = Vec::new();
    stack.clear();
    stack.push(blossom);
    while let Some(r) = stack.pop() {
        let ri = r as usize;
        if snap.is_leaf(ri) {
            members.push(NodeId(snap.leaf_node[ri]));
        } else {
            let (start, len) = snap.blossom_span_of(ri);
            let s = start as usize;
            let l = len as usize;
            for i in 0..l {
                stack.push(snap.blossom_children_pool[s + i]);
            }
        }
    }
    members
}

pub(crate) fn compute_node_duals_2x(snap: &WarmArenaSnapshot) -> Vec<i32> {
    let n_nodes = (snap.width as usize) * (snap.height as usize);
    let mut node_duals_2x = vec![0i32; n_nodes];
    for (r, &leaf) in snap.leaf_node.iter().enumerate() {
        if (leaf & BLOSSOM_TAG) == 0 && snap.state[r] != STATE_DEAD {
            node_duals_2x[leaf as usize] = snap.radius_offset[r];
        }
    }
    node_duals_2x
}

pub(crate) fn compute_mate_node(snap: &WarmArenaSnapshot) -> Vec<NodeId> {
    let n_nodes = (snap.width as usize) * (snap.height as usize);
    let mut mate_node = vec![NodeId::NONE; n_nodes];
    let n_regions = snap.state.len();
    let mut unpack_stack: Vec<u32> = Vec::new();

    for r in 0..n_regions {
        if snap.parent_blossom[r] != 0 || snap.state[r] == STATE_DEAD {
            continue;
        }
        let m = snap.match_region[r];
        if m == BOUNDARY_SENTINEL {
            unpack_stack.push(r as u32);
        } else if m != NONE_U32 && (r as u32) < m {
            let lu = snap.match_my_leaf_of(r as u32);
            let lv = snap.match_my_leaf_of(m);
            let u = NodeId(snap.leaf_node[lu as usize]);
            let v = NodeId(snap.leaf_node[lv as usize]);
            mate_node[u.index()] = v;
            mate_node[v.index()] = u;
            unpack_stack.push(r as u32);
            unpack_stack.push(m);
        }
    }

    while let Some(b) = unpack_stack.pop() {
        let bi = b as usize;
        if !snap.is_blossom(bi) || snap.state[bi] == STATE_DEAD {
            continue;
        }
        let (start, len) = snap.blossom_span_of(bi);
        let s = start as usize;
        let l = len as usize;
        if l == 0 {
            continue;
        }
        unpack_stack.push(snap.blossom_children_pool[s]);
        let mut i = 1usize;
        while i + 1 < l {
            let c1 = snap.blossom_children_pool[s + i];
            let c2 = snap.blossom_children_pool[s + i + 1];
            let (lu, lv) = snap.blossom_edges_pool[s + i];
            let u = NodeId(snap.leaf_node[lu as usize]);
            let v = NodeId(snap.leaf_node[lv as usize]);
            mate_node[u.index()] = v;
            mate_node[v.index()] = u;
            unpack_stack.push(c1);
            unpack_stack.push(c2);
            i += 2;
        }
    }

    mate_node
}

pub(crate) fn compute_blossom_duals(snap: &WarmArenaSnapshot) -> Vec<BlossomDualEntry> {
    let n_regions = snap.state.len();
    let mut blossom_duals = Vec::new();
    let mut stack = Vec::new();
    for r in 0..n_regions {
        if !snap.is_blossom(r) || snap.state[r] == STATE_DEAD || snap.radius_offset[r] <= 0 {
            continue;
        }
        let mut p = snap.parent_blossom_of(r);
        while p != NONE_U32
            && (snap.state[p as usize] == STATE_DEAD || snap.radius_offset[p as usize] <= 0)
        {
            p = snap.parent_blossom_of(p as usize);
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects_snap(snap, r as u32, &mut stack);
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(r as u32),
            z_2x: snap.radius_offset[r] as u32,
            parent: parent_id,
            member_nodes,
        });
    }
    blossom_duals
}

pub(crate) fn compute_defect_flags(snap: &WarmArenaSnapshot) -> Vec<u64> {
    let n_nodes = (snap.width as usize) * (snap.height as usize);
    let mut defect_flags = vec![0u64; n_nodes.div_ceil(64)];
    for (r, &leaf) in snap.leaf_node.iter().enumerate() {
        if (leaf & BLOSSOM_TAG) == 0 && snap.state[r] != STATE_DEAD {
            let idx = leaf as usize;
            defect_flags[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    defect_flags
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_warm_state_from_snapshot(
    topology: Topology,
    weight_mode: WeightMode,
    snap: WarmArenaSnapshot,
    placement: Option<WindowPlacement>,
    last_retained_pairs: u32,
    last_dissolved_pairs: u32,
    last_retained_defects: u32,
    last_released_defects: u32,
) -> WarmState {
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
        node_duals_2x: std::sync::OnceLock::new(),
        mate_node: std::sync::OnceLock::new(),
        blossom_duals: std::sync::OnceLock::new(),
        defect_flags: std::sync::OnceLock::new(),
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
    identity_coords: bool,
    no_seam_dirty: bool,
    old_w_div: crate::grid::MagicDiv,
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

    let old_origin_mod = old_origin % torus_len;
    let mut tx = new_origin % torus_len;
    for gx in 0..new_len {
        let dx = if tx >= old_origin_mod {
            tx - old_origin_mod
        } else {
            tx + (torus_len - old_origin_mod)
        };
        if dx < old_len {
            new_to_old[gx as usize] = dx;
            old_to_new[dx as usize] = gx;
        }
        tx += 1;
        if tx == torus_len {
            tx = 0;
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
        new_placement.torus_width(),
        old_w,
        old_placement.origin_x(),
        old_is_torus,
        old_open,
        new_w,
        new_placement.origin_x(),
        new_is_torus,
        new_open,
    );

    let (old_y_to_new_y, new_y_to_old_y, mut old_y_seam_dirty) = build_axis_1d(
        new_placement.torus_height(),
        old_h,
        old_placement.origin_y(),
        old_is_torus,
        old_open,
        new_h,
        new_placement.origin_y(),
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
                            let hi = idx.saturating_add(m).min(old_w - 1);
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
                            let hi = idx.saturating_add(m).min(old_h - 1);
                            for y in lo..=hi {
                                old_y_seam_dirty[y as usize] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    let identity_coords = old_w == new_w
        && old_h == new_h
        && old_x_to_new_x
            .iter()
            .enumerate()
            .all(|(i, &v)| v == i as u32)
        && old_y_to_new_y
            .iter()
            .enumerate()
            .all(|(i, &v)| v == i as u32);
    let no_seam_dirty =
        old_x_seam_dirty.iter().all(|&d| !d) && old_y_seam_dirty.iter().all(|&d| !d);

    AxisTables {
        old_x_to_new_x,
        old_y_to_new_y,
        new_x_to_old_x,
        new_y_to_old_y,
        old_x_seam_dirty,
        old_y_seam_dirty,
        identity_coords,
        no_seam_dirty,
        old_w_div: crate::grid::MagicDiv::new(old_w),
    }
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
    old_w_div: crate::grid::MagicDiv,
    new_w: u32,
    old_x_to_new_x: &[u32],
    old_y_to_new_y: &[u32],
) -> u32 {
    let (oy, ox) = old_w_div.divmod(u_old);
    let gx = old_x_to_new_x[ox as usize];
    let gy = old_y_to_new_y[oy as usize];
    debug_assert!(gx != NONE_U32 && gy != NONE_U32);
    gy * new_w + gx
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
        let p = snap.parent_blossom_of(ri);
        if p != NONE_U32 {
            mark_peel(p, peel, worklist);
        }
        let mate = partner[ri];
        if mate != NONE_U32 {
            mark_peel(mate, peel, worklist);
        }
        if snap.state[ri] != STATE_DEAD && snap.is_blossom(ri) {
            let (s, l) = snap.blossom_span_of(ri);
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
        let max_tx = (new_w / 16).clamp(1, u16::MAX as u32);
        let max_ty = (new_h / 16).clamp(1, u16::MAX as u32);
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

fn validate_seam_shift(
    old_dims: (u32, u32),
    n_new_nodes: u32,
    shift: &SeamShift,
) -> Result<(), WarpError> {
    let axis_limit = match shift.axis {
        SeamAxis::VerticalX => old_dims.0,
        SeamAxis::HorizontalY => old_dims.1,
    };
    if shift.old_seam_index >= axis_limit || shift.new_seam_index >= axis_limit {
        return Err(WarpError::OutOfBoundsNode);
    }
    for &node in &shift.dirty_nodes {
        if node.0 >= n_new_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
    }
    Ok(())
}

enum WarmInput<'a> {
    Borrowed(&'a WarmState),
    Owned(Option<Box<WarmState>>),
}

impl WarmInput<'_> {
    #[inline]
    fn get(&self) -> &WarmState {
        match self {
            WarmInput::Borrowed(w) => w,
            WarmInput::Owned(opt) => opt.as_deref().expect("warm state still live"),
        }
    }

    #[inline]
    fn release(&mut self) {
        if let WarmInput::Owned(opt) = self {
            *opt = None;
        }
    }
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
    solve_incremental_warm_inner(
        grid,
        weight_mode,
        config,
        WarmInput::Borrowed(warm_state),
        shift,
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_incremental_warm_owned(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: WarmState,
    shift: Option<&SeamShift>,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    solve_incremental_warm_inner(
        grid,
        weight_mode,
        config,
        WarmInput::Owned(Some(Box::new(warm_state))),
        shift,
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_incremental_warm_inner(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_input: WarmInput<'_>,
    shift: Option<&SeamShift>,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    let warm_state = warm_input.get();
    if warm_state.weight_mode != weight_mode {
        return Err(WarpError::TopologyMismatch);
    }
    let old_dims = warm_state.topology.dimensions();
    let new_dims = grid.topology().dimensions();
    if old_dims != new_dims {
        return Err(WarpError::TopologyMismatch);
    }
    if let Some(sh) = shift {
        validate_seam_shift(old_dims, grid.num_nodes(), sh)?;
    }
    let placement = warm_state
        .placement
        .unwrap_or_else(|| WindowPlacement::from_origin(new_dims.0, new_dims.1, 0, 0));
    if placement.torus_width() == 0
        || placement.torus_height() == 0
        || new_dims.0 > placement.torus_width()
        || new_dims.1 > placement.torus_height()
        || placement.origin_x() >= placement.torus_width()
        || placement.origin_y() >= placement.torus_height()
    {
        return Err(WarpError::TopologyMismatch);
    }
    if (matches!(warm_state.topology, Topology::TorusGrid2D { .. })
        || matches!(grid.topology(), Topology::TorusGrid2D { .. }))
        && (placement.torus_width() != new_dims.0 || placement.torus_height() != new_dims.1)
    {
        return Err(WarpError::TopologyMismatch);
    }
    let extra_dirty = shift.map(|s| s.dirty_nodes.as_slice()).unwrap_or(&[]);

    solve_mapped_warm(
        grid,
        weight_mode,
        config,
        warm_input,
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
    solve_window_warm_inner(
        grid,
        weight_mode,
        config,
        WarmInput::Borrowed(warm_state),
        new_placement,
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_window_warm_owned(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_state: WarmState,
    new_placement: WindowPlacement,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    solve_window_warm_inner(
        grid,
        weight_mode,
        config,
        WarmInput::Owned(Some(Box::new(warm_state))),
        new_placement,
        new_defects,
        new_edge_weights,
        build_certificate,
        thread_pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_window_warm_inner(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    warm_input: WarmInput<'_>,
    new_placement: WindowPlacement,
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    let warm_state = warm_input.get();
    if warm_state.weight_mode != weight_mode {
        return Err(WarpError::TopologyMismatch);
    }
    let (new_w, new_h) = grid.topology().dimensions();
    if new_placement.torus_width() == 0
        || new_placement.torus_height() == 0
        || new_w > new_placement.torus_width()
        || new_h > new_placement.torus_height()
        || new_placement.origin_x() >= new_placement.torus_width()
        || new_placement.origin_y() >= new_placement.torus_height()
    {
        return Err(WarpError::TopologyMismatch);
    }
    if matches!(grid.topology(), Topology::TorusGrid2D { .. })
        && (new_placement.torus_width() != new_w || new_placement.torus_height() != new_h)
    {
        return Err(WarpError::TopologyMismatch);
    }

    let old_placement = match (warm_state.topology, warm_state.placement) {
        (Topology::TorusGrid2D { width, height }, Some(p)) => {
            if width != new_placement.torus_width()
                || height != new_placement.torus_height()
                || p.torus_width() != width
                || p.torus_height() != height
                || p.origin_x() >= width
                || p.origin_y() >= height
            {
                return Err(WarpError::TopologyMismatch);
            }
            p
        }
        (Topology::TorusGrid2D { width, height }, None) => {
            if width != new_placement.torus_width() || height != new_placement.torus_height() {
                return Err(WarpError::TopologyMismatch);
            }
            WindowPlacement::from_origin(width, height, 0, 0)
        }
        (Topology::PlanarGrid2D { width, height, .. }, Some(p)) => {
            if p.torus_width() != new_placement.torus_width()
                || p.torus_height() != new_placement.torus_height()
                || width > p.torus_width()
                || height > p.torus_height()
                || p.origin_x() >= p.torus_width()
                || p.origin_y() >= p.torus_height()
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
        warm_input,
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
    mut warm_input: WarmInput<'_>,
    old_placement: WindowPlacement,
    new_placement: WindowPlacement,
    shift: Option<&SeamShift>,
    extra_dirty_new_nodes: &[NodeId],
    new_defects: &[NodeId],
    new_edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    thread_pool: Option<&rayon::ThreadPool>,
) -> Result<(MatchingSolution, WarmState, Option<DualCertificate>), WarpError> {
    if old_placement.torus_width() == 0
        || old_placement.torus_height() == 0
        || new_placement.torus_width() == 0
        || new_placement.torus_height() == 0
    {
        return Err(WarpError::TopologyMismatch);
    }
    if let Some(sh) = shift {
        validate_seam_shift(warm_input.get().topology.dimensions(), grid.num_nodes(), sh)?;
    }
    grid.validate_edge_weights(weight_mode, new_edge_weights)?;
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    let mut run = || match (grid.topology(), unit_weight) {
        (Topology::TorusGrid2D { .. }, true) => solve_mapped_warm_typed::<true, false, true>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::Free,
                ..
            },
            true,
        ) => solve_mapped_warm_typed::<false, false, true>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            },
            true,
        ) => solve_mapped_warm_typed::<false, true, true>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            None,
            build_certificate,
        ),
        (Topology::TorusGrid2D { .. }, false) => solve_mapped_warm_typed::<true, false, false>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::Free,
                ..
            },
            false,
        ) => solve_mapped_warm_typed::<false, false, false>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
        (
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            },
            false,
        ) => solve_mapped_warm_typed::<false, true, false>(
            grid,
            weight_mode,
            config,
            &mut warm_input,
            old_placement,
            new_placement,
            shift,
            extra_dirty_new_nodes,
            new_defects,
            new_edge_weights,
            build_certificate,
        ),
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
    warm_input: &mut WarmInput<'_>,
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

    if new_defects.is_empty() {
        let old_pairs = warm_input.get().snapshot.total_pairs;
        warm_input.release();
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
            empty_snap,
            Some(new_placement),
            0,
            old_pairs,
            0,
            0,
        );
        return Ok((sol, next_warm, cert));
    }

    for &d in new_defects {
        if d.0 >= n_new {
            return Err(WarpError::OutOfBoundsNode);
        }
    }
    let mut new_defect_mask = vec![0u64; n_new_usize.div_ceil(64)];
    for &d in new_defects {
        let di = d.0 as usize;
        let word = di >> 6;
        let bit = 1u64 << (di & 63);
        if (new_defect_mask[word] & bit) != 0 {
            return Err(WarpError::DuplicateDefect);
        }
        new_defect_mask[word] |= bit;
    }

    let warm_state = warm_input.get();
    let old_topology = warm_state.topology;
    let snap = &warm_state.snapshot;
    let old_w = snap.width;
    let old_h = snap.height;
    let old_w_usize = old_w as usize;
    let old_h_usize = old_h as usize;
    let old_n_reg = snap.state.len();

    if snap.num_defects == 0 || old_n_reg == 0 {
        drop(new_defect_mask);
        warm_input.release();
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
        old_topology,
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
        if snap.parent_blossom[r] == 0 {
            let m = snap.match_region[r];
            if m != NONE_U32 && m != BOUNDARY_SENTINEL {
                partner[r] = m;
            }
        }
        if snap.is_blossom(r) {
            let (s, l) = snap.blossom_span_of(r);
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
            if snap.state[r] != STATE_DEAD && snap.is_blossom(r) {
                mark_peel(r as u32, &mut peel, &mut worklist);
            }
        }
    }

    if tables.identity_coords {
        for &d_new in extra_dirty_new_nodes {
            if d_new.0 < n_new {
                let own = snap.owner[d_new.0 as usize];
                if own != NONE_U32 {
                    mark_peel(own, &mut peel, &mut worklist);
                }
            }
        }
    } else {
        for &d_new in extra_dirty_new_nodes {
            if d_new.0 < n_new {
                let (gy, gx) = grid.divmod_width(d_new.0);
                let ox = tables.new_x_to_old_x[gx as usize];
                let oy = tables.new_y_to_old_y[gy as usize];
                if ox != NONE_U32 && oy != NONE_U32 {
                    let u_old = (oy as usize) * old_w_usize + (ox as usize);
                    let own = snap.owner[u_old];
                    if own != NONE_U32 {
                        mark_peel(own, &mut peel, &mut worklist);
                    }
                }
            }
        }
    }

    if !tables.no_seam_dirty {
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
    }

    if tables.identity_coords && tables.no_seam_dirty {
        for r in 0..old_n_reg {
            let leaf = snap.leaf_node[r];
            if (leaf & BLOSSOM_TAG) != 0 || snap.state[r] == STATE_DEAD || peel[r] != 0 {
                continue;
            }
            let li = leaf as usize;
            if (new_defect_mask[li >> 6] & (1u64 << (li & 63))) == 0 {
                mark_peel(r as u32, &mut peel, &mut worklist);
            }
        }
    } else if tables.identity_coords {
        for r in 0..old_n_reg {
            let leaf = snap.leaf_node[r];
            if (leaf & BLOSSOM_TAG) != 0 || snap.state[r] == STATE_DEAD || peel[r] != 0 {
                continue;
            }
            let (oy, ox) = tables.old_w_div.divmod(leaf);
            if tables.old_x_seam_dirty[ox as usize] || tables.old_y_seam_dirty[oy as usize] {
                mark_peel(r as u32, &mut peel, &mut worklist);
                continue;
            }
            let li = leaf as usize;
            if (new_defect_mask[li >> 6] & (1u64 << (li & 63))) == 0 {
                mark_peel(r as u32, &mut peel, &mut worklist);
            }
        }
    } else {
        for r in 0..old_n_reg {
            let leaf = snap.leaf_node[r];
            if (leaf & BLOSSOM_TAG) != 0 || snap.state[r] == STATE_DEAD || peel[r] != 0 {
                continue;
            }
            let (oy, ox) = tables.old_w_div.divmod(leaf);
            if tables.old_x_seam_dirty[ox as usize] || tables.old_y_seam_dirty[oy as usize] {
                mark_peel(r as u32, &mut peel, &mut worklist);
                continue;
            }
            let gx = tables.old_x_to_new_x[ox as usize] as usize;
            let gy = tables.old_y_to_new_y[oy as usize] as usize;
            let vi = gy * new_w_usize + gx;
            if (new_defect_mask[vi >> 6] & (1u64 << (vi & 63))) == 0 {
                mark_peel(r as u32, &mut peel, &mut worklist);
            }
        }
    }
    drop(new_defect_mask);

    if tables.identity_coords {
        for &d_new in new_defects {
            let u_old = d_new.0;
            let own = snap.owner[u_old as usize];
            if own != NONE_U32 && snap.leaf_node[own as usize] != u_old {
                mark_peel(own, &mut peel, &mut worklist);
            }
        }
    } else {
        for &d_new in new_defects {
            let (gy, gx) = grid.divmod_width(d_new.0);
            let ox = tables.new_x_to_old_x[gx as usize];
            let oy = tables.new_y_to_old_y[gy as usize];
            if ox != NONE_U32 && oy != NONE_U32 {
                let u_old = oy * old_w + ox;
                let own = snap.owner[u_old as usize];
                if own != NONE_U32 && snap.leaf_node[own as usize] != u_old {
                    mark_peel(own, &mut peel, &mut worklist);
                }
            }
        }
    }

    if !UNIT_WEIGHT {
        let old_is_torus = warm_state.topology.is_torus();
        if let Some(old_ew) = snap.edge_weights.as_ref() {
            let new_ew = new_edge_weights.expect("validated edge weights");
            if tables.identity_coords && old_is_torus == IS_TORUS {
                let h_stride = if IS_TORUS {
                    new_w_usize
                } else {
                    new_w_usize.saturating_sub(1)
                };
                if h_stride > 0 {
                    for y in 0..new_h_usize {
                        let h_base = y * h_stride;
                        let new_row_w = &new_ew.horizontal[h_base..h_base + h_stride];
                        let old_row_w = &old_ew.horizontal[h_base..h_base + h_stride];
                        if new_row_w == old_row_w {
                            continue;
                        }
                        let v_base = y * new_w_usize;
                        for x in 0..h_stride {
                            if new_row_w[x] != old_row_w[x] {
                                let u = v_base + x;
                                let own_u = snap.owner[u];
                                if own_u != NONE_U32 && peel[own_u as usize] == 0 {
                                    mark_peel(own_u, &mut peel, &mut worklist);
                                }
                                let nx = if x + 1 < new_w_usize { x + 1 } else { 0 };
                                let v = v_base + nx;
                                let own_v = snap.owner[v];
                                if own_v != NONE_U32 && peel[own_v as usize] == 0 {
                                    mark_peel(own_v, &mut peel, &mut worklist);
                                }
                            }
                        }
                    }
                }
                let v_rows = if IS_TORUS {
                    new_h_usize
                } else {
                    new_h_usize.saturating_sub(1)
                };
                for y in 0..v_rows {
                    let base = y * new_w_usize;
                    let new_row_w = &new_ew.vertical[base..base + new_w_usize];
                    let old_row_w = &old_ew.vertical[base..base + new_w_usize];
                    if new_row_w == old_row_w {
                        continue;
                    }
                    let ny_base = (if y + 1 < new_h_usize { y + 1 } else { 0 }) * new_w_usize;
                    for x in 0..new_w_usize {
                        if new_row_w[x] != old_row_w[x] {
                            let u = base + x;
                            let own_u = snap.owner[u];
                            if own_u != NONE_U32 && peel[own_u as usize] == 0 {
                                mark_peel(own_u, &mut peel, &mut worklist);
                            }
                            let v = ny_base + x;
                            let own_v = snap.owner[v];
                            if own_v != NONE_U32 && peel[own_v as usize] == 0 {
                                mark_peel(own_v, &mut peel, &mut worklist);
                            }
                        }
                    }
                }
            } else {
                let new_h_stride = if IS_TORUS {
                    new_w_usize
                } else {
                    new_w_usize.saturating_sub(1)
                };
                let old_h_stride = if old_is_torus {
                    old_w_usize
                } else {
                    old_w_usize.saturating_sub(1)
                };
                for gy in 0..new_h_usize {
                    let oy = tables.new_y_to_old_y[gy];
                    if oy == NONE_U32 || tables.old_y_seam_dirty[oy as usize] {
                        continue;
                    }
                    let oy_u = oy as usize;
                    let old_row = oy_u * old_w_usize;
                    let new_h_row = gy * new_h_stride;
                    let old_h_row = oy_u * old_h_stride;
                    let has_up = IS_TORUS || gy > 0;
                    let new_up_row = if gy == 0 {
                        (new_h_usize - 1) * new_w_usize
                    } else {
                        (gy - 1) * new_w_usize
                    };
                    let old_up_row = if oy_u == 0 {
                        (old_h_usize - 1) * old_w_usize
                    } else {
                        (oy_u - 1) * old_w_usize
                    };
                    let has_down = IS_TORUS || gy + 1 < new_h_usize;
                    let new_down_row = gy * new_w_usize;
                    let old_down_row = oy_u * old_w_usize;

                    for gx in 0..new_w_usize {
                        let ox = tables.new_x_to_old_x[gx];
                        if ox == NONE_U32 || tables.old_x_seam_dirty[ox as usize] {
                            continue;
                        }
                        let ox_u = ox as usize;
                        let u_old = old_row + ox_u;
                        let own = snap.owner[u_old];
                        if own == NONE_U32 || peel[own as usize] != 0 {
                            continue;
                        }
                        let mut changed = false;
                        if IS_TORUS || gx > 0 {
                            let nlx = if gx == 0 { new_w_usize - 1 } else { gx - 1 };
                            let olx = if ox_u == 0 { old_w_usize - 1 } else { ox_u - 1 };
                            if new_ew.horizontal[new_h_row + nlx]
                                != old_ew.horizontal[old_h_row + olx]
                            {
                                changed = true;
                            }
                        }
                        if !changed
                            && (IS_TORUS || gx + 1 < new_w_usize)
                            && new_ew.horizontal[new_h_row + gx]
                                != old_ew.horizontal[old_h_row + ox_u]
                        {
                            changed = true;
                        }
                        if !changed
                            && has_up
                            && new_ew.vertical[new_up_row + gx]
                                != old_ew.vertical[old_up_row + ox_u]
                        {
                            changed = true;
                        }
                        if !changed
                            && has_down
                            && new_ew.vertical[new_down_row + gx]
                                != old_ew.vertical[old_down_row + ox_u]
                        {
                            changed = true;
                        }
                        if changed {
                            mark_peel(own, &mut peel, &mut worklist);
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
        if snap.state[r] != STATE_DEAD && snap.is_leaf(r) && is_peeled == 0 {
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
        drop(partner);
        drop(worklist);

        let (retained_pairs, dissolved_pairs, retained_defects, kept_reg_count) =
            count_peel_stats(snap, &peel);
        let released_defects = (new_defects.len() as u32) - retained_defects;

        if kept_reg_count == 0 {
            drop(peel);
            drop(tables);
            drop(x_cuts);
            drop(y_cuts);
            warm_input.release();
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
            warm_input,
            tables,
            peel,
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
        drop(partner);
        drop(worklist);

        let (retained_pairs, dissolved_pairs, retained_defects, kept_reg_count) =
            count_peel_stats(snap, &peel);
        let released_defects = (new_defects.len() as u32) - retained_defects;

        if kept_reg_count == 0 {
            drop(peel);
            drop(tables);
            warm_input.release();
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
                fresh_snap,
                Some(new_placement),
                0,
                dissolved_pairs,
                0,
                released_defects,
            );
            return Ok((sol, next_warm, cert));
        }

        let mut old_to_new_reg = vec![NONE_U32; old_n_reg];
        let mut next_reg = 0u32;
        for (r, slot) in old_to_new_reg.iter_mut().enumerate().take(old_n_reg) {
            if snap.state[r] != STATE_DEAD && peel[r] == 0 {
                *slot = next_reg;
                next_reg += 1;
            }
        }
        debug_assert_eq!(next_reg, kept_reg_count);

        let single_arena = solve_warm_single_tile::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            new_edge_weights,
            warm_input,
            tables,
            peel,
            old_to_new_reg,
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

    let (mut arena, retained_pairs, dissolved_pairs, retained_defects, released_defects) = arena;
    arena.finalize_radius_offsets()?;
    arena.release_solver_only_buffers(true);
    debug_assert_eq!(arena.uf_parent.capacity(), 0);
    debug_assert_eq!(arena.uf_offset.capacity(), 0);

    let (pairs, total_weight, homology_winding) =
        extract_matching_tiled::<IS_TORUS, UNIT_WEIGHT>(grid, &arena, new_edge_weights)?;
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
        next_snap,
        Some(new_placement),
        retained_pairs,
        dissolved_pairs,
        retained_defects,
        released_defects,
    );

    Ok((sol, next_warm, cert))
}

fn count_peel_stats(snap: &WarmArenaSnapshot, peel: &[u8]) -> (u32, u32, u32, u32) {
    let old_n_reg = snap.state.len();
    let mut retained_pairs = 0u32;
    let mut dissolved_pairs = 0u32;
    let mut retained_defects = 0u32;
    let mut kept_reg_count = 0u32;
    for r in 0..old_n_reg {
        if snap.state[r] == STATE_DEAD {
            continue;
        }
        if peel[r] == 0 {
            kept_reg_count += 1;
        }
        if snap.is_leaf(r) {
            if peel[r] == 0 {
                retained_defects += 1;
            }
        } else {
            let (s, l) = snap.blossom_span_of(r);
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
        if snap.parent_blossom[r] == 0 {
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
    (
        retained_pairs,
        dissolved_pairs,
        retained_defects,
        kept_reg_count,
    )
}

struct CutEdgeCheck {
    ua: u32,
    oa: u32,
    cap_a: i32,
    ub: u32,
    ob: u32,
    cap_b: i32,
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
    let old_w = snap.width;
    let tx = x_cuts.len() - 1;
    let ty = y_cuts.len() - 1;
    let full_rect = TileRect {
        x0: 0,
        x1: new_w,
        y0: 0,
        y1: new_h,
    };

    let mut cut_edges: Vec<CutEdgeCheck> = Vec::new();
    let mut push_cut_edge = |gxa: u32, gya: u32, dira: u8, gxb: u32, gyb: u32, dirb: u8| {
        let (ua, oa) = if tables.identity_coords {
            let u = gya * old_w + gxa;
            let o = snap.owner[u as usize];
            if o != NONE_U32 && peel[o as usize] == 0 {
                (u, o)
            } else {
                (NONE_U32, NONE_U32)
            }
        } else {
            let oxa = tables.new_x_to_old_x[gxa as usize];
            let oya = tables.new_y_to_old_y[gya as usize];
            if oxa != NONE_U32 && oya != NONE_U32 {
                let u = oya * old_w + oxa;
                let o = snap.owner[u as usize];
                if o != NONE_U32 && peel[o as usize] == 0 {
                    (u, o)
                } else {
                    (NONE_U32, NONE_U32)
                }
            } else {
                (NONE_U32, NONE_U32)
            }
        };

        let (ub, ob) = if tables.identity_coords {
            let u = gyb * old_w + gxb;
            let o = snap.owner[u as usize];
            if o != NONE_U32 && peel[o as usize] == 0 {
                (u, o)
            } else {
                (NONE_U32, NONE_U32)
            }
        } else {
            let oxb = tables.new_x_to_old_x[gxb as usize];
            let oyb = tables.new_y_to_old_y[gyb as usize];
            if oxb != NONE_U32 && oyb != NONE_U32 {
                let u = oyb * old_w + oxb;
                let o = snap.owner[u as usize];
                if o != NONE_U32 && peel[o as usize] == 0 {
                    (u, o)
                } else {
                    (NONE_U32, NONE_U32)
                }
            } else {
                (NONE_U32, NONE_U32)
            }
        };

        if oa == NONE_U32 && ob == NONE_U32 {
            return;
        }

        let cap_a = if oa != NONE_U32 {
            seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(
                grid,
                full_rect,
                gya * new_w + gxa,
                dira,
                new_edge_weights,
            )
        } else {
            0
        };
        let cap_b = if ob != NONE_U32 {
            seam_cap_2x::<IS_TORUS, UNIT_WEIGHT>(
                grid,
                full_rect,
                gyb * new_w + gxb,
                dirb,
                new_edge_weights,
            )
        } else {
            0
        };

        cut_edges.push(CutEdgeCheck {
            ua,
            oa,
            cap_a,
            ub,
            ob,
            cap_b,
        });
    };

    for &xc in &x_cuts[1..tx] {
        for gy in 0..new_h {
            push_cut_edge(xc - 1, gy, DIR_RIGHT, xc, gy, DIR_LEFT);
        }
    }
    if IS_TORUS && tx > 1 {
        for gy in 0..new_h {
            push_cut_edge(new_w - 1, gy, DIR_RIGHT, 0, gy, DIR_LEFT);
        }
    }
    for &yc in &y_cuts[1..ty] {
        for gx in 0..new_w {
            push_cut_edge(gx, yc - 1, DIR_DOWN, gx, yc, DIR_UP);
        }
    }
    if IS_TORUS && ty > 1 {
        for gx in 0..new_w {
            push_cut_edge(gx, new_h - 1, DIR_DOWN, gx, 0, DIR_UP);
        }
    }

    loop {
        let mut added = false;
        for edge in &cut_edges {
            let active_a = edge.oa != NONE_U32 && peel[edge.oa as usize] == 0;
            let active_b = edge.ob != NONE_U32 && peel[edge.ob as usize] == 0;
            if !active_a && !active_b {
                continue;
            }

            let top_a = if active_a {
                let (ta, rad_a) = find_kept_top_and_total_radius_enc(
                    &snap.parent_blossom,
                    peel,
                    &snap.radius_offset,
                    edge.oa,
                );
                let ex_a = i64::from(snap.frozen_excess[edge.ua as usize]) + rad_a;
                if ex_a > i64::from(edge.cap_a) {
                    mark_peel(edge.oa, peel, worklist);
                    added = true;
                    NONE_U32
                } else {
                    ta
                }
            } else {
                NONE_U32
            };

            let top_b = if active_b && peel[edge.ob as usize] == 0 {
                let (tb, rad_b) = find_kept_top_and_total_radius_enc(
                    &snap.parent_blossom,
                    peel,
                    &snap.radius_offset,
                    edge.ob,
                );
                let ex_b = i64::from(snap.frozen_excess[edge.ub as usize]) + rad_b;
                if ex_b > i64::from(edge.cap_b) {
                    mark_peel(edge.ob, peel, worklist);
                    added = true;
                    NONE_U32
                } else {
                    tb
                }
            } else {
                NONE_U32
            };

            if top_a != NONE_U32
                && top_b != NONE_U32
                && peel[edge.oa as usize] == 0
                && peel[edge.ob as usize] == 0
                && (top_a == top_b || partner[top_a as usize] == top_b)
            {
                mark_peel(edge.oa, peel, worklist);
                mark_peel(edge.ob, peel, worklist);
                added = true;
            }
        }

        if !added {
            break;
        }
        drain_peel_worklist(snap, partner, peel, worklist);
    }
}

enum WarmTileTree {
    Leaf(Box<TileArena>),
    SplitY(Box<WarmTileTree>, Box<WarmTileTree>),
    SplitX(Box<WarmTileTree>, Box<WarmTileTree>),
}

#[allow(clippy::too_many_arguments)]
fn solve_warm_tiled<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    new_edge_weights: Option<&GridEdgeWeights>,
    warm_input: &mut WarmInput<'_>,
    tables: AxisTables,
    peel: Vec<u8>,
    new_defects: &[NodeId],
    x_cuts: &[u32],
    y_cuts: &[u32],
    tx: usize,
    ty: usize,
) -> Result<TileArena, WarpError> {
    let new_w = grid.width();
    let new_h = grid.height();
    let x_to_tile = build_coord_to_tile_lut(x_cuts);
    let y_to_tile = build_coord_to_tile_lut(y_cuts);
    let mut global_nodes = GlobalNodeArena::new(new_w, new_h);
    let raw = global_nodes.as_raw();
    let max_workers = config.parallel_threads.saturating_sub(1);

    let leaf_tree = {
        let snap = &warm_input.get().snapshot;
        let old_n_reg = snap.state.len();
        let num_tiles = tx * ty;

        let mut tile_of_reg = vec![NONE_U32; old_n_reg];
        let mut tile_counts = vec![0usize; num_tiles];
        for (r, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
            if snap.state[r] == STATE_DEAD || is_peeled != 0 {
                continue;
            }
            let leaf = snap.leaf_node[r];
            if (leaf & BLOSSOM_TAG) == 0 {
                let (oy, ox) = tables.old_w_div.divmod(leaf);
                let (gx, gy) = if tables.identity_coords {
                    (ox, oy)
                } else {
                    (
                        tables.old_x_to_new_x[ox as usize],
                        tables.old_y_to_new_y[oy as usize],
                    )
                };
                let ix = x_to_tile[gx as usize] as usize;
                let iy = y_to_tile[gy as usize] as usize;
                let tid = (iy * tx + ix) as u32;
                let mut cur = r;
                loop {
                    let existing = tile_of_reg[cur];
                    if existing != NONE_U32 {
                        debug_assert_eq!(existing, tid);
                        break;
                    }
                    tile_of_reg[cur] = tid;
                    tile_counts[tid as usize] += 1;
                    let p = snap.parent_blossom_of(cur);
                    if p == NONE_U32 || peel[p as usize] != 0 {
                        break;
                    }
                    cur = p as usize;
                }
            }
        }

        let mut old_to_local_reg = vec![NONE_U32; old_n_reg];
        let mut tile_kept_regs: Vec<Vec<u32>> = (0..num_tiles)
            .map(|tid| Vec::with_capacity(tile_counts[tid]))
            .collect();
        for (r, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
            if snap.state[r] == STATE_DEAD || is_peeled != 0 {
                continue;
            }
            let tid = tile_of_reg[r] as usize;
            debug_assert!(tid < num_tiles);
            let local_id = tile_kept_regs[tid].len() as u32;
            tile_kept_regs[tid].push(r as u32);
            old_to_local_reg[r] = local_id;
        }
        for (tid, regs) in tile_kept_regs.iter().enumerate() {
            debug_assert_eq!(regs.len(), tile_counts[tid]);
        }

        let mut tile_peeled_blossoms: Vec<Vec<(u32, u32, u32, u32)>> =
            (0..num_tiles).map(|_| Vec::new()).collect();
        for (old_b, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
            if snap.state[old_b] == STATE_DEAD || !snap.is_blossom(old_b) || is_peeled == 0 {
                continue;
            }
            let (s_old, l_old) = snap.blossom_span_of(old_b);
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
                    let tid = tile_of_reg[c1 as usize] as usize;
                    debug_assert_eq!(tid, tile_of_reg[c2 as usize] as usize);
                    tile_peeled_blossoms[tid].push((lc1, lc2, lu, lv));
                }
                i += 2;
            }
        }
        drop(tile_of_reg);

        let old_w = snap.width;
        let mut tile_released_defects: Vec<Vec<u32>> = (0..num_tiles).map(|_| Vec::new()).collect();
        if tables.identity_coords {
            for &d_new in new_defects {
                let dr = snap.defect_region_at(d_new.0);
                let kept = dr != NONE_U32 && old_to_local_reg[dr as usize] != NONE_U32;
                if !kept {
                    let (gy, gx) = grid.divmod_width(d_new.0);
                    let ix = x_to_tile[gx as usize] as usize;
                    let iy = y_to_tile[gy as usize] as usize;
                    tile_released_defects[iy * tx + ix].push(d_new.0);
                }
            }
        } else {
            for &d_new in new_defects {
                let (gy, gx) = grid.divmod_width(d_new.0);
                let ox = tables.new_x_to_old_x[gx as usize];
                let oy = tables.new_y_to_old_y[gy as usize];
                let kept = if ox != NONE_U32 && oy != NONE_U32 {
                    let dr = snap.defect_region_at(oy * old_w + ox);
                    dr != NONE_U32 && old_to_local_reg[dr as usize] != NONE_U32
                } else {
                    false
                };
                if !kept {
                    let ix = x_to_tile[gx as usize] as usize;
                    let iy = y_to_tile[gy as usize] as usize;
                    tile_released_defects[iy * tx + ix].push(d_new.0);
                }
            }
        }

        build_warm_leaf_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            config,
            new_edge_weights,
            snap,
            &tables,
            &peel,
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
            raw,
        )?
    };

    drop(peel);
    drop(tables);
    warm_input.release();

    let mut root_arena = merge_warm_tile_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        new_edge_weights,
        leaf_tree,
        raw,
        max_workers,
    )?;
    let (owner, source_leaf, vert_next, frozen_excess) = global_nodes.into_decoded_vecs();
    root_arena.owner = owner;
    root_arena.source_leaf = source_leaf;
    root_arena.vert_next = vert_next;
    root_arena.frozen_excess = frozen_excess;
    Ok(root_arena)
}

#[allow(clippy::too_many_arguments)]
fn build_warm_leaf_tree<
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
    raw: GlobalNodeRaw<'_>,
) -> Result<WarmTileTree, WarpError> {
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
        let leaf = solve_warm_leaf_tile::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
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
            raw,
        )?;
        return Ok(WarmTileTree::Leaf(Box::new(leaf)));
    }

    let rect_w = x_cuts[ix1] - x_cuts[ix0];
    let rect_h = y_cuts[iy1] - y_cuts[iy0];
    let split_y = ny > 1 && (nx == 1 || rect_h >= rect_w);

    if split_y {
        let im = iy0 + ny / 2;
        let (top_res, bot_res) = rayon::join(
            || {
                build_warm_leaf_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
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
                    raw,
                )
            },
            || {
                build_warm_leaf_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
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
                    raw,
                )
            },
        );
        Ok(WarmTileTree::SplitY(Box::new(top_res?), Box::new(bot_res?)))
    } else {
        let im = ix0 + nx / 2;
        let (left_res, right_res) = rayon::join(
            || {
                build_warm_leaf_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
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
                    raw,
                )
            },
            || {
                build_warm_leaf_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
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
                    raw,
                )
            },
        );
        Ok(WarmTileTree::SplitX(
            Box::new(left_res?),
            Box::new(right_res?),
        ))
    }
}

fn merge_warm_tile_tree<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    new_edge_weights: Option<&GridEdgeWeights>,
    tree: WarmTileTree,
    raw: GlobalNodeRaw<'_>,
    max_workers: usize,
) -> Result<TileArena, WarpError> {
    match tree {
        WarmTileTree::Leaf(arena) => Ok(*arena),
        WarmTileTree::SplitY(top, bot) => {
            let half_workers = max_workers / 2;
            let (top_res, bot_res) = rayon::join(
                || {
                    merge_warm_tile_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                        grid,
                        new_edge_weights,
                        *top,
                        raw,
                        half_workers,
                    )
                },
                || {
                    merge_warm_tile_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                        grid,
                        new_edge_weights,
                        *bot,
                        raw,
                        max_workers - half_workers,
                    )
                },
            );
            let mut merged = merge_shared_tiles_mode::<UNIT_WEIGHT>(
                top_res?,
                bot_res?,
                raw,
                IS_TORUS,
                ParallelExecutor::Rayon,
                max_workers,
            )?;
            let mut backing = SharedGlobalBacking::new(raw, merged.rect);
            resume_merged_arena_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                new_edge_weights,
                &mut merged,
                &mut backing,
            )?;
            Ok(merged)
        }
        WarmTileTree::SplitX(left, right) => {
            let half_workers = max_workers / 2;
            let (left_res, right_res) = rayon::join(
                || {
                    merge_warm_tile_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                        grid,
                        new_edge_weights,
                        *left,
                        raw,
                        half_workers,
                    )
                },
                || {
                    merge_warm_tile_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                        grid,
                        new_edge_weights,
                        *right,
                        raw,
                        max_workers - half_workers,
                    )
                },
            );
            let mut merged = merge_shared_tiles_mode::<UNIT_WEIGHT>(
                left_res?,
                right_res?,
                raw,
                IS_TORUS,
                ParallelExecutor::Rayon,
                max_workers,
            )?;
            let mut backing = SharedGlobalBacking::new(raw, merged.rect);
            resume_merged_arena_with_backing::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                new_edge_weights,
                &mut merged,
                &mut backing,
            )?;
            Ok(merged)
        }
    }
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
    released_global_defects: &[u32],
    rect: TileRect,
    raw: GlobalNodeRaw<'_>,
) -> Result<TileArena, WarpError> {
    let old_w = snap.width;
    let old_w_usize = old_w as usize;
    let old_w_div = tables.old_w_div;
    let identity_coords = tables.identity_coords;
    let new_w = grid.width();
    let new_w_usize = new_w as usize;
    let tw = rect.x1 - rect.x0;
    let th = rect.y1 - rect.y0;
    let tw_usize = tw as usize;
    let th_usize = th as usize;
    let kr = kept_regs.len();
    let est_cap = kr + released_global_defects.len() + 32;
    let mut arena =
        TileArena::new_shared_for_mode(rect, config.bucket_queue_radix, est_cap, UNIT_WEIGHT);
    let mut backing = SharedGlobalBacking::new(raw, rect);

    let mut kept_leaf_count = 0u32;
    for (local_i, &old_r_u32) in kept_regs.iter().enumerate() {
        let old_r = old_r_u32 as usize;
        let old_leaf = snap.leaf_node[old_r];
        let old_p = snap.parent_blossom_of(old_r);
        if old_p != NONE_U32 && peel[old_p as usize] == 0 {
            arena.set_parent_blossom(local_i as u32, old_to_local_reg[old_p as usize]);
        }
        arena.state.push(STATE_FROZEN);
        arena.radius_offset.push(snap.radius_offset[old_r]);
        let old_head = snap.owned_head[old_r];
        let new_head = if old_head == NONE_U32 {
            NONE_U32
        } else if identity_coords {
            old_head
        } else {
            map_old_node_to_new(
                old_head,
                old_w_div,
                new_w,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            )
        };
        arena.owned_head.push(new_head);
        let new_match = if old_p == NONE_U32 {
            remap_match_opt(snap.match_region[old_r], old_to_local_reg)
        } else {
            NONE_U32
        };
        arena.match_region.push(new_match);
        if (old_leaf & BLOSSOM_TAG) == 0 {
            kept_leaf_count += 1;
            let new_leaf = if identity_coords {
                old_leaf
            } else {
                map_old_node_to_new(
                    old_leaf,
                    old_w_div,
                    new_w,
                    &tables.old_x_to_new_x,
                    &tables.old_y_to_new_y,
                )
            };
            arena.leaf_node.push(new_leaf);
        } else {
            let (s_old, l_old) = snap.blossom_span_of(old_r);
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
            let mml = if old_p == NONE_U32 {
                remap_opt_reg(snap.match_my_leaf_of(old_r_u32), old_to_local_reg)
            } else {
                NONE_U32
            };
            let meta_idx = arena.compact_blossom_meta.len() as u32;
            arena.compact_blossom_meta.push(CompactBlossomMeta {
                start: pool_start,
                len: l_old,
                match_my_leaf: mml,
            });
            arena.leaf_node.push(BLOSSOM_TAG | meta_idx);
            arena.live_blossoms += 1;
            arena.live_pool_entries += lo;
        }
    }

    for &(lc1, lc2, lu, lv) in promoted_pairs {
        let i1 = lc1 as usize;
        let i2 = lc2 as usize;
        arena.match_region[i1] = lc2;
        arena.set_match_my_leaf(lc1, lu);
        arena.match_region[i2] = lc1;
        arena.set_match_my_leaf(lc2, lv);
    }

    compress_uf_forest_encoded_into(
        &arena.parent_blossom[..kr],
        &arena.state[..kr],
        &arena.radius_offset[..kr],
        &mut arena.uf_parent[..kr],
        &mut arena.uf_offset[..kr],
    )?;

    if identity_coords {
        let x0_usize = rect.x0 as usize;
        let y0_usize = rect.y0 as usize;
        for ly in 0..th_usize {
            let gy = y0_usize + ly;
            if tables.old_y_seam_dirty[gy] {
                continue;
            }
            let row_base = gy * old_w_usize + x0_usize;
            for lx in 0..tw_usize {
                let u_global = row_base + lx;
                let old_own = snap.owner[u_global];
                if old_own == NONE_U32 {
                    continue;
                }
                let local_own = old_to_local_reg[old_own as usize];
                if local_own == NONE_U32 {
                    continue;
                }
                let ug = u_global as u32;
                backing.set_owner(&mut arena, ug, local_own);
                backing.set_source_leaf(
                    &mut arena,
                    ug,
                    old_to_local_reg[snap.source_leaf[u_global] as usize],
                );
                backing.set_frozen_excess(&mut arena, ug, snap.frozen_excess[u_global]);
                backing.set_vert_next(&mut arena, ug, snap.vert_next[u_global]);
                arena.owned_count += 1;
            }
        }
    } else {
        for ly in 0..th_usize {
            let gy = (rect.y0 as usize) + ly;
            let oy = tables.new_y_to_old_y[gy];
            if oy == NONE_U32 || tables.old_y_seam_dirty[oy as usize] {
                continue;
            }
            let old_row = (oy as usize) * old_w_usize;
            let new_row = gy * new_w_usize;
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
                let ug = (new_row + gx) as u32;
                backing.set_owner(&mut arena, ug, local_own);
                backing.set_source_leaf(
                    &mut arena,
                    ug,
                    old_to_local_reg[snap.source_leaf[u_old] as usize],
                );
                backing.set_frozen_excess(&mut arena, ug, snap.frozen_excess[u_old]);
                let old_vn = snap.vert_next[u_old];
                let new_vn = if old_vn != NONE_U32 {
                    map_old_node_to_new(
                        old_vn,
                        old_w_div,
                        new_w,
                        &tables.old_x_to_new_x,
                        &tables.old_y_to_new_y,
                    )
                } else {
                    NONE_U32
                };
                backing.set_vert_next(&mut arena, ug, new_vn);
                arena.owned_count += 1;
            }
        }
    }

    let released_start = arena.state.len() as u32;
    for &d_global in released_global_defects {
        debug_assert_eq!(backing.owner(&arena, d_global), NONE_U32);
        let r = arena.push_region(d_global, STATE_PLUS, 0, d_global, NONE_U32);
        backing.set_owner(&mut arena, d_global, r);
        backing.set_source_leaf(&mut arena, d_global, r);
        backing.set_vert_next(&mut arena, d_global, NONE_U32);
        debug_assert_eq!(backing.frozen_excess(&arena, d_global), 0);
        arena.owned_count += 1;
    }
    let released_end = arena.state.len() as u32;
    arena.num_defects = kept_leaf_count + (released_end - released_start);

    if released_start < released_end {
        let allow_wrap_x = IS_TORUS && rect.x0 == 0 && rect.x1 == grid.width();
        let allow_wrap_y = IS_TORUS && rect.y0 == 0 && rect.y1 == grid.height();

        if UNIT_WEIGHT && config.enable_dist1_prematch {
            arena.stats.dist1_prematched_pairs = prematch_released_dist1_shared_rect(
                grid,
                &mut arena,
                &backing,
                released_start,
                released_end,
                allow_wrap_x,
                allow_wrap_y,
            );
        }

        arena.ensure_tree_slot_len();
        let mut unmatched_trees = 0u32;
        for r in released_start..released_end {
            if arena.match_region[r as usize] == NONE_U32 {
                arena.tree_slot[r as usize] = SINGLETON_TREE_TAG;
                unmatched_trees += 1;
            }
        }

        if unmatched_trees > 0 {
            let start_time = 0i32;

            for r in released_start..released_end {
                if arena.state[r as usize] == STATE_PLUS {
                    let u = arena.leaf_node[r as usize];
                    schedule_outgoing_vertex_with_backing::<
                        IS_TORUS,
                        OPEN_BOUNDARY,
                        UNIT_WEIGHT,
                        _,
                    >(
                        grid,
                        new_edge_weights,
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
                new_edge_weights,
                &mut arena,
                &mut backing,
                allow_wrap_x,
                allow_wrap_y,
                start_time,
                unmatched_trees,
            )?;
        }
    }

    arena.release_ephemeral_buffers();
    arena.tree_slot = Vec::new();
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
    warm_input: &mut WarmInput<'_>,
    tables: AxisTables,
    peel: Vec<u8>,
    old_to_new_reg: Vec<u32>,
    kept_reg_count: u32,
    new_defects: &[NodeId],
    released_defects: u32,
) -> Result<TileArena, WarpError> {
    let snap = &warm_input.get().snapshot;
    let old_w = snap.width;
    let old_w_usize = old_w as usize;
    let old_w_div = tables.old_w_div;
    let identity_coords = tables.identity_coords;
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
    let mut arena = TileArena::new_for_mode(rect, config.bucket_queue_radix, est_reg_cap, UNIT_WEIGHT);

    for old_r in 0..old_n_reg {
        let new_r = old_to_new_reg[old_r];
        if new_r == NONE_U32 {
            continue;
        }
        debug_assert_eq!(arena.state.len(), new_r as usize);
        let old_leaf = snap.leaf_node[old_r];
        let old_p = snap.parent_blossom_of(old_r);
        if old_p != NONE_U32 && peel[old_p as usize] == 0 {
            arena.set_parent_blossom(new_r, old_to_new_reg[old_p as usize]);
        }
        arena.state.push(STATE_FROZEN);
        arena.radius_offset.push(snap.radius_offset[old_r]);
        let old_head = snap.owned_head[old_r];
        let new_head = if old_head == NONE_U32 {
            NONE_U32
        } else if identity_coords {
            old_head
        } else {
            map_old_node_to_new(
                old_head,
                old_w_div,
                new_w,
                &tables.old_x_to_new_x,
                &tables.old_y_to_new_y,
            )
        };
        arena.owned_head.push(new_head);
        let new_match = if old_p == NONE_U32 {
            remap_match_opt(snap.match_region[old_r], &old_to_new_reg)
        } else {
            NONE_U32
        };
        arena.match_region.push(new_match);
        if (old_leaf & BLOSSOM_TAG) == 0 {
            let new_leaf = if identity_coords {
                old_leaf
            } else {
                map_old_node_to_new(
                    old_leaf,
                    old_w_div,
                    new_w,
                    &tables.old_x_to_new_x,
                    &tables.old_y_to_new_y,
                )
            };
            arena.leaf_node.push(new_leaf);
        } else {
            let (s_old, l_old) = snap.blossom_span_of(old_r);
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
            let mml = if old_p == NONE_U32 {
                remap_opt_reg(snap.match_my_leaf_of(old_r as u32), &old_to_new_reg)
            } else {
                NONE_U32
            };
            let meta_idx = arena.compact_blossom_meta.len() as u32;
            arena.compact_blossom_meta.push(CompactBlossomMeta {
                start: pool_start,
                len: l_old,
                match_my_leaf: mml,
            });
            arena.leaf_node.push(BLOSSOM_TAG | meta_idx);
            arena.live_blossoms += 1;
            arena.live_pool_entries += lo;
        }
    }

    for (old_b, &is_peeled) in peel.iter().enumerate().take(old_n_reg) {
        if snap.state[old_b] == STATE_DEAD || !snap.is_blossom(old_b) || is_peeled == 0 {
            continue;
        }
        let (s_old, l_old) = snap.blossom_span_of(old_b);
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
                arena.set_match_my_leaf(nc1, nu);
                arena.match_region[i2] = nc1;
                arena.set_match_my_leaf(nc2, nv);
            }
            i += 2;
        }
    }
    drop(peel);

    compress_uf_forest_encoded_into(
        &arena.parent_blossom[..kr],
        &arena.state[..kr],
        &arena.radius_offset[..kr],
        &mut arena.uf_parent[..kr],
        &mut arena.uf_offset[..kr],
    )?;

    let use_par_copy = n_new_usize >= 65_536 && config.parallel_threads > 1;
    let reg_map = old_to_new_reg.as_slice();
    if identity_coords {
        let old_y_seam_dirty = &tables.old_y_seam_dirty;
        if use_par_copy {
            arena
                .owner
                .par_chunks_mut(new_w_usize)
                .zip(arena.source_leaf.par_chunks_mut(new_w_usize))
                .zip(arena.vert_next.par_chunks_mut(new_w_usize))
                .zip(arena.frozen_excess.par_chunks_mut(new_w_usize))
                .enumerate()
                .for_each(|(gy, (((own_row, src_row), next_row), ex_row))| {
                    if old_y_seam_dirty[gy] {
                        return;
                    }
                    let row_base = gy * new_w_usize;
                    for gx in 0..new_w_usize {
                        let u = row_base + gx;
                        let old_own = snap.owner[u];
                        if old_own == NONE_U32 {
                            continue;
                        }
                        let new_own = reg_map[old_own as usize];
                        if new_own == NONE_U32 {
                            continue;
                        }
                        own_row[gx] = new_own;
                        src_row[gx] = reg_map[snap.source_leaf[u] as usize];
                        ex_row[gx] = snap.frozen_excess[u];
                        next_row[gx] = snap.vert_next[u];
                    }
                });
        } else {
            for (gy, &is_dirty_y) in old_y_seam_dirty.iter().enumerate().take(new_h_usize) {
                if is_dirty_y {
                    continue;
                }
                let row_base = gy * new_w_usize;
                for gx in 0..new_w_usize {
                    let u = row_base + gx;
                    let old_own = snap.owner[u];
                    if old_own == NONE_U32 {
                        continue;
                    }
                    let new_own = reg_map[old_own as usize];
                    if new_own == NONE_U32 {
                        continue;
                    }
                    arena.owner[u] = new_own;
                    arena.source_leaf[u] = reg_map[snap.source_leaf[u] as usize];
                    arena.frozen_excess[u] = snap.frozen_excess[u];
                    arena.vert_next[u] = snap.vert_next[u];
                }
            }
        }
    } else if use_par_copy {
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
            .enumerate()
            .for_each(|(gy, (((own_row, src_row), next_row), ex_row))| {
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
                    let new_own = reg_map[old_own as usize];
                    if new_own == NONE_U32 {
                        continue;
                    }
                    own_row[gx] = new_own;
                    src_row[gx] = reg_map[snap.source_leaf[u_old] as usize];
                    ex_row[gx] = snap.frozen_excess[u_old];
                    let old_vn = snap.vert_next[u_old];
                    if old_vn != NONE_U32 {
                        next_row[gx] = map_old_node_to_new(
                            old_vn,
                            old_w_div,
                            new_w,
                            old_x_to_new_x,
                            old_y_to_new_y,
                        );
                    }
                }
            });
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
                let new_own = reg_map[old_own as usize];
                if new_own == NONE_U32 {
                    continue;
                }
                let v_new = new_row + gx;
                arena.owner[v_new] = new_own;
                arena.source_leaf[v_new] = reg_map[snap.source_leaf[u_old] as usize];
                arena.frozen_excess[v_new] = snap.frozen_excess[u_old];
                let old_vn = snap.vert_next[u_old];
                if old_vn != NONE_U32 {
                    arena.vert_next[v_new] = map_old_node_to_new(
                        old_vn,
                        old_w_div,
                        new_w,
                        &tables.old_x_to_new_x,
                        &tables.old_y_to_new_y,
                    );
                }
            }
        }
    }
    drop(old_to_new_reg);
    drop(tables);
    warm_input.release();

    let released_start = arena.state.len() as u32;
    for &d_new in new_defects {
        if arena.defect_region_at(d_new.0) != NONE_U32 {
            continue;
        }
        let di = d_new.0 as usize;
        debug_assert_eq!(arena.owner[di], NONE_U32);
        let r = arena.push_region(d_new.0, STATE_PLUS, 0, d_new.0, NONE_U32);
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

        arena.ensure_tree_slot_len();
        let mut unmatched_trees = 0u32;
        for r in released_start..released_end {
            if arena.match_region[r as usize] == NONE_U32 {
                arena.tree_slot[r as usize] = crate::parallel_blossom::SINGLETON_TREE_TAG;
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
                    )?;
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

    arena.release_ephemeral_buffers();
    arena.tree_slot = Vec::new();
    Ok(arena)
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
                let vr = arena.defect_region_at(w);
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
                let vr = arena.defect_region_at(w);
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

#[allow(clippy::too_many_arguments)]
fn prematch_released_dist1_shared_rect(
    grid: &ImplicitGrid,
    arena: &mut TileArena,
    backing: &SharedGlobalBacking<'_>,
    released_start: u32,
    released_end: u32,
    allow_wrap_x: bool,
    allow_wrap_y: bool,
) -> u32 {
    let n_rel = (released_end - released_start) as usize;
    let mut eligible = vec![true; n_rel];
    let rect = arena.rect;
    let gw = grid.width();
    let gh = grid.height();
    let w_div = grid.width_div();

    let step_rect = |u: u32, gx: u32, gy: u32, dir: u8| -> Option<u32> {
        match dir {
            DIR_LEFT => {
                if gx > rect.x0 {
                    Some(u - 1)
                } else if allow_wrap_x && gx == 0 {
                    Some(u + (gw - 1))
                } else {
                    None
                }
            }
            DIR_RIGHT => {
                if gx + 1 < rect.x1 {
                    Some(u + 1)
                } else if allow_wrap_x && gx + 1 == gw {
                    Some(u - (gw - 1))
                } else {
                    None
                }
            }
            DIR_UP => {
                if gy > rect.y0 {
                    Some(u - gw)
                } else if allow_wrap_y && gy == 0 {
                    Some(u + (gh - 1) * gw)
                } else {
                    None
                }
            }
            _ => {
                if gy + 1 < rect.y1 {
                    Some(u + gw)
                } else if allow_wrap_y && gy + 1 == gh {
                    Some(u - (gh - 1) * gw)
                } else {
                    None
                }
            }
        }
    };

    let defect_at = |arena: &TileArena, backing: &SharedGlobalBacking<'_>, w: u32| -> u32 {
        let own = backing.owner(arena, w);
        if own != NONE_U32 && arena.leaf_node[own as usize] == w {
            own
        } else {
            NONE_U32
        }
    };

    for (idx, is_elig) in eligible.iter_mut().enumerate().take(n_rel) {
        let r = released_start + (idx as u32);
        let u = arena.leaf_node[r as usize];
        let (gy, gx) = w_div.divmod(u);
        for dir in 0..4u8 {
            if let Some(w) = step_rect(u, gx, gy, dir) {
                let own = backing.owner(arena, w);
                if own != NONE_U32 && own < released_start {
                    let (_, ex_w) = arena.vertex_top_and_excess_with(backing, w, 0);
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
        let (gy, gx) = w_div.divmod(u);
        let mut deg = 0u32;
        let mut last_nbr_r = NONE_U32;
        for dir in 0..4u8 {
            if let Some(w) = step_rect(u, gx, gy, dir) {
                let vr = defect_at(arena, backing, w);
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
        let (gy, gx) = w_div.divmod(u);
        for dir in 0..4u8 {
            if let Some(w) = step_rect(u, gx, gy, dir) {
                let vr = defect_at(arena, backing, w);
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

fn count_total_pairs_fields(
    state: &[u8],
    leaf_node: &[u32],
    parent_blossom_enc: &[u32],
    match_region: &[u32],
    compact_blossom_meta: &[CompactBlossomMeta],
    has_blossoms: bool,
) -> u32 {
    let mut total = 0u32;
    for r in 0..state.len() {
        if state[r] == STATE_DEAD {
            continue;
        }
        if has_blossoms {
            let tag = leaf_node[r];
            if tag != NONE_U32 && (tag & BLOSSOM_TAG) != 0 {
                let meta = compact_blossom_meta[(tag & !BLOSSOM_TAG) as usize];
                total += meta.len / 2;
            }
        }
        if !has_blossoms || parent_blossom_enc[r] == 0 {
            let m = match_region[r];
            if m == BOUNDARY_SENTINEL || (m != NONE_U32 && (r as u32) < m) {
                total += 1;
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel_blossom::encode_opt_region;
    use crate::types::BoundaryMode;
    use crate::WarpBlossomSolver;

    #[test]
    fn warm_state_once_lock_lazy_init_and_clone() {
        let topo = Topology::TorusGrid2D {
            width: 32,
            height: 32,
        };
        let mut defects = Vec::new();
        let mut x = 0x5EED_1234_ABCD_0001u64;
        let mut used = vec![false; 32 * 32];
        while defects.len() < 220 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = (x % (32 * 32)) as usize;
            if !used[v] {
                used[v] = true;
                defects.push(NodeId(v as u32));
            }
        }
        let cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");
        let (sol, warm) = solver
            .solve_with_warm_state(&defects, None)
            .expect("warm solve");
        let (_sol_cert, cert) = solver
            .solve_with_certificate(&defects, None)
            .expect("cert solve");

        assert!(warm.node_duals_2x.get().is_none());
        assert!(warm.mate_node.get().is_none());
        assert!(warm.blossom_duals.get().is_none());
        assert!(warm.defect_flags.get().is_none());

        let duals = warm.node_duals_2x();
        assert!(warm.node_duals_2x.get().is_some());
        assert!(warm.mate_node.get().is_none());
        assert!(warm.blossom_duals.get().is_none());
        assert!(warm.defect_flags.get().is_none());
        assert_eq!(duals, cert.node_duals_2x.as_slice());

        let mates = warm.mate_node();
        assert!(warm.mate_node.get().is_some());
        assert!(warm.blossom_duals.get().is_none());
        assert!(warm.defect_flags.get().is_none());
        for p in &sol.pairs {
            let v = p.v.expect("torus pair");
            assert_eq!(mates[p.u.index()], v);
            assert_eq!(mates[v.index()], p.u);
        }

        let blossoms = warm.blossom_duals();
        assert!(warm.blossom_duals.get().is_some());
        assert!(warm.defect_flags.get().is_none());
        assert!(!blossoms.is_empty());
        assert_eq!(blossoms, cert.blossom_duals.as_slice());

        let flags = warm.defect_flags();
        assert!(warm.defect_flags.get().is_some());
        for &d in &defects {
            assert_ne!(flags[d.index() >> 6] & (1u64 << (d.index() & 63)), 0);
        }

        let cloned = warm.clone();
        assert!(cloned.node_duals_2x.get().is_none());
        assert!(cloned.mate_node.get().is_none());
        assert!(cloned.blossom_duals.get().is_none());
        assert!(cloned.defect_flags.get().is_none());

        assert_eq!(cloned.node_duals_2x(), duals);
        assert_eq!(cloned.mate_node(), mates);
        assert_eq!(cloned.blossom_duals(), blossoms);
        assert_eq!(cloned.defect_flags(), flags);

        let mut next_defects = defects.clone();
        next_defects.truncate(next_defects.len() - 4);
        let (sol2, warm2, cert2) = solver
            .re_solve_incremental_with_certificate(&warm, &next_defects, None)
            .expect("incremental");
        assert!(warm2.node_duals_2x.get().is_none());
        assert!(warm2.mate_node.get().is_none());
        assert!(warm2.blossom_duals.get().is_none());
        assert!(warm2.defect_flags.get().is_none());
        assert_eq!(warm2.node_duals_2x(), cert2.node_duals_2x.as_slice());
        assert_eq!(warm2.blossom_duals(), cert2.blossom_duals.as_slice());
        for p in &sol2.pairs {
            let v = p.v.expect("torus pair");
            assert_eq!(warm2.mate_node()[p.u.index()], v);
            assert_eq!(warm2.mate_node()[v.index()], p.u);
        }
    }

    #[test]
    fn warm_state_lazy_open_boundary_and_dead_blossoms() {
        let topo = Topology::PlanarGrid2D {
            width: 24,
            height: 24,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let mut defects = Vec::new();
        let mut x = 0xCAFE_BEEF_1234_5678u64;
        let mut used = vec![false; 24 * 24];
        while defects.len() < 151 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = (x % (24 * 24)) as usize;
            if !used[v] {
                used[v] = true;
                defects.push(NodeId(v as u32));
            }
        }
        let cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");
        let (sol, warm) = solver
            .solve_with_warm_state(&defects, None)
            .expect("open warm solve");
        let (_sol_c, cert) = solver
            .solve_with_certificate(&defects, None)
            .expect("open cert");

        assert!(sol.pairs.iter().any(|p| p.v.is_none()));
        assert!(warm.node_duals_2x.get().is_none());
        assert!(warm.mate_node.get().is_none());
        assert!(warm.blossom_duals.get().is_none());
        assert!(warm.defect_flags.get().is_none());
        assert_eq!(warm.node_duals_2x(), cert.node_duals_2x.as_slice());
        assert_eq!(warm.blossom_duals(), cert.blossom_duals.as_slice());
        let mates = warm.mate_node();
        for p in &sol.pairs {
            match p.v {
                Some(v) => {
                    assert_eq!(mates[p.u.index()], v);
                    assert_eq!(mates[v.index()], p.u);
                }
                None => {
                    assert_eq!(mates[p.u.index()], NodeId::NONE);
                }
            }
        }

        let w = 8u32;
        let h = 4u32;
        let n = (w * h) as usize;
        let snap = WarmArenaSnapshot {
            width: w,
            height: h,
            num_defects: 3,
            total_pairs: 0,
            owner: vec![NONE_U32; n],
            source_leaf: vec![NONE_U32; n],
            vert_next: vec![NONE_U32; n],
            frozen_excess: vec![0; n],
            leaf_node: vec![1, 2, 3, BLOSSOM_TAG, NONE_U32, BLOSSOM_TAG | 1],
            parent_blossom: vec![4, 4, 4, 6, 0, 0],
            state: vec![
                STATE_FROZEN,
                STATE_FROZEN,
                STATE_FROZEN,
                STATE_FROZEN,
                STATE_DEAD,
                STATE_FROZEN,
            ],
            radius_offset: vec![2, 4, 6, 8, 99, 0],
            owned_head: vec![NONE_U32; 6],
            match_region: vec![
                NONE_U32,
                NONE_U32,
                NONE_U32,
                NONE_U32,
                BOUNDARY_SENTINEL,
                BOUNDARY_SENTINEL,
            ],
            compact_blossom_meta: vec![
                CompactBlossomMeta {
                    start: 0,
                    len: 3,
                    match_my_leaf: NONE_U32,
                },
                CompactBlossomMeta {
                    start: 3,
                    len: 1,
                    match_my_leaf: 0,
                },
            ],
            blossom_children_pool: vec![0, 1, 2, 3],
            blossom_edges_pool: vec![(0, 1), (1, 2), (2, 0), (0, 0)],
            edge_weights: None,
        };
        let duals = compute_node_duals_2x(&snap);
        assert_eq!(duals[1], 2);
        assert_eq!(duals[2], 4);
        assert_eq!(duals[3], 6);

        let synth_mates = compute_mate_node(&snap);
        assert_eq!(synth_mates[1], NodeId::NONE);
        assert_eq!(synth_mates[2], NodeId(3));
        assert_eq!(synth_mates[3], NodeId(2));

        let synth_blossoms = compute_blossom_duals(&snap);
        assert_eq!(synth_blossoms.len(), 1);
        assert_eq!(synth_blossoms[0].blossom_id, BlossomId(3));
        assert_eq!(synth_blossoms[0].z_2x, 8);
        assert_eq!(synth_blossoms[0].parent, BlossomId::NONE);
        assert_eq!(synth_blossoms[0].member_nodes.len(), 3);

        let synth_flags = compute_defect_flags(&snap);
        assert_eq!(synth_flags, vec![0b1110u64]);
    }

    #[test]
    fn find_kept_top_and_total_radius_matches_reference() {
        let parent_blossom = [5, 5, 5, 6, 6, 7, 7, 8, NONE_U32, NONE_U32, NONE_U32];
        let state = [
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_DEAD,
            STATE_FROZEN,
        ];
        let radius_offset = [4, -2, 6, 8, 2, 10, 12, 14, 16, 99, 20];

        let peel_cases: [[u8; 11]; 5] = [
            [0; 11],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
        ];

        for peel in &peel_cases {
            for r in 0..state.len() {
                if state[r] == STATE_DEAD || peel[r] != 0 {
                    continue;
                }
                let (top, total_r) =
                    find_kept_top_and_total_radius(&parent_blossom, peel, &radius_offset, r as u32);
                let mut ref_cur = r as u32;
                let mut ref_sum = i64::from(radius_offset[r]);
                while parent_blossom[ref_cur as usize] != NONE_U32
                    && peel[parent_blossom[ref_cur as usize] as usize] == 0
                {
                    ref_cur = parent_blossom[ref_cur as usize];
                    ref_sum += i64::from(radius_offset[ref_cur as usize]);
                }
                assert_eq!(top, ref_cur);
                assert_eq!(total_r, ref_sum);
            }
        }
    }

    #[test]
    fn compress_uf_forest_into_and_compute_uf_offsets_exact() {
        let parent_blossom = [4, 4, 5, 5, 6, 6, 7, NONE_U32, NONE_U32, 7];
        let state = [
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_FROZEN,
            STATE_DEAD,
            STATE_FROZEN,
        ];
        let radius_offset = [3, -1, 5, 7, 11, 13, 17, 19, 100, 23];

        let parent_blossom_enc: Vec<u32> = parent_blossom
            .iter()
            .map(|&p| encode_opt_region(p))
            .collect();
        let mut uf_p_enc = vec![0u32; state.len()];
        let mut uf_o = vec![0i32; state.len()];
        compress_uf_forest_encoded_into(
            &parent_blossom_enc,
            &state,
            &radius_offset,
            &mut uf_p_enc,
            &mut uf_o,
        )
        .expect("compress");
        let offsets_only = compute_uf_offsets(&parent_blossom, &state, &radius_offset);

        assert_eq!(
            uf_o.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            offsets_only
        );
        assert_eq!(uf_p_enc[8], 0);
        assert_eq!(uf_o[8], 0);

        for r in 0..state.len() {
            if state[r] == STATE_DEAD {
                continue;
            }
            let mut cur = r;
            let mut acc = 0i32;
            while parent_blossom[cur] != NONE_U32 {
                acc += radius_offset[cur];
                cur = parent_blossom[cur] as usize;
            }
            let expected_parent = if cur == r { NONE_U32 } else { cur as u32 };
            assert_eq!(uf_p_enc[r].wrapping_sub(1), expected_parent);
            assert_eq!(uf_o[r], acc);
        }

        let n_big = 140usize;
        let mut big_parent = vec![NONE_U32; n_big];
        let mut big_state = vec![STATE_FROZEN; n_big];
        let mut big_rad = vec![0i32; n_big];
        for (i, slot) in big_rad.iter_mut().enumerate().take(n_big) {
            *slot = ((i as i32) * 7) - 40;
        }
        for &dead_idx in &[0usize, 61, 66, 125, 130, 139] {
            big_state[dead_idx] = STATE_DEAD;
            big_rad[dead_idx] = 999;
        }
        big_parent[62] = 63;
        big_parent[63] = 64;
        big_parent[64] = 65;
        big_parent[65] = 127;
        big_parent[127] = 128;
        big_parent[128] = 129;
        big_parent[126] = 64;
        big_parent[60] = 63;
        big_parent[131] = 63;
        big_parent[132] = 131;
        big_parent[2] = 64;
        big_parent[1] = 2;

        let big_parent_enc: Vec<u32> = big_parent.iter().map(|&p| encode_opt_region(p)).collect();
        let mut big_uf_p_enc = vec![0u32; n_big];
        let mut big_uf_o = vec![0i32; n_big];
        compress_uf_forest_encoded_into(
            &big_parent_enc,
            &big_state,
            &big_rad,
            &mut big_uf_p_enc,
            &mut big_uf_o,
        )
        .expect("compress big");
        let big_offsets_only = compute_uf_offsets(&big_parent, &big_state, &big_rad);
        assert_eq!(
            big_uf_o.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            big_offsets_only
        );

        for r in 0..n_big {
            if big_state[r] == STATE_DEAD {
                assert_eq!(big_uf_p_enc[r], 0);
                assert_eq!(big_uf_o[r], 0);
                continue;
            }
            let mut cur = r;
            let mut acc = 0i32;
            while big_parent[cur] != NONE_U32 {
                acc += big_rad[cur];
                cur = big_parent[cur] as usize;
            }
            let expected_parent = if cur == r { NONE_U32 } else { cur as u32 };
            assert_eq!(big_uf_p_enc[r].wrapping_sub(1), expected_parent);
            assert_eq!(big_uf_o[r], acc);
        }
    }

    #[test]
    fn axis_tables_identity_coords_and_seam_dirty() {
        let torus = Topology::TorusGrid2D {
            width: 32,
            height: 24,
        };
        let p0 = WindowPlacement::from_origin(32, 24, 0, 0);
        let t_same = build_axis_tables(torus, torus, p0, p0, None);
        assert!(t_same.identity_coords);
        assert!(t_same.no_seam_dirty);

        let p_wrapped = WindowPlacement::from_origin(32, 24, 32, 24);
        let t_wrapped = build_axis_tables(torus, torus, p_wrapped, p0, None);
        assert!(t_wrapped.identity_coords);
        assert!(t_wrapped.no_seam_dirty);

        let shift = SeamShift {
            axis: SeamAxis::VerticalX,
            old_seam_index: 10,
            new_seam_index: 14,
            dirty_margin: 2,
            dirty_nodes: Vec::new(),
        };
        let t_shift = build_axis_tables(torus, torus, p0, p0, Some(&shift));
        assert!(t_shift.identity_coords);
        assert!(!t_shift.no_seam_dirty);

        let huge_shift = SeamShift {
            axis: SeamAxis::VerticalX,
            old_seam_index: 30,
            new_seam_index: 31,
            dirty_margin: u32::MAX,
            dirty_nodes: Vec::new(),
        };
        let t_huge = build_axis_tables(torus, torus, p0, p0, Some(&huge_shift));
        assert!(t_huge.old_x_seam_dirty.iter().all(|&d| d));

        let huge_shift_y = SeamShift {
            axis: SeamAxis::HorizontalY,
            old_seam_index: 22,
            new_seam_index: 23,
            dirty_margin: u32::MAX,
            dirty_nodes: Vec::new(),
        };
        let t_huge_y = build_axis_tables(torus, torus, p0, p0, Some(&huge_shift_y));
        assert!(t_huge_y.old_y_seam_dirty.iter().all(|&d| d));

        let cfg = SolverConfig {
            parallel_threads: 1,
            ..SolverConfig::default()
        };
        let grid = ImplicitGrid::new(torus).expect("grid");
        let mut solver = WarpBlossomSolver::new(torus, WeightMode::UnitWeight, cfg)
            .expect("solver");
        let (_, warm) = solver
            .solve_with_warm_state(&[NodeId(0), NodeId(1)], None)
            .expect("warm");
        assert_eq!(
            WindowPlacement::try_new(0, 24, 0, 0),
            Err(WarpError::InvalidDimensions)
        );
        let bad_mismatch = warm.with_placement(WindowPlacement::from_origin(64, 24, 0, 0));
        assert_eq!(
            solve_incremental_warm(
                &grid,
                WeightMode::UnitWeight,
                &cfg,
                &bad_mismatch,
                None,
                &[NodeId(0), NodeId(1)],
                None,
                false,
                None,
            )
            .unwrap_err(),
            WarpError::TopologyMismatch
        );

        let planar_free = Topology::PlanarGrid2D {
            width: 32,
            height: 24,
            boundary_mode: BoundaryMode::Free,
        };
        let planar_open = Topology::PlanarGrid2D {
            width: 32,
            height: 24,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let t_t2p = build_axis_tables(torus, planar_free, p0, p0, None);
        assert!(t_t2p.identity_coords);
        assert!(!t_t2p.no_seam_dirty);

        let t_f2o = build_axis_tables(planar_free, planar_open, p0, p0, None);
        assert!(t_f2o.identity_coords);
        assert!(!t_f2o.no_seam_dirty);

        let p_shifted = WindowPlacement::from_origin(32, 24, 5, 3);
        let t_shifted = build_axis_tables(torus, torus, p0, p_shifted, None);
        assert!(!t_shifted.identity_coords);

        let cropped = Topology::PlanarGrid2D {
            width: 24,
            height: 20,
            boundary_mode: BoundaryMode::Free,
        };
        let t_cropped = build_axis_tables(torus, cropped, p0, p0, None);
        assert!(!t_cropped.identity_coords);
    }

    #[test]
    fn enforce_warm_tile_cuts_cascading_nested_blossom_matches_reference() {
        let w = 16u32;
        let h = 8u32;
        let n = (w * h) as usize;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let p0 = WindowPlacement::from_origin(w, h, 0, 0);
        let tables = build_axis_tables(topo, topo, p0, p0, None);

        let mut owner = vec![NONE_U32; n];
        let mut frozen_excess = vec![0i32; n];
        owner[(2 * w + 7) as usize] = 8;
        owner[(2 * w + 8) as usize] = 8;
        owner[(4 * w + 7) as usize] = 5;
        owner[(4 * w + 8) as usize] = 6;
        owner[(6 * w + 2) as usize] = 4;
        frozen_excess[(4 * w + 7) as usize] = 0;
        frozen_excess[(4 * w + 8) as usize] = 0;

        let snap = WarmArenaSnapshot {
            width: w,
            height: h,
            num_defects: 5,
            total_pairs: 0,
            owner,
            source_leaf: vec![NONE_U32; n],
            vert_next: vec![NONE_U32; n],
            frozen_excess,
            leaf_node: vec![
                2 * w + 6,
                4 * w + 6,
                4 * w + 9,
                6 * w + 1,
                6 * w + 2,
                BLOSSOM_TAG,
                BLOSSOM_TAG | 1,
                BLOSSOM_TAG | 2,
                BLOSSOM_TAG | 3,
            ],
            parent_blossom: vec![9, 6, 7, 8, 8, 9, 9, 9, 0],
            state: vec![STATE_FROZEN; 9],
            radius_offset: vec![1, 1, 1, 1, 1, 1, 1, 1, 2],
            owned_head: vec![NONE_U32; 9],
            match_region: vec![NONE_U32; 9],
            compact_blossom_meta: vec![
                CompactBlossomMeta {
                    start: 0,
                    len: 1,
                    match_my_leaf: NONE_U32,
                },
                CompactBlossomMeta {
                    start: 1,
                    len: 1,
                    match_my_leaf: NONE_U32,
                },
                CompactBlossomMeta {
                    start: 2,
                    len: 2,
                    match_my_leaf: NONE_U32,
                },
                CompactBlossomMeta {
                    start: 4,
                    len: 3,
                    match_my_leaf: NONE_U32,
                },
            ],
            blossom_children_pool: vec![1, 2, 3, 4, 0, 5, 6],
            blossom_edges_pool: vec![
                (1, 1),
                (2, 2),
                (3, 4),
                (4, 3),
                (0, 1),
                (1, 2),
                (2, 0),
            ],
            edge_weights: None,
        };

        let mut partner = vec![NONE_U32; 9];
        partner[5] = 6;
        partner[6] = 5;

        let x_cuts = [0u32, 8, 16];
        let y_cuts = [0u32, 8];

        let mut peel = vec![0u8; 9];
        let mut worklist = Vec::new();
        enforce_warm_tile_cuts::<false, true>(
            &grid,
            None,
            &snap,
            &tables,
            &partner,
            &x_cuts,
            &y_cuts,
            &mut peel,
            &mut worklist,
        );

        assert_eq!(peel[8], 1);
        assert_eq!(peel[0], 1);
        assert_eq!(peel[1], 1);
        assert_eq!(peel[2], 1);
        assert_eq!(peel[5], 1);
        assert_eq!(peel[6], 1);
        assert_eq!(peel[7], 0);
        assert_eq!(peel[3], 0);
        assert_eq!(peel[4], 0);
    }

    #[test]
    fn warm_start_nested_blossom_sum_above_i32_max_peels_and_reports_overflow() {
        let parent_blossom = [1u32, 2, NONE_U32];
        let state = [STATE_FROZEN; 3];
        let radius_offset = [1_074_774_000i32, 1_074_839_535, 10];
        let peel_none = [0u8; 3];

        let (top, sum) = find_kept_top_and_total_radius(&parent_blossom, &peel_none, &radius_offset, 0);
        assert_eq!(top, 2);
        assert_eq!(sum, 2_149_613_545i64);

        let uf_wide = compute_uf_offsets(&parent_blossom, &state, &radius_offset);
        assert_eq!(uf_wide[0], 2_149_613_535i64);
        assert_eq!(uf_wide[1], 1_074_839_535i64);
        assert_eq!(uf_wide[2], 0i64);

        let parent_enc: Vec<u32> = parent_blossom.iter().map(|&p| encode_opt_region(p)).collect();
        let mut uf_p_enc = vec![0u32; 3];
        let mut uf_o = vec![0i32; 3];
        assert_eq!(
            compress_uf_forest_encoded_into(
                &parent_enc,
                &state,
                &radius_offset,
                &mut uf_p_enc,
                &mut uf_o,
            ),
            Err(WarpError::WeightOverflow)
        );

        let w = 16u32;
        let h = 8u32;
        let n = (w * h) as usize;
        let topo = Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let p0 = WindowPlacement::from_origin(w, h, 0, 0);
        let tables = build_axis_tables(topo, topo, p0, p0, None);
        let mut owner = vec![NONE_U32; n];
        let mut frozen_excess = vec![0i32; n];
        owner[(2 * w + 7) as usize] = 0;
        frozen_excess[(2 * w + 7) as usize] = 0;
        let snap = WarmArenaSnapshot {
            width: w,
            height: h,
            num_defects: 3,
            total_pairs: 0,
            owner,
            source_leaf: vec![NONE_U32; n],
            vert_next: vec![NONE_U32; n],
            frozen_excess,
            leaf_node: vec![
                2 * w + 7,
                2 * w + 6,
                2 * w + 5,
                BLOSSOM_TAG,
                BLOSSOM_TAG | 1,
            ],
            parent_blossom: vec![4, 4, 4, 5, 0],
            state: vec![STATE_FROZEN; 5],
            radius_offset: vec![1_074_774_000, 1, 1, 1_074_839_535, 10],
            owned_head: vec![NONE_U32; 5],
            match_region: vec![NONE_U32; 5],
            compact_blossom_meta: vec![
                CompactBlossomMeta {
                    start: 0,
                    len: 3,
                    match_my_leaf: NONE_U32,
                },
                CompactBlossomMeta {
                    start: 3,
                    len: 1,
                    match_my_leaf: NONE_U32,
                },
            ],
            blossom_children_pool: vec![0, 1, 2, 3],
            blossom_edges_pool: vec![(0, 1), (1, 2), (2, 0), (0, 0)],
            edge_weights: None,
        };
        let partner = vec![NONE_U32; 5];
        let x_cuts = [0u32, 8, 16];
        let y_cuts = [0u32, 8];
        let mut peel = vec![0u8; 5];
        let mut worklist = Vec::new();
        enforce_warm_tile_cuts::<false, true>(
            &grid,
            None,
            &snap,
            &tables,
            &partner,
            &x_cuts,
            &y_cuts,
            &mut peel,
            &mut worklist,
        );
        assert_eq!(peel[0], 1);
        assert_eq!(peel[3], 1);
        assert_eq!(peel[4], 1);
    }

    #[test]
    fn warm_snapshot_is_blossom_and_is_leaf_reject_dead_none_u32_region() {
        let snap = WarmArenaSnapshot {
            width: 4,
            height: 4,
            num_defects: 1,
            total_pairs: 0,
            owner: vec![NONE_U32; 16],
            source_leaf: vec![0; 16],
            vert_next: vec![NONE_U32; 16],
            frozen_excess: vec![0; 16],
            leaf_node: vec![0, BLOSSOM_TAG, BLOSSOM_TAG | 5, NONE_U32],
            parent_blossom: vec![0; 4],
            state: vec![STATE_FROZEN, STATE_FROZEN, STATE_FROZEN, STATE_DEAD],
            radius_offset: vec![0; 4],
            owned_head: vec![NONE_U32; 4],
            match_region: vec![NONE_U32; 4],
            compact_blossom_meta: Vec::new(),
            blossom_children_pool: Vec::new(),
            blossom_edges_pool: Vec::new(),
            edge_weights: None,
        };
        assert!(snap.is_leaf(0));
        assert!(!snap.is_blossom(0));
        assert!(!snap.is_leaf(1));
        assert!(snap.is_blossom(1));
        assert!(!snap.is_leaf(2));
        assert!(snap.is_blossom(2));
        assert!(!snap.is_leaf(3));
        assert!(!snap.is_blossom(3));
    }

    #[test]
    fn from_solver_arena_returns_weight_overflow_instead_of_panicking() {
        let mut arena = SolverArena::new(4, 16);
        let r0 = arena.push_region(0, STATE_FROZEN, i32::MAX, 0, NONE_U32);
        let _r1 = arena.push_region(1, STATE_FROZEN, 0, 1, NONE_U32);
        let _b = arena.push_region(NONE_U32, STATE_FROZEN, 0, NONE_U32, NONE_U32);
        arena.num_defects = 2;
        arena.parent_blossom[r0 as usize] = 2;
        arena.owner[0] = r0;
        arena.frozen_excess[0] = i32::MIN;
        let res = WarmArenaSnapshot::from_solver_arena(&arena, 4, 1, None);
        assert_eq!(res.unwrap_err(), WarpError::WeightOverflow);
    }

    #[test]
    fn warm_root_releases_uf_buffers_before_extraction() {
        let topo = Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: BoundaryMode::Free,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");
        let cfg = SolverConfig {
            parallel_threads: 1,
            ..SolverConfig::default()
        };
        let mut solver =
            WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");
        let defs0 = [NodeId(0), NodeId(2), NodeId(20), NodeId(22)];
        let (_, warm) = solver.solve_with_warm_state(&defs0, None).expect("warm");

        let defs1 = [NodeId(0), NodeId(2), NodeId(20), NodeId(30)];
        let mut tables = build_axis_tables(
            topo,
            topo,
            WindowPlacement::from_origin(8, 8, 0, 0),
            WindowPlacement::from_origin(8, 8, 0, 0),
            None,
        );
        let old_n_reg = warm.snapshot.state.len();
        let mut peel = vec![0u8; old_n_reg];
        peel[2] = 1;
        peel[3] = 1;
        let mut old_to_new_reg = vec![NONE_U32; old_n_reg];
        let mut kept = 0u32;
        for (r, slot) in old_to_new_reg.iter_mut().enumerate().take(old_n_reg) {
            if warm.snapshot.state[r] != STATE_DEAD && peel[r] == 0 {
                *slot = kept;
                kept += 1;
            }
        }
        let mut warm_input = WarmInput::Borrowed(&warm);
        let mut arena = solve_warm_single_tile::<false, false, true>(
            &grid,
            &cfg,
            None,
            &mut warm_input,
            std::mem::replace(&mut tables, build_axis_tables(
                topo,
                topo,
                WindowPlacement::from_origin(8, 8, 0, 0),
                WindowPlacement::from_origin(8, 8, 0, 0),
                None,
            )),
            peel,
            old_to_new_reg,
            kept,
            &defs1,
            2,
        )
        .expect("single tile");
        arena.finalize_radius_offsets().expect("finalize");
        arena.release_solver_only_buffers(true);
        assert_eq!(arena.uf_parent.capacity(), 0);
        assert_eq!(arena.uf_offset.capacity(), 0);
        let (pairs, total_weight, _) =
            extract_matching_tiled::<false, true>(&grid, &arena, None).expect("extract");
        assert_eq!(pairs.len(), 2);
        let dual_obj = compute_dual_objective_2x_tiled(&arena);
        let cert = build_dual_certificate_tiled(&arena, 64, total_weight, dual_obj);
        assert_eq!(cert.primal_weight, total_weight);
        let _snap = WarmArenaSnapshot::from_tile_arena(arena, None);
    }

    #[test]
    fn choose_warm_tile_grid_clamps_explicit_grid_to_u16_max() {
        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((u16::MAX as u32 + 2, 1)),
            ..SolverConfig::default()
        };
        let (tx, ty) = choose_warm_tile_grid(1_048_592, 64, 1_000, &cfg);
        assert_eq!(tx, u16::MAX as u32);
        assert_eq!(ty, 1);
    }
}
