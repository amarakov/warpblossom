use crate::arena::{
    ensure_bounded_push_cap, SolverArena, BOUNDARY_SENTINEL, NONE_U32, STATE_DEAD, STATE_FROZEN,
    STATE_MINUS, STATE_PLUS,
};
use crate::bucket_queue::{normalize_radix, CircularBucketQueue};
use crate::grid::{
    ImplicitGrid, DIR_BOUNDARY, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP, MAX_EDGE_EVENT_NODES,
};
use crate::prematch::prematch_distance_1;
use crate::radix_heap::RadixHeap;
use crate::traits::DualGridMetric;
use crate::types::{
    BlossomDualEntry, BlossomId, DualCertificate, GridEdgeWeights, MatchedPair, MatchingSolution,
    NodeId, SolveStats, SolverConfig, WarpError, WeightMode,
};
use crate::warm_start::WarmArenaSnapshot;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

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
const fn pack_edge_event(u: u32, dir: u8) -> u32 {
    debug_assert!(u < MAX_EDGE_EVENT_NODES && dir <= DIR_BOUNDARY);
    (u << 3) | (dir as u32)
}

#[inline]
const fn unpack_edge_event(packed: u32) -> (u32, u8) {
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

#[inline]
fn checked_event_time_i64(time: i32, dt: i64) -> Result<i32, WarpError> {
    if dt < 0 {
        return Err(WarpError::WeightOverflow);
    }
    let next = i64::from(time)
        .checked_add(dt)
        .ok_or(WarpError::WeightOverflow)?;
    i32::try_from(next).map_err(|_| WarpError::WeightOverflow)
}

#[derive(Default)]
struct SerialWideOffsets {
    radius_offset: Vec<i64>,
    frozen_excess: Vec<i64>,
}

impl SerialWideOffsets {
    #[inline]
    fn materialize_radius(&mut self, arena: &SolverArena) {
        if self.radius_offset.is_empty() {
            self.radius_offset = arena.radius_offset.iter().map(|&v| i64::from(v)).collect();
        }
    }

    #[inline]
    fn materialize_frozen(&mut self, arena: &SolverArena) {
        if self.frozen_excess.is_empty() {
            self.frozen_excess = arena.frozen_excess.iter().map(|&v| i64::from(v)).collect();
        }
    }

    #[inline]
    fn radius_offset_of(&self, arena: &SolverArena, r: usize) -> i64 {
        if self.radius_offset.is_empty() {
            i64::from(arena.radius_offset[r])
        } else {
            self.radius_offset[r]
        }
    }

    #[inline]
    fn set_radius_offset(&mut self, arena: &mut SolverArena, r: usize, val: i64) {
        if !self.radius_offset.is_empty() {
            if r >= self.radius_offset.len() {
                self.radius_offset.resize(arena.radius_offset.len(), 0);
            }
            self.radius_offset[r] = val;
            if let Ok(v32) = i32::try_from(val) {
                arena.radius_offset[r] = v32;
            }
        } else if let Ok(v32) = i32::try_from(val) {
            arena.radius_offset[r] = v32;
        } else {
            self.materialize_radius(arena);
            self.radius_offset[r] = val;
        }
    }

    #[inline]
    fn on_alloc_region(&mut self, arena: &SolverArena, r: u32, init_off: i64) {
        if !self.radius_offset.is_empty() {
            let ri = r as usize;
            if ri >= self.radius_offset.len() {
                self.radius_offset.resize(arena.radius_offset.len(), 0);
            }
            self.radius_offset[ri] = init_off;
        }
    }

    #[inline]
    fn frozen_excess_of(&self, arena: &SolverArena, v: usize) -> i64 {
        if self.frozen_excess.is_empty() {
            i64::from(arena.frozen_excess[v])
        } else {
            self.frozen_excess[v]
        }
    }

    #[inline]
    fn set_frozen_excess(&mut self, arena: &mut SolverArena, v: usize, val: i64) {
        if !self.frozen_excess.is_empty() {
            self.frozen_excess[v] = val;
            if let Ok(v32) = i32::try_from(val) {
                arena.frozen_excess[v] = v32;
            }
        } else if let Ok(v32) = i32::try_from(val) {
            arena.frozen_excess[v] = v32;
        } else {
            self.materialize_frozen(arena);
            self.frozen_excess[v] = val;
        }
    }

    #[inline]
    fn add_frozen_excess(
        &mut self,
        arena: &mut SolverArena,
        v: usize,
        delta: i64,
    ) -> Result<(), WarpError> {
        let next = self
            .frozen_excess_of(arena, v)
            .checked_add(delta)
            .ok_or(WarpError::WeightOverflow)?;
        self.set_frozen_excess(arena, v, next);
        Ok(())
    }

    #[inline]
    fn current_radius(&self, arena: &SolverArena, r: u32, time: i32) -> Result<i64, WarpError> {
        let ri = r as usize;
        let off = self.radius_offset_of(arena, ri);
        let t = i64::from(time);
        match arena.state[ri] {
            STATE_PLUS => off.checked_add(t).ok_or(WarpError::WeightOverflow),
            STATE_MINUS => off.checked_sub(t).ok_or(WarpError::WeightOverflow),
            _ => Ok(off),
        }
    }

    #[inline]
    fn vertex_excess(&self, arena: &SolverArena, v: u32, time: i32) -> Result<i64, WarpError> {
        let vi = v as usize;
        let top = arena.top_owner[vi].wrapping_sub(1);
        if top == NONE_U32 {
            return Ok(0);
        }
        let rad = self.current_radius(arena, top, time)?;
        self.frozen_excess_of(arena, vi)
            .checked_add(rad)
            .ok_or(WarpError::WeightOverflow)
    }

    #[inline]
    fn set_region_state(
        &mut self,
        arena: &mut SolverArena,
        r: u32,
        new_state: u8,
        time: i32,
    ) -> Result<(), WarpError> {
        let ri = r as usize;
        let cur_r = self.current_radius(arena, r, time)?;
        let t = i64::from(time);
        let new_off = match new_state {
            STATE_PLUS => cur_r.checked_sub(t).ok_or(WarpError::WeightOverflow)?,
            STATE_MINUS => cur_r.checked_add(t).ok_or(WarpError::WeightOverflow)?,
            _ => cur_r,
        };
        arena.state[ri] = new_state;
        self.set_radius_offset(arena, ri, new_off);
        arena.shrink_gen[ri] = arena.shrink_gen[ri].wrapping_add(1);
        Ok(())
    }

    fn finalize_into_arena(&self, arena: &mut SolverArena) -> Result<(), WarpError> {
        if !self.radius_offset.is_empty() {
            for r in 0..arena.state.len() {
                if arena.state[r] == STATE_DEAD {
                    arena.radius_offset[r] = 0;
                } else {
                    arena.radius_offset[r] = i32::try_from(self.radius_offset[r])
                        .map_err(|_| WarpError::WeightOverflow)?;
                }
            }
        }
        if !self.frozen_excess.is_empty() {
            for r in 0..arena.state.len() {
                if arena.state[r] == STATE_DEAD {
                    continue;
                }
                let mut v = arena.owned_head[r];
                while v != NONE_U32 {
                    let vi = v as usize;
                    arena.frozen_excess[vi] = i32::try_from(self.frozen_excess[vi])
                        .map_err(|_| WarpError::WeightOverflow)?;
                    v = arena.vert_next[vi];
                }
            }
        }
        Ok(())
    }
}

pub fn solve_serial(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    arena: &mut SolverArena,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
) -> Result<(MatchingSolution, Option<DualCertificate>), WarpError> {
    let (sol, cert, _) = solve_serial_inner(
        grid,
        weight_mode,
        config,
        arena,
        defects,
        edge_weights,
        build_certificate,
        false,
    )?;
    Ok((sol, cert))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_serial_inner(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    config: &SolverConfig,
    arena: &mut SolverArena,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    build_warm_snapshot: bool,
) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError> {
    if grid.num_nodes() > MAX_EDGE_EVENT_NODES {
        return Err(WarpError::InvalidDimensions);
    }
    let n_nodes = grid.num_nodes() as usize;
    let req_len = arena.num_nodes;
    if req_len < n_nodes
        || arena.top_owner.len() < req_len
        || arena.owner.len() < req_len
        || arena.source_leaf.len() < req_len
        || arena.vert_next.len() < req_len
        || arena.frozen_excess.len() < req_len
        || arena.defect_region.len() < req_len
    {
        return Err(WarpError::InvalidDimensions);
    }
    grid.validate_edge_weights(weight_mode, edge_weights)?;
    let is_torus = grid.is_torus();
    let open_boundary = grid.has_open_boundary();
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => solve_serial_typed::<true, false, true>(
            grid,
            config,
            arena,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, false, true) => solve_serial_typed::<false, false, true>(
            grid,
            config,
            arena,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, true, true) => solve_serial_typed::<false, true, true>(
            grid,
            config,
            arena,
            defects,
            None,
            build_certificate,
            build_warm_snapshot,
        ),
        (true, false, false) => solve_serial_typed::<true, false, false>(
            grid,
            config,
            arena,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, false, false) => solve_serial_typed::<false, false, false>(
            grid,
            config,
            arena,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (false, true, false) => solve_serial_typed::<false, true, false>(
            grid,
            config,
            arena,
            defects,
            edge_weights,
            build_certificate,
            build_warm_snapshot,
        ),
        (true, true, _) => Err(WarpError::InvalidDimensions),
    }
}

fn solve_serial_typed<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    config: &SolverConfig,
    arena: &mut SolverArena,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    build_certificate: bool,
    build_warm_snapshot: bool,
) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError> {
    let start_instant = Instant::now();
    arena.clear_previous_solve();
    let desired_edge_radix = if UNIT_WEIGHT {
        4
    } else {
        normalize_radix(config.bucket_queue_radix)
    };
    if arena.edge_queue.radix() != desired_edge_radix {
        arena.edge_queue = CircularBucketQueue::new(desired_edge_radix);
    }

    let n_nodes = grid.num_nodes();
    if !OPEN_BOUNDARY && (defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    let n_def = defects.len();
    if n_def == 0 {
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
                grid.width(),
                grid.height(),
                if UNIT_WEIGHT { None } else { edge_weights },
            ))
        } else {
            None
        };
        return Ok((sol, cert, snap));
    }

    for &d in defects {
        if d.0 >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
    }

    let reserve_def = n_def.min(n_nodes as usize);
    arena.reserve_regions(reserve_def.saturating_add(reserve_def / 8));
    for (idx, &d) in defects.iter().enumerate() {
        let di = d.0 as usize;
        if arena.defect_region[di] != NONE_U32 {
            arena.clear_previous_solve();
            return Err(WarpError::DuplicateDefect);
        }
        let r = idx as u32;
        arena.defect_region[di] = r;
        arena.push_region(d.0, STATE_PLUS, 0, d.0, NONE_U32);
        arena.set_top_owner(d.0, r);
        arena.owner[di] = r;
        arena.source_leaf[di] = r;
        arena.vert_next[di] = NONE_U32;
        debug_assert_eq!(arena.frozen_excess[di], 0);
        arena.num_defects = r + 1;
    }

    let mut stats = SolveStats {
        num_nodes: n_nodes,
        num_defects: n_def as u32,
        ..SolveStats::default()
    };

    if UNIT_WEIGHT && config.enable_dist1_prematch {
        stats.dist1_prematched_pairs = prematch_distance_1::<IS_TORUS>(grid, arena);
    }

    let unmatched_count = arena.match_region[..n_def]
        .iter()
        .filter(|&&m| m == NONE_U32)
        .count();
    if arena.tree_root_region.capacity() < unmatched_count {
        arena.tree_root_region.reserve_exact(unmatched_count);
    }
    if arena.tree_head.capacity() < unmatched_count {
        arena.tree_head.reserve_exact(unmatched_count);
    }
    if arena.active_tree_ids.capacity() < unmatched_count {
        arena.active_tree_ids.reserve_exact(unmatched_count);
    }

    let mut unmatched_trees = 0u32;
    for r in 0..(n_def as u32) {
        if arena.match_region[r as usize] == NONE_U32 {
            let tid = arena.register_tree(r);
            arena.tree_id[r as usize] = tid;
            arena.add_to_tree_list(tid, r);
            unmatched_trees += 1;
        }
    }

    let mut wide = SerialWideOffsets::default();
    let mut time = 0i32;
    for r in 0..(n_def as u32) {
        if arena.state[r as usize] == STATE_PLUS {
            let u = arena.leaf_node[r as usize];
            schedule_outgoing_vertex::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                &wide,
                edge_weights,
                u,
                time,
            )?;
        }
    }

    while unmatched_trees > 0 {
        let t_edge = arena.edge_queue.peek_next_time(time);
        let t_shrink = arena.shrink_queue.peek_next_time(time);
        let next_t = match (t_edge, t_shrink) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(WarpError::CertificateInvalid),
        };
        time = next_t;
        arena.edge_queue.advance_to(time);
        arena.shrink_queue.advance_to(time);

        while unmatched_trees > 0 {
            if let Some(packed) = arena.shrink_queue.pop_at(time) {
                handle_shrink_event::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    arena,
                    &mut wide,
                    edge_weights,
                    packed,
                    time,
                    &mut stats,
                )?;
                if arena.should_gc_dead_blossoms() {
                    arena.gc_dead_blossoms();
                }
            } else if let Some(packed) = arena.edge_queue.pop_at(time) {
                handle_edge_event::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                    grid,
                    arena,
                    &mut wide,
                    edge_weights,
                    packed,
                    time,
                    &mut unmatched_trees,
                    &mut stats,
                )?;
            } else {
                break;
            }
        }
    }

    wide.finalize_into_arena(arena)?;
    let (pairs, total_weight, homology_winding) =
        extract_matching::<IS_TORUS, UNIT_WEIGHT>(grid, arena, edge_weights)?;
    let dual_objective_2x = compute_dual_objective_2x(arena);
    stats.elapsed_ns = start_instant.elapsed().as_nanos() as u64;

    let sol = MatchingSolution {
        total_weight,
        dual_objective_2x,
        pairs,
        homology_winding,
        stats,
    };

    let cert = if build_certificate {
        Some(build_dual_certificate(arena, n_nodes as usize, total_weight, dual_objective_2x))
    } else {
        None
    };

    let snap = if build_warm_snapshot {
        Some(WarmArenaSnapshot::from_solver_arena(
            arena,
            grid.width(),
            grid.height(),
            if UNIT_WEIGHT { None } else { edge_weights },
        ))
    } else {
        None
    };

    Ok((sol, cert, snap))
}

#[inline]
fn schedule_outgoing_vertex<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    u: u32,
    time: i32,
) -> Result<(), WarpError> {
    let ru = arena.top_owner_of(u);
    debug_assert!(ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS);
    let ex_u = wide.vertex_excess(arena, u, time)?;

    for dir in 0..4u8 {
        if let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
            let rv = arena.top_owner_of(v);
            if rv == ru {
                continue;
            }
            let w_2x = i64::from(grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, dir, edge_weights));
            if rv == NONE_U32 {
                let dt = w_2x.checked_sub(ex_u).ok_or(WarpError::WeightOverflow)?;
                debug_assert!(dt >= 0);
                let when = checked_event_time_i64(time, dt)?;
                arena.edge_queue.push(when, pack_edge_event(u, dir));
            } else {
                let sv = arena.state[rv as usize];
                if sv == STATE_FROZEN {
                    let ex_v = wide.vertex_excess(arena, v, time)?;
                    let dt = w_2x
                        .checked_sub(ex_u)
                        .and_then(|x| x.checked_sub(ex_v))
                        .ok_or(WarpError::WeightOverflow)?;
                    debug_assert!(dt >= 0);
                    let when = checked_event_time_i64(time, dt)?;
                    arena.edge_queue.push(when, pack_edge_event(u, dir));
                } else if sv == STATE_PLUS {
                    let ex_v = wide.vertex_excess(arena, v, time)?;
                    let slack = w_2x
                        .checked_sub(ex_u)
                        .and_then(|x| x.checked_sub(ex_v))
                        .ok_or(WarpError::WeightOverflow)?;
                    debug_assert!(slack >= 0 && (slack & 1) == 0);
                    let when = checked_event_time_i64(time, slack >> 1)?;
                    arena.edge_queue.push(when, pack_edge_event(u, dir));
                }
            }
        }
    }

    if OPEN_BOUNDARY && grid.is_perimeter(u) {
        let w_2x =
            i64::from(grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, DIR_BOUNDARY, edge_weights));
        let dt = w_2x.checked_sub(ex_u).ok_or(WarpError::WeightOverflow)?;
        debug_assert!(dt >= 0);
        let when = checked_event_time_i64(time, dt)?;
        arena
            .edge_queue
            .push(when, pack_edge_event(u, DIR_BOUNDARY));
    }
    Ok(())
}

fn schedule_region_as_plus<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    root_r: u32,
    time: i32,
) -> Result<(), WarpError> {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            schedule_outgoing_vertex::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                wide,
                edge_weights,
                v,
                time,
            )?;
            v = arena.vert_next[v as usize];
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

fn notify_plus_neighbors_of_frozen_region<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    root_r: u32,
    time: i32,
) -> Result<(), WarpError> {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let ex_v = wide.vertex_excess(arena, v, time)?;
            for dir in 0..4u8 {
                if let Some(u) = grid.neighbor_dir::<IS_TORUS>(v, dir) {
                    let ru = arena.top_owner_of(u);
                    if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                        let ex_u = wide.vertex_excess(arena, u, time)?;
                        let opp = opposite_dir(dir);
                        let w_2x = i64::from(grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(
                            u,
                            opp,
                            edge_weights,
                        ));
                        let dt = w_2x
                            .checked_sub(ex_u)
                            .and_then(|x| x.checked_sub(ex_v))
                            .ok_or(WarpError::WeightOverflow)?;
                        debug_assert!(dt >= 0);
                        let when = checked_event_time_i64(time, dt)?;
                        arena.edge_queue.push(when, pack_edge_event(u, opp));
                    }
                }
            }
            v = arena.vert_next[v as usize];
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

#[inline]
fn schedule_shrink_event(
    arena: &mut SolverArena,
    wide: &SerialWideOffsets,
    r: u32,
    time: i32,
) -> Result<(), WarpError> {
    let ri = r as usize;
    debug_assert_eq!(arena.state[ri], STATE_MINUS);
    let head = arena.owned_head[ri];
    let dt = if head != NONE_U32 && head != arena.leaf_node[ri] {
        wide.vertex_excess(arena, head, time)?
    } else {
        wide.current_radius(arena, r, time)?
    };
    debug_assert!(dt >= 0);
    let gen = arena.shrink_gen[ri];
    let when = checked_event_time_i64(time, dt)?;
    arena.shrink_queue.push(when, pack_shrink_event(r, gen));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_shrink_event<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    packed: u64,
    time: i32,
    stats: &mut SolveStats,
) -> Result<(), WarpError> {
    let (r, gen) = unpack_shrink_event(packed);
    let ri = r as usize;
    if ri >= arena.state.len()
        || arena.shrink_gen[ri] != gen
        || arena.state[ri] != STATE_MINUS
        || arena.parent_blossom[ri] != NONE_U32
    {
        return Ok(());
    }

    let head = arena.owned_head[ri];
    if head != NONE_U32 && head != arena.leaf_node[ri] {
        debug_assert_eq!(wide.vertex_excess(arena, head, time).expect("ex"), 0);
        let hi = head as usize;
        arena.owned_head[ri] = arena.vert_next[hi];
        arena.vert_next[hi] = 0;
        arena.set_top_owner(head, NONE_U32);
        arena.owner[hi] = NONE_U32;
        arena.source_leaf[hi] = 0;
        wide.set_frozen_excess(arena, hi, 0);

        for dir in 0..4u8 {
            if let Some(u) = grid.neighbor_dir::<IS_TORUS>(head, dir) {
                let ru = arena.top_owner_of(u);
                if ru != NONE_U32 && arena.state[ru as usize] == STATE_PLUS {
                    let ex_u = wide.vertex_excess(arena, u, time)?;
                    let opp = opposite_dir(dir);
                    let w_2x = i64::from(grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(
                        u,
                        opp,
                        edge_weights,
                    ));
                    let dt = w_2x.checked_sub(ex_u).ok_or(WarpError::WeightOverflow)?;
                    debug_assert!(dt >= 0);
                    let when = checked_event_time_i64(time, dt)?;
                    arena.edge_queue.push(when, pack_edge_event(u, opp));
                }
            }
        }

        arena.shrink_gen[ri] = arena.shrink_gen[ri].wrapping_add(1);
        schedule_shrink_event(arena, wide, r, time)?;
        return Ok(());
    }

    debug_assert_eq!(wide.current_radius(arena, r, time).expect("r"), 0);
    if r >= arena.num_defects {
        expand_blossom::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            r,
            time,
        )?;
        stats.blossoms_expanded += 1;
    } else {
        let u_reg = arena.match_region[ri];
        let w_reg = arena.tree_parent_top(r);
        let leaf_u = arena.match_peer_leaf[ri];
        let leaf_w = arena.parent_peer_leaf[ri];
        shrink_blossom::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            u_reg,
            w_reg,
            leaf_u,
            leaf_w,
            time,
        )?;
        stats.blossoms_created += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_edge_event<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    packed: u32,
    time: i32,
    unmatched_trees: &mut u32,
    stats: &mut SolveStats,
) -> Result<(), WarpError> {
    let (u, dir) = unpack_edge_event(packed);
    let ui = u as usize;
    let ru = arena.top_owner_of(u);
    if ru == NONE_U32 || arena.state[ru as usize] != STATE_PLUS {
        return Ok(());
    }

    let ex_u = wide.vertex_excess(arena, u, time)?;
    let w_2x = i64::from(grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, dir, edge_weights));

    if OPEN_BOUNDARY && dir == DIR_BOUNDARY {
        if ex_u < w_2x {
            let when = checked_event_time_i64(time, w_2x - ex_u)?;
            arena
                .edge_queue
                .push(when, pack_edge_event(u, DIR_BOUNDARY));
            return Ok(());
        }
        debug_assert_eq!(ex_u, w_2x);
        let leaf_u = arena.source_leaf[ui];
        *unmatched_trees -= 1;
        augment_to_boundary::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            ru,
            leaf_u,
            time,
            *unmatched_trees > 0,
        )?;
        stats.augmentations += 1;
        return Ok(());
    }

    let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) else {
        return Ok(());
    };
    let vi = v as usize;
    let rv = arena.top_owner_of(v);
    if rv == ru {
        return Ok(());
    }

    if rv == NONE_U32 {
        if ex_u < w_2x {
            let when = checked_event_time_i64(time, w_2x - ex_u)?;
            arena.edge_queue.push(when, pack_edge_event(u, dir));
            return Ok(());
        }
        debug_assert_eq!(ex_u, w_2x);
        let cur_r = wide.current_radius(arena, ru, time)?;
        arena.set_top_owner(v, ru);
        arena.owner[vi] = ru;
        arena.source_leaf[vi] = arena.source_leaf[ui];
        wide.set_frozen_excess(arena, vi, -cur_r);
        arena.vert_next[vi] = arena.owned_head[ru as usize];
        arena.owned_head[ru as usize] = v;
        schedule_outgoing_vertex::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            v,
            time,
        )?;
        return Ok(());
    }

    let sv = arena.state[rv as usize];
    if sv == STATE_MINUS {
        return Ok(());
    }

    let ex_v = wide.vertex_excess(arena, v, time)?;
    let slack = w_2x
        .checked_sub(ex_u)
        .and_then(|x| x.checked_sub(ex_v))
        .ok_or(WarpError::WeightOverflow)?;
    if slack > 0 {
        if sv == STATE_FROZEN {
            let when = checked_event_time_i64(time, slack)?;
            arena.edge_queue.push(when, pack_edge_event(u, dir));
        } else {
            debug_assert_eq!(slack & 1, 0);
            let when = checked_event_time_i64(time, slack >> 1)?;
            arena.edge_queue.push(when, pack_edge_event(u, dir));
        }
        return Ok(());
    }
    debug_assert_eq!(
        slack, 0,
        "slack violation at time={} u={} (ru={}, ex_u={}) v={} (rv={}, sv={}, ex_v={}) w_2x={}",
        time, u, ru, ex_u, v, rv, sv, ex_v, w_2x
    );

    let leaf_u = arena.source_leaf[ui];
    let leaf_v = arena.source_leaf[vi];

    if sv == STATE_FROZEN {
        if OPEN_BOUNDARY && arena.match_region[rv as usize] == BOUNDARY_SENTINEL {
            *unmatched_trees -= 1;
            augment_into_boundary_matched::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                wide,
                edge_weights,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
                *unmatched_trees > 0,
            )?;
            stats.augmentations += 1;
        } else {
            grow_tree::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                wide,
                edge_weights,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
            )?;
        }
    } else {
        let tid_u = arena.tree_id[ru as usize];
        let tid_v = arena.tree_id[rv as usize];
        if tid_u != tid_v {
            *unmatched_trees -= 2;
            augment_two_trees::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                wide,
                edge_weights,
                ru,
                leaf_u,
                rv,
                leaf_v,
                time,
                *unmatched_trees > 0,
            )?;
            stats.augmentations += 1;
        } else {
            shrink_blossom::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                arena,
                wide,
                edge_weights,
                ru,
                rv,
                leaf_u,
                leaf_v,
                time,
            )?;
            stats.blossoms_created += 1;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grow_tree<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    plus_r: u32,
    plus_leaf: u32,
    frozen_r: u32,
    frozen_leaf: u32,
    time: i32,
) -> Result<(), WarpError> {
    let tid = arena.tree_id[plus_r as usize];
    let fi = frozen_r as usize;
    let mate_r = arena.match_region[fi];
    debug_assert!(mate_r != NONE_U32 && mate_r != BOUNDARY_SENTINEL);
    let mi = mate_r as usize;

    arena.tree_id[fi] = tid;
    arena.tree_parent[fi] = plus_r;
    arena.parent_my_leaf[fi] = frozen_leaf;
    arena.parent_peer_leaf[fi] = plus_leaf;
    wide.set_region_state(arena, frozen_r, STATE_MINUS, time)?;
    arena.add_to_tree_list(tid, frozen_r);
    schedule_shrink_event(arena, wide, frozen_r, time)?;

    arena.tree_id[mi] = tid;
    arena.tree_parent[mi] = frozen_r;
    arena.parent_my_leaf[mi] = arena.match_my_leaf[mi];
    arena.parent_peer_leaf[mi] = arena.match_peer_leaf[mi];
    wide.set_region_state(arena, mate_r, STATE_PLUS, time)?;
    arena.add_to_tree_list(tid, mate_r);
    schedule_region_as_plus::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
        grid,
        arena,
        wide,
        edge_weights,
        mate_r,
        time,
    )
}

#[inline]
fn rebase_blossom(arena: &mut SolverArena, root_b: u32, root_leaf: u32) {
    if root_b < arena.num_defects {
        return;
    }
    rebase_blossom_slow(arena, root_b, root_leaf);
}

fn rebase_blossom_slow(arena: &mut SolverArena, root_b: u32, root_leaf: u32) {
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
    arena: &mut SolverArena,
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
        rebase_blossom(arena, cur, my_leaf);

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
        rebase_blossom(arena, old_mate, om_leaf);

        new_mate = old_mate;
        my_leaf = np_leaf;
        peer_leaf = om_leaf;
        cur = next_plus;
    }
}

fn freeze_tree_regions(
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    tid: u32,
    time: i32,
    collect_requeue: bool,
) -> Result<(), WarpError> {
    let ti = tid as usize;
    arena.tree_root_region[ti] = NONE_U32;
    let mut cur = arena.tree_head[ti];
    arena.tree_head[ti] = NONE_U32;

    while cur != NONE_U32 {
        let ci = cur as usize;
        if arena.in_tree_list[ci] != tid {
            break;
        }
        let next = arena.tree_next[ci];
        arena.tree_next[ci] = NONE_U32;
        arena.tree_prev[ci] = NONE_U32;
        arena.in_tree_list[ci] = NONE_U32;
        arena.tree_id[ci] = NONE_U32;
        arena.tree_parent[ci] = NONE_U32;
        if arena.parent_blossom[ci] == NONE_U32 && arena.state[ci] != STATE_DEAD {
            wide.set_region_state(arena, cur, STATE_FROZEN, time)?;
            if collect_requeue {
                arena.requeue_regions.push(cur);
            }
        }
        cur = next;
    }
    Ok(())
}

fn notify_requeued_frozen<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    time: i32,
) -> Result<(), WarpError> {
    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let r = arena.requeue_regions[idx];
        notify_plus_neighbors_of_frozen_region::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            r,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn augment_two_trees<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    r1: u32,
    leaf1: u32,
    r2: u32,
    leaf2: u32,
    time: i32,
    has_remaining_trees: bool,
) -> Result<(), WarpError> {
    let tid1 = arena.tree_id[r1 as usize];
    let tid2 = arena.tree_id[r2 as usize];
    augment_tree_path(arena, r1, r2, leaf1, leaf2);
    augment_tree_path(arena, r2, r1, leaf2, leaf1);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, wide, tid1, time, has_remaining_trees)?;
    freeze_tree_regions(arena, wide, tid2, time, has_remaining_trees)?;
    if has_remaining_trees {
        notify_requeued_frozen::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn augment_to_boundary<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    r1: u32,
    leaf1: u32,
    time: i32,
    has_remaining_trees: bool,
) -> Result<(), WarpError> {
    let tid1 = arena.tree_id[r1 as usize];
    augment_tree_path(arena, r1, BOUNDARY_SENTINEL, leaf1, NONE_U32);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, wide, tid1, time, has_remaining_trees)?;
    if has_remaining_trees {
        notify_requeued_frozen::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            time,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn augment_into_boundary_matched<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    r1: u32,
    leaf1: u32,
    rv: u32,
    leaf_v: u32,
    time: i32,
    has_remaining_trees: bool,
) -> Result<(), WarpError> {
    let tid1 = arena.tree_id[r1 as usize];
    let vi = rv as usize;
    arena.match_region[vi] = r1;
    arena.match_my_leaf[vi] = leaf_v;
    arena.match_peer_leaf[vi] = leaf1;
    rebase_blossom(arena, rv, leaf_v);
    augment_tree_path(arena, r1, rv, leaf1, leaf_v);
    arena.requeue_regions.clear();
    freeze_tree_regions(arena, wide, tid1, time, has_remaining_trees)?;
    if has_remaining_trees {
        notify_requeued_frozen::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            time,
        )?;
    }
    Ok(())
}

fn update_subtree_vertices(
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    root_r: u32,
    new_top: u32,
    delta_excess: i64,
) -> Result<(), WarpError> {
    arena.dfs_stack.clear();
    arena.dfs_stack.push(root_r);
    while let Some(r) = arena.dfs_stack.pop() {
        let mut v = arena.owned_head[r as usize];
        while v != NONE_U32 {
            let vi = v as usize;
            arena.set_top_owner(v, new_top);
            wide.add_frozen_excess(arena, vi, delta_excess)?;
            v = arena.vert_next[vi];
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
fn shrink_blossom<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    r1: u32,
    r2: u32,
    leaf1: u32,
    leaf2: u32,
    time: i32,
) -> Result<(), WarpError> {
    let tid = arena.tree_id[r1 as usize];
    debug_assert_eq!(tid, arena.tree_id[r2 as usize]);

    let (epoch_a, epoch_b) = arena.next_lca_epoch_pair();
    let mut cur_a = r1;
    let mut cur_b = r2;
    let lca = loop {
        if cur_a != NONE_U32 {
            let ai = cur_a as usize;
            if arena.lca_stamp[ai] == epoch_b {
                break cur_a;
            }
            arena.lca_stamp[ai] = epoch_a;
            cur_a = arena.tree_parent_top(cur_a);
        }
        if cur_b != NONE_U32 {
            let bi = cur_b as usize;
            if arena.lca_stamp[bi] == epoch_a {
                break cur_b;
            }
            arena.lca_stamp[bi] = epoch_b;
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

    let b = arena.alloc_blossom_region(STATE_PLUS, -time, tid);
    wide.on_alloc_region(arena, b, -i64::from(time));
    let bi = b as usize;

    let pool_start = arena.blossom_children_pool.len() as u32;
    ensure_bounded_push_cap(&mut arena.blossom_children_pool, cycle_len);
    ensure_bounded_push_cap(&mut arena.blossom_edges_pool, cycle_len);
    for i in 0..cycle_len {
        arena.blossom_children_pool.push(arena.new_children[i]);
        arena.blossom_edges_pool.push(arena.new_edges[i]);
    }
    arena.blossom_span[bi] = (pool_start, cycle_len as u32);
    arena.live_pool_entries += cycle_len;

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
        let r_c = wide.current_radius(arena, c, time)?;
        wide.set_region_state(arena, c, STATE_FROZEN, time)?;
        arena.parent_blossom[ci] = b;
        update_subtree_vertices(arena, wide, c, b, r_c)?;
    }

    let n_req = arena.requeue_regions.len();
    for idx in 0..n_req {
        let c = arena.requeue_regions[idx];
        schedule_region_as_plus::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            c,
            time,
        )?;
    }
    Ok(())
}

fn expand_blossom<const IS_TORUS: bool, const OPEN_BOUNDARY: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    edge_weights: Option<&GridEdgeWeights>,
    b: u32,
    time: i32,
) -> Result<(), WarpError> {
    let bi = b as usize;
    let tid = arena.tree_id[bi];
    let par = arena.tree_parent_top(b);
    let par_my_leaf = arena.parent_my_leaf[bi];
    let par_peer_leaf = arena.parent_peer_leaf[bi];
    let mate = arena.match_region[bi];
    let mate_my_leaf = arena.match_my_leaf[bi];
    let mate_peer_leaf = arena.match_peer_leaf[bi];

    debug_assert_eq!(arena.owned_head[bi], NONE_U32);
    wide.set_region_state(arena, b, STATE_DEAD, time)?;
    arena.unlink_from_tree_list(b);
    arena.tree_id[bi] = NONE_U32;
    arena.tree_parent[bi] = NONE_U32;

    let (start, len) = arena.blossom_span[bi];
    arena.blossom_span[bi] = (0, 0);
    arena.live_pool_entries -= len as usize;
    arena.unreclaimed_dead_blossoms += 1;
    arena.unreclaimed_dead_pool_entries += len as usize;
    let s = start as usize;
    let m = len as usize;

    for i in 0..m {
        let c = arena.blossom_children_pool[s + i];
        let ci = c as usize;
        let r_c = wide.radius_offset_of(arena, ci);
        arena.parent_blossom[ci] = NONE_U32;
        update_subtree_vertices(arena, wide, c, c, -r_c)?;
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

    arena.path_a.clear();
    arena.path_b.clear();

    if j == 0 {
        let c0i = c0 as usize;
        arena.tree_id[c0i] = tid;
        arena.tree_parent[c0i] = par;
        arena.parent_my_leaf[c0i] = par_my_leaf;
        arena.parent_peer_leaf[c0i] = par_peer_leaf;
        arena.match_region[c0i] = mate;
        arena.match_my_leaf[c0i] = mate_my_leaf;
        arena.match_peer_leaf[c0i] = mate_peer_leaf;
        wide.set_region_state(arena, c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, wide, c0, time)?;

        let mut i = 1usize;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair(arena, wide, c1, c2, u_leaf, v_leaf, time)?;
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
            wide.set_region_state(arena, minus_c, STATE_MINUS, time)?;
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, wide, minus_c, time)?;

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            wide.set_region_state(arena, plus_c, STATE_PLUS, time)?;
            arena.add_to_tree_list(tid, plus_c);
            arena.path_a.push(plus_c);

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
        wide.set_region_state(arena, c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, wide, c0, time)?;

        let mut i = j + 1;
        while i < m {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair(arena, wide, c1, c2, u_leaf, v_leaf, time)?;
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
            wide.set_region_state(arena, minus_c, STATE_MINUS, time)?;
            arena.add_to_tree_list(tid, minus_c);
            schedule_shrink_event(arena, wide, minus_c, time)?;

            arena.tree_id[pci] = tid;
            arena.tree_parent[pci] = minus_c;
            arena.parent_my_leaf[pci] = p_leaf;
            arena.parent_peer_leaf[pci] = m_leaf;
            arena.match_region[pci] = minus_c;
            arena.match_my_leaf[pci] = p_leaf;
            arena.match_peer_leaf[pci] = m_leaf;
            wide.set_region_state(arena, plus_c, STATE_PLUS, time)?;
            arena.add_to_tree_list(tid, plus_c);
            arena.path_a.push(plus_c);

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
        wide.set_region_state(arena, c0, STATE_MINUS, time)?;
        arena.add_to_tree_list(tid, c0);
        schedule_shrink_event(arena, wide, c0, time)?;

        let mut i = 1usize;
        while i < j {
            let c1 = arena.blossom_children_pool[s + i];
            let c2 = arena.blossom_children_pool[s + i + 1];
            let (u_leaf, v_leaf) = arena.blossom_edges_pool[s + i];
            freeze_expanded_pair(arena, wide, c1, c2, u_leaf, v_leaf, time)?;
            arena.path_b.push(c1);
            arena.path_b.push(c2);
            i += 2;
        }
    }

    let n_plus = arena.path_a.len();
    for idx in 0..n_plus {
        let r = arena.path_a[idx];
        schedule_region_as_plus::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            r,
            time,
        )?;
    }
    let n_frozen = arena.path_b.len();
    for idx in 0..n_frozen {
        let r = arena.path_b[idx];
        notify_plus_neighbors_of_frozen_region::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            arena,
            wide,
            edge_weights,
            r,
            time,
        )?;
    }
    Ok(())
}

#[inline]
fn freeze_expanded_pair(
    arena: &mut SolverArena,
    wide: &mut SerialWideOffsets,
    c1: u32,
    c2: u32,
    u_leaf: u32,
    v_leaf: u32,
    time: i32,
) -> Result<(), WarpError> {
    let i1 = c1 as usize;
    let i2 = c2 as usize;
    arena.unlink_from_tree_list(c1);
    arena.tree_id[i1] = NONE_U32;
    arena.tree_parent[i1] = NONE_U32;
    arena.match_region[i1] = c2;
    arena.match_my_leaf[i1] = u_leaf;
    arena.match_peer_leaf[i1] = v_leaf;
    wide.set_region_state(arena, c1, STATE_FROZEN, time)?;

    arena.unlink_from_tree_list(c2);
    arena.tree_id[i2] = NONE_U32;
    arena.tree_parent[i2] = NONE_U32;
    arena.match_region[i2] = c1;
    arena.match_my_leaf[i2] = v_leaf;
    arena.match_peer_leaf[i2] = u_leaf;
    wide.set_region_state(arena, c2, STATE_FROZEN, time)?;
    Ok(())
}

#[inline]
fn leaf_dual_sum_below_lca(
    arena: &SolverArena,
    leaf_a: u32,
    leaf_b: u32,
    anc_a: &mut Vec<u32>,
) -> i64 {
    debug_assert_ne!(leaf_a, leaf_b);
    let pa = arena.parent_blossom[leaf_a as usize];
    let pb = arena.parent_blossom[leaf_b as usize];
    if pa == pb {
        return i64::from(arena.radius_offset[leaf_a as usize])
            + i64::from(arena.radius_offset[leaf_b as usize]);
    }
    leaf_dual_sum_below_lca_slow(arena, leaf_a, leaf_b, anc_a)
}

fn leaf_dual_sum_below_lca_slow(
    arena: &SolverArena,
    leaf_a: u32,
    leaf_b: u32,
    anc_a: &mut Vec<u32>,
) -> i64 {
    let mut sum = 0i64;
    anc_a.clear();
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
        sum += i64::from(arena.radius_offset[cur_b as usize]);
        cur_b = arena.parent_blossom[cur_b as usize];
    }
    for &r in anc_a.iter() {
        if r == lca {
            break;
        }
        sum += i64::from(arena.radius_offset[r as usize]);
    }
    sum
}

fn leaf_dual_sum_total(arena: &SolverArena, leaf: u32) -> i64 {
    let mut sum = 0i64;
    let mut cur = leaf;
    while cur != NONE_U32 {
        sum += i64::from(arena.radius_offset[cur as usize]);
        cur = arena.parent_blossom[cur as usize];
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn weighted_torus_crossing(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    u: NodeId,
    v: NodeId,
    target_weight: u32,
    dist: &mut Vec<u32>,
    touched: &mut Vec<u32>,
    heap: &mut RadixHeap<u32>,
) -> Result<[bool; 2], WarpError> {
    let w = grid.width();
    let h = grid.height();
    let (uy, ux) = grid.divmod_width(u.0);
    let row_base = uy * w;
    let lx = if ux == 0 { w - 1 } else { ux - 1 };
    let rx = if ux + 1 == w { 0 } else { ux + 1 };
    let uy_n = if uy == 0 { h - 1 } else { uy - 1 };
    let dy_n = if uy + 1 == h { 0 } else { uy + 1 };
    let direct_neighbors = [
        (row_base + lx, DIR_LEFT, [ux == 0, false]),
        (row_base + rx, DIR_RIGHT, [ux + 1 == w, false]),
        (uy_n * w + ux, DIR_UP, [false, uy == 0]),
        (dy_n * w + ux, DIR_DOWN, [false, uy + 1 == h]),
    ];
    for (nx, dir, cross) in direct_neighbors {
        if nx == v.0 {
            let ew = (grid.dir_weight_2x_xy::<true, false>(ux, uy, dir, edge_weights) / 2) as u32;
            if ew == target_weight {
                return Ok(cross);
            }
        }
    }

    let state_count = (grid.num_nodes() as usize) * 4;
    let start_s = u.0 << 2;
    let target_u64 = u64::from(target_weight);

    if target_weight == u32::MAX {
        let mut dist_u64 = vec![u64::MAX; state_count];
        let mut heap_u64: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let start_idx = start_s as usize;
        dist_u64[start_idx] = 0;
        heap_u64.push(Reverse((0, start_idx)));
        while let Some(Reverse((d_cur, s))) = heap_u64.pop() {
            if d_cur > dist_u64[s] {
                continue;
            }
            if d_cur > target_u64 {
                break;
            }
            let node = (s >> 2) as u32;
            let parity = (s & 3) as u8;
            if node == v.0 && d_cur == target_u64 {
                return Ok([(parity & 1) != 0, (parity & 2) != 0]);
            }
            let (y, x) = grid.divmod_width(node);
            let rb = y * w;
            let lx = if x == 0 { w - 1 } else { x - 1 };
            let rx = if x + 1 == w { 0 } else { x + 1 };
            let uyn = if y == 0 { h - 1 } else { y - 1 };
            let dyn_ = if y + 1 == h { 0 } else { y + 1 };
            let neighbors = [
                (rb + lx, DIR_LEFT, u8::from(x == 0)),
                (rb + rx, DIR_RIGHT, u8::from(x + 1 == w)),
                (uyn * w + x, DIR_UP, if y == 0 { 2u8 } else { 0u8 }),
                (dyn_ * w + x, DIR_DOWN, if y + 1 == h { 2u8 } else { 0u8 }),
            ];
            for (nx, dir, p_flip) in neighbors {
                let ew = (grid.dir_weight_2x_xy::<true, false>(x, y, dir, edge_weights) / 2) as u32;
                let nd = d_cur.saturating_add(u64::from(ew));
                if nd <= target_u64 {
                    let ns = ((nx as usize) << 2) | usize::from(parity ^ p_flip);
                    if nd < dist_u64[ns] {
                        dist_u64[ns] = nd;
                        heap_u64.push(Reverse((nd, ns)));
                    }
                }
            }
        }
        return Err(WarpError::CertificateInvalid);
    }

    if dist.is_empty() {
        dist.resize(state_count, u32::MAX);
    }
    heap.clear();
    touched.clear();
    dist[start_s as usize] = 0;
    touched.push(start_s);
    heap.push(0, start_s);

    let mut found: Option<[bool; 2]> = None;
    while let Some((d_cur, s)) = heap.pop_min() {
        let si = s as usize;
        if d_cur > dist[si] {
            continue;
        }
        if u64::from(d_cur) > target_u64 {
            break;
        }
        let node = s >> 2;
        let parity = (s & 3) as u8;
        if node == v.0 && d_cur == target_weight {
            found = Some([(parity & 1) != 0, (parity & 2) != 0]);
            break;
        }
        let (y, x) = grid.divmod_width(node);
        let rb = y * w;
        let lx = if x == 0 { w - 1 } else { x - 1 };
        let rx = if x + 1 == w { 0 } else { x + 1 };
        let uyn = if y == 0 { h - 1 } else { y - 1 };
        let dyn_ = if y + 1 == h { 0 } else { y + 1 };
        let neighbors = [
            (rb + lx, DIR_LEFT, u8::from(x == 0)),
            (rb + rx, DIR_RIGHT, u8::from(x + 1 == w)),
            (uyn * w + x, DIR_UP, if y == 0 { 2u8 } else { 0u8 }),
            (dyn_ * w + x, DIR_DOWN, if y + 1 == h { 2u8 } else { 0u8 }),
        ];
        for (nx, dir, p_flip) in neighbors {
            let ew = (grid.dir_weight_2x_xy::<true, false>(x, y, dir, edge_weights) / 2) as u32;
            let nd_u64 = u64::from(d_cur) + u64::from(ew);
            if nd_u64 <= target_u64 && nd_u64 < u64::from(u32::MAX) {
                let ns = (nx << 2) | u32::from(parity ^ p_flip);
                let nsi = ns as usize;
                let nd = nd_u64 as u32;
                if nd < dist[nsi] {
                    if dist[nsi] == u32::MAX {
                        touched.push(ns);
                    }
                    dist[nsi] = nd;
                    heap.push(nd, ns);
                }
            }
        }
    }

    for &t in touched.iter() {
        dist[t as usize] = u32::MAX;
    }
    touched.clear();
    heap.clear();
    found.ok_or(WarpError::CertificateInvalid)
}

#[allow(clippy::type_complexity)]
fn extract_matching<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
    grid: &ImplicitGrid,
    arena: &SolverArena,
    edge_weights: Option<&GridEdgeWeights>,
) -> Result<(Vec<MatchedPair>, u64, Option<[bool; 2]>), WarpError> {
    let n_regions = arena.state.len();
    let mut pairs = Vec::with_capacity((arena.num_defects as usize).div_ceil(2));
    let mut unpack_stack: Vec<u32> = Vec::new();
    let mut anc_scratch: Vec<u32> = Vec::new();
    let mut torus_dist: Vec<u32> = Vec::new();
    let mut torus_touched: Vec<u32> = Vec::new();
    let mut torus_heap: RadixHeap<u32> = RadixHeap::new();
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
                let w_2x = leaf_dual_sum_total(arena, leaf);
                if w_2x < 0 || (w_2x & 1) != 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                u32::try_from(w_2x / 2).map_err(|_| WarpError::WeightOverflow)?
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
                let w_2x = leaf_dual_sum_below_lca(arena, lu, lv, &mut anc_scratch);
                if w_2x < 0 || (w_2x & 1) != 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                let w = u32::try_from(w_2x / 2).map_err(|_| WarpError::WeightOverflow)?;
                let c = if IS_TORUS {
                    weighted_torus_crossing(
                        grid,
                        edge_weights,
                        u,
                        v,
                        w,
                        &mut torus_dist,
                        &mut torus_touched,
                        &mut torus_heap,
                    )?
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
            total_weight += u64::from(weight);
            unpack_stack.push(r as u32);
            unpack_stack.push(m);
        }
    }

    while let Some(b) = unpack_stack.pop() {
        if b < arena.num_defects {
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
                let w_2x = leaf_dual_sum_below_lca(arena, lu, lv, &mut anc_scratch);
                if w_2x < 0 || (w_2x & 1) != 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                let w = u32::try_from(w_2x / 2).map_err(|_| WarpError::WeightOverflow)?;
                let c = if IS_TORUS {
                    weighted_torus_crossing(
                        grid,
                        edge_weights,
                        u,
                        v,
                        w,
                        &mut torus_dist,
                        &mut torus_touched,
                        &mut torus_heap,
                    )?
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
            total_weight += u64::from(weight);
            unpack_stack.push(c1);
            unpack_stack.push(c2);
            i += 2;
        }
    }

    let homology_winding = if IS_TORUS { Some(winding) } else { None };
    Ok((pairs, total_weight, homology_winding))
}

fn compute_dual_objective_2x(arena: &SolverArena) -> i64 {
    let mut sum = 0i64;
    for r in 0..arena.state.len() {
        if arena.state[r] != STATE_DEAD {
            sum += i64::from(arena.radius_offset[r]);
        }
    }
    sum
}

fn collect_blossom_member_defects(
    arena: &SolverArena,
    blossom: u32,
    stack: &mut Vec<u32>,
) -> Vec<NodeId> {
    let mut members = Vec::new();
    stack.clear();
    stack.push(blossom);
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

fn build_dual_certificate(
    arena: &SolverArena,
    num_nodes: usize,
    primal_weight: u64,
    dual_objective_2x: i64,
) -> DualCertificate {
    let mut node_duals_2x = vec![0i32; num_nodes];
    for r in 0..(arena.num_defects as usize) {
        let d = arena.leaf_node[r] as usize;
        node_duals_2x[d] = arena.radius_offset[r];
    }

    let n_regions = arena.state.len();
    let n_def_usize = arena.num_defects as usize;
    let mut blossom_duals = Vec::new();
    let mut member_stack: Vec<u32> = Vec::new();
    for r in n_def_usize..n_regions {
        if arena.state[r] == STATE_DEAD || arena.radius_offset[r] <= 0 {
            continue;
        }
        let mut p = arena.parent_blossom[r];
        while p != NONE_U32
            && (arena.state[p as usize] == STATE_DEAD || arena.radius_offset[p as usize] <= 0)
        {
            p = arena.parent_blossom[p as usize];
        }
        let parent_id = if p == NONE_U32 {
            BlossomId::NONE
        } else {
            BlossomId(p)
        };
        let member_nodes = collect_blossom_member_defects(arena, r as u32, &mut member_stack);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Topology;

    #[test]
    fn serial_expand_blossom_unlinks_and_preserves_doubly_linked_tree_list() {
        let grid = ImplicitGrid::new(Topology::TorusGrid2D {
            width: 16,
            height: 16,
        })
        .expect("grid");
        let mut arena = SolverArena::new(256, 64);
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
        for &(v, r) in &[(v_p, p), (v_c0, c0), (v_c1, c1), (v_c2, c2), (v_m, m)] {
            arena.set_top_owner(v, r);
            arena.vert_next[v as usize] = NONE_U32;
            arena.source_leaf[v as usize] = r;
        }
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
        let b = arena.alloc_blossom_region(STATE_MINUS, time, tid);
        arena.blossom_span[b as usize] = (pool_start, 3);
        arena.live_pool_entries = 3;

        for c in [c0, c1, c2] {
            arena.parent_blossom[c as usize] = b;
            let lv = arena.leaf_node[c as usize];
            arena.owner[lv as usize] = b;
            arena.set_top_owner(lv, b);
        }

        arena.tree_id[b as usize] = tid;
        arena.tree_parent[b as usize] = p;
        arena.parent_my_leaf[b as usize] = c0;
        arena.parent_peer_leaf[b as usize] = p;
        arena.match_region[b as usize] = m;
        arena.match_my_leaf[b as usize] = c0;
        arena.match_peer_leaf[b as usize] = m;
        arena.add_to_tree_list(tid, b);

        arena.tree_id[m as usize] = tid;
        arena.tree_parent[m as usize] = b;
        arena.parent_my_leaf[m as usize] = m;
        arena.parent_peer_leaf[m as usize] = c0;
        arena.match_region[m as usize] = b;
        arena.match_my_leaf[m as usize] = m;
        arena.match_peer_leaf[m as usize] = c0;
        arena.add_to_tree_list(tid, m);

        expand_blossom::<true, false, true>(
            &grid,
            &mut arena,
            &mut SerialWideOffsets::default(),
            None,
            b,
            time,
        )
        .expect("expand");

        assert_eq!(arena.state[b as usize], STATE_DEAD);
        assert_eq!(arena.in_tree_list[b as usize], NONE_U32);
        assert_eq!(arena.tree_prev[b as usize], NONE_U32);
        assert_eq!(arena.tree_next[b as usize], NONE_U32);
        assert_eq!(arena.state[c1 as usize], STATE_FROZEN);
        assert_eq!(arena.state[c2 as usize], STATE_FROZEN);
        assert_eq!(arena.in_tree_list[c1 as usize], NONE_U32);
        assert_eq!(arena.in_tree_list[c2 as usize], NONE_U32);

        let mut forward = Vec::new();
        let mut cur = arena.tree_head[tid as usize];
        let mut prev = NONE_U32;
        while cur != NONE_U32 {
            let ci = cur as usize;
            assert_eq!(arena.in_tree_list[ci], tid);
            assert_eq!(arena.tree_prev[ci], prev);
            forward.push(cur);
            prev = cur;
            cur = arena.tree_next[ci];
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
            cur_back = arena.tree_prev[cur_back as usize];
        }
        backward.reverse();
        assert_eq!(backward, forward);
    }

    #[test]
    fn serial_shrink_blossom_lockstep_lca_is_o_cycle_len_and_wraparound_safe() {
        let grid = ImplicitGrid::new(Topology::TorusGrid2D {
            width: 32,
            height: 32,
        })
        .expect("grid");
        let mut arena = SolverArena::new(1024, 64);
        let depth = 500usize;
        let total = depth + 2;
        for i in 0..total {
            let v = i as u32;
            let state = if i % 2 == 0 { STATE_PLUS } else { STATE_MINUS };
            let r = arena.push_region(v, state, 0, v, NONE_U32);
            arena.owner[v as usize] = r;
            arena.set_top_owner(v, r);
            arena.source_leaf[v as usize] = r;
            arena.vert_next[v as usize] = NONE_U32;
            arena.num_defects = r + 1;
        }
        let tid = arena.register_tree(0);
        arena.tree_id[0] = tid;
        arena.add_to_tree_list(tid, 0);
        for i in 1..depth {
            arena.tree_id[i] = tid;
            arena.tree_parent[i] = (i - 1) as u32;
            arena.parent_my_leaf[i] = i as u32;
            arena.parent_peer_leaf[i] = (i - 1) as u32;
            arena.add_to_tree_list(tid, i as u32);
        }
        let lca_node = (depth - 1) as u32;
        assert_eq!(arena.state[lca_node as usize], STATE_MINUS);
        let lca_plus = (depth - 2) as u32;
        let branch_minus = depth as u32;
        let branch_plus = (depth + 1) as u32;
        arena.state[branch_minus as usize] = STATE_MINUS;
        arena.state[branch_plus as usize] = STATE_PLUS;
        arena.tree_id[branch_minus as usize] = tid;
        arena.tree_parent[branch_minus as usize] = lca_plus;
        arena.parent_my_leaf[branch_minus as usize] = branch_minus;
        arena.parent_peer_leaf[branch_minus as usize] = lca_plus;
        arena.add_to_tree_list(tid, branch_minus);
        arena.tree_id[branch_plus as usize] = tid;
        arena.tree_parent[branch_plus as usize] = branch_minus;
        arena.parent_my_leaf[branch_plus as usize] = branch_plus;
        arena.parent_peer_leaf[branch_plus as usize] = branch_minus;
        arena.add_to_tree_list(tid, branch_plus);

        arena.lca_epoch = u32::MAX - 1;
        arena.lca_stamp.fill(u32::MAX);
        shrink_blossom::<true, false, true>(
            &grid,
            &mut arena,
            &mut SerialWideOffsets::default(),
            None,
            lca_plus,
            branch_plus,
            lca_plus,
            branch_plus,
            0,
        )
        .expect("shrink");
        assert_eq!(arena.lca_epoch, 2);
        let stamped_count = arena.lca_stamp[..total]
            .iter()
            .filter(|&&s| s == 1 || s == 2)
            .count();
        assert!(
            stamped_count <= 8,
            "lockstep LCA touched {} nodes instead of O(cycle_len)",
            stamped_count
        );
        let new_b = arena.state.len() as u32 - 1;
        assert_eq!(arena.blossom_span[new_b as usize].1, 3);
        assert_eq!(arena.parent_blossom[lca_plus as usize], new_b);
        assert_eq!(arena.parent_blossom[branch_minus as usize], new_b);
        assert_eq!(arena.parent_blossom[branch_plus as usize], new_b);
    }

    #[test]
    fn serial_augment_double_freeze_and_final_tree_skips_dead_notifications() {
        let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: crate::types::BoundaryMode::OpenBoundaryVirtualNodes,
        })
        .expect("grid");
        let mut arena = SolverArena::new(64, 64);
        let nodes = [0u32, 1, 9, 8];
        for (i, &v) in nodes.iter().enumerate() {
            let r = arena.push_region(v, STATE_PLUS, 0, v, NONE_U32);
            arena.owner[v as usize] = r;
            arena.set_top_owner(v, r);
            arena.source_leaf[v as usize] = r;
            arena.vert_next[v as usize] = NONE_U32;
            arena.num_defects = (i + 1) as u32;
        }
        let tid1 = arena.register_tree(0);
        let tid2 = arena.register_tree(1);
        arena.tree_id[0] = tid1;
        arena.add_to_tree_list(tid1, 0);
        arena.tree_id[1] = tid2;
        arena.add_to_tree_list(tid2, 1);
        arena.tree_id[2] = tid2;
        arena.tree_parent[2] = 1;
        arena.parent_my_leaf[2] = 2;
        arena.parent_peer_leaf[2] = 1;
        arena.add_to_tree_list(tid2, 2);
        arena.tree_id[3] = tid1;
        arena.tree_parent[3] = 0;
        arena.parent_my_leaf[3] = 3;
        arena.parent_peer_leaf[3] = 0;
        arena.add_to_tree_list(tid1, 3);

        arena.edge_queue.clear();
        augment_two_trees::<false, true, true>(
            &grid,
            &mut arena,
            &mut SerialWideOffsets::default(),
            None,
            0,
            0,
            1,
            1,
            0,
            true,
        )
        .expect("augment1");
        assert_eq!(arena.edge_queue.len(), 0);
        assert_eq!(arena.state[0], STATE_FROZEN);
        assert_eq!(arena.state[1], STATE_FROZEN);
        assert_eq!(arena.state[2], STATE_FROZEN);
        assert_eq!(arena.state[3], STATE_FROZEN);

        arena.clear_previous_solve();
        for (i, &v) in [0u32, 1, 2].iter().enumerate() {
            let r = arena.push_region(v, STATE_PLUS, 0, v, NONE_U32);
            arena.owner[v as usize] = r;
            arena.set_top_owner(v, r);
            arena.source_leaf[v as usize] = r;
            arena.vert_next[v as usize] = NONE_U32;
            arena.num_defects = (i + 1) as u32;
        }
        let t0 = arena.register_tree(0);
        let t1 = arena.register_tree(1);
        let t2 = arena.register_tree(2);
        arena.tree_id[0] = t0;
        arena.add_to_tree_list(t0, 0);
        arena.tree_id[1] = t1;
        arena.add_to_tree_list(t1, 1);
        arena.tree_id[2] = t2;
        arena.add_to_tree_list(t2, 2);

        arena.edge_queue.clear();
        augment_two_trees::<false, true, true>(
            &grid,
            &mut arena,
            &mut SerialWideOffsets::default(),
            None,
            0,
            0,
            1,
            1,
            0,
            true,
        )
        .expect("augment1");
        assert!(!arena.edge_queue.is_empty());
        assert!(!arena.requeue_regions.is_empty());

        arena.edge_queue.clear();
        augment_to_boundary::<false, true, true>(
            &grid,
            &mut arena,
            &mut SerialWideOffsets::default(),
            None,
            2,
            2,
            0,
            false,
        )
        .expect("augment_bnd");
        assert_eq!(arena.edge_queue.len(), 0);
        assert!(arena.requeue_regions.is_empty());
        assert_eq!(arena.state[2], STATE_FROZEN);
    }

    #[test]
    fn solve_serial_rejects_truncated_top_owner_without_mutation() {
        let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
            width: 2,
            height: 1,
            boundary_mode: crate::types::BoundaryMode::Free,
        })
        .expect("grid");
        let cfg = SolverConfig::default();
        let mut arena = SolverArena::new(2, cfg.bucket_queue_radix);
        arena.top_owner.pop();
        arena.num_defects = 7;
        let res = solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &cfg,
            &mut arena,
            &[NodeId(0), NodeId(1)],
            None,
            false,
        );
        assert_eq!(res, Err(WarpError::InvalidDimensions));
        assert_eq!(arena.num_defects, 7);
        assert_eq!(arena.top_owner.len(), 1);
    }
}
