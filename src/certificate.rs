use crate::arena::NONE_U32;
use crate::grid::{ImplicitGrid, DIR_BOUNDARY, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP};
use crate::radix_heap::RadixHeap;
use crate::traits::DualGridMetric;
use crate::types::{
    BlossomDualEntry, BlossomId, DualCertificate, GridEdgeWeights, MatchingSolution, NodeId,
    WarpError, WeightMode,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const BUCKET_MAX_EXCESS: i32 = 256;
const BUCKET_SHRINK_THRESHOLD: usize = 4096;
const BUCKET_SHRINK_TARGET: usize = 1024;
const UNRESOLVED_ACTIVE: u32 = u32::MAX - 1;

pub(crate) fn finalize_laminar_blossom_duals<P, I>(
    n_regions: usize,
    bidx_of: &[u32],
    blossom_duals: &mut [BlossomDualEntry],
    parent_of: P,
    defect_leaves: I,
) where
    P: Fn(u32) -> u32,
    I: IntoIterator<Item = (u32, u32)>,
{
    if blossom_duals.is_empty() {
        return;
    }
    let mut nearest_active = vec![UNRESOLVED_ACTIVE; n_regions];
    for r in 0..n_regions {
        let bi = bidx_of[r];
        if bi != NONE_U32 {
            nearest_active[r] = bi;
        }
    }
    let mut stack: Vec<u32> = Vec::new();
    let resolve = |start: u32,
                   nearest_active: &mut [u32],
                   stack: &mut Vec<u32>|
     -> u32 {
        let mut cur = start;
        while cur != NONE_U32 && nearest_active[cur as usize] == UNRESOLVED_ACTIVE {
            stack.push(cur);
            cur = parent_of(cur);
        }
        let ans = if cur == NONE_U32 {
            NONE_U32
        } else {
            nearest_active[cur as usize]
        };
        while let Some(node) = stack.pop() {
            nearest_active[node as usize] = ans;
        }
        ans
    };

    for bi in 0..blossom_duals.len() {
        let r = blossom_duals[bi].blossom_id.0;
        let p = parent_of(r);
        let p_bidx = resolve(p, &mut nearest_active, &mut stack);
        blossom_duals[bi].parent = if p_bidx == NONE_U32 {
            BlossomId::NONE
        } else {
            blossom_duals[p_bidx as usize].blossom_id
        };
    }

    for (r, leaf_node) in defect_leaves {
        let p = parent_of(r);
        let owner_bidx = resolve(p, &mut nearest_active, &mut stack);
        if owner_bidx != NONE_U32 {
            blossom_duals[owner_bidx as usize]
                .direct_member_nodes
                .push(NodeId(leaf_node));
        }
    }
}

pub(crate) struct ValidatedBlossomForest {
    pub(crate) b_parent: Vec<u32>,
    pub(crate) b_depth: Vec<u32>,
    pub(crate) deepest_blossom: Vec<u32>,
    pub(crate) b_prefix_z: Vec<i64>,
    pub(crate) hld_head: Vec<u32>,
    pub(crate) child_off: Vec<u32>,
    pub(crate) child_list: Vec<u32>,
    pub(crate) b_order: Vec<u32>,
}

impl ValidatedBlossomForest {
    pub(crate) fn build(
        n_nodes: usize,
        n_def: usize,
        defect_idx: &[u32],
        blossom_duals: &[BlossomDualEntry],
        check_i32_z: bool,
    ) -> Result<Self, WarpError> {
        let n_blossoms = blossom_duals.len();
        if n_def.saturating_add(n_blossoms) >= (u32::MAX as usize) {
            return Err(WarpError::CertificateInvalid);
        }
        if n_blossoms == 0 {
            return Ok(Self {
                b_parent: Vec::new(),
                b_depth: Vec::new(),
                deepest_blossom: Vec::new(),
                b_prefix_z: Vec::new(),
                hld_head: Vec::new(),
                child_off: Vec::new(),
                child_list: Vec::new(),
                b_order: Vec::new(),
            });
        }

        let mut id_to_bidx: HashMap<u32, usize> = HashMap::with_capacity(n_blossoms);
        for (i, b) in blossom_duals.iter().enumerate() {
            if b.blossom_id.is_none() || id_to_bidx.insert(b.blossom_id.0, i).is_some() {
                return Err(WarpError::CertificateInvalid);
            }
            if check_i32_z && i32::try_from(b.z_2x).is_err() {
                return Err(WarpError::CertificateInvalid);
            }
        }

        let mut b_parent = vec![NONE_U32; n_blossoms];
        for (i, b) in blossom_duals.iter().enumerate() {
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
        let mut chain: Vec<usize> = Vec::new();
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
        for (bi, b) in blossom_duals.iter().enumerate() {
            for &node in &b.direct_member_nodes {
                let ni = node.0 as usize;
                if ni >= n_nodes || defect_idx[ni] == 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                let di = (defect_idx[ni] - 1) as usize;
                if deepest_blossom[di] != NONE_U32 {
                    return Err(WarpError::CertificateInvalid);
                }
                deepest_blossom[di] = bi as u32;
            }
        }

        let mut child_off = vec![0u32; n_blossoms + 1];
        let mut b_roots: Vec<usize> = Vec::new();
        for &db in &deepest_blossom {
            if db != NONE_U32 {
                child_off[(db as usize) + 1] += 1;
            }
        }
        for (i, &p) in b_parent.iter().enumerate() {
            if p == NONE_U32 {
                b_roots.push(i);
            } else {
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
        for (bi, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = child_cur[pi] as usize;
                child_list[pos] = (n_def + bi) as u32;
                child_cur[pi] = (pos + 1) as u32;
            }
        }
        drop(child_cur);

        let mut b_prefix_z = vec![0i64; n_blossoms];
        let mut sub_size = vec![1u32; n_blossoms];
        let mut subtree_defects = vec![0u64; n_blossoms];
        let mut heavy_child = vec![NONE_U32; n_blossoms];
        let mut b_order: Vec<u32> = Vec::with_capacity(n_blossoms);
        let mut dfs_stack: Vec<(usize, bool)> = Vec::with_capacity(n_blossoms * 2);
        for &root in &b_roots {
            b_prefix_z[root] = i64::from(blossom_duals[root].z_2x);
            dfs_stack.push((root, false));
            while let Some((node, exiting)) = dfs_stack.pop() {
                let c_lo = child_off[node] as usize;
                let c_hi = child_off[node + 1] as usize;
                if exiting {
                    let mut best_c = NONE_U32;
                    let mut best_sz = 0u32;
                    let mut sz = 1u32;
                    let mut def_cnt = 0u64;
                    for &child_u32 in &child_list[c_lo..c_hi] {
                        let cu = child_u32 as usize;
                        if cu < n_def {
                            def_cnt += 1;
                        } else {
                            let cbi = cu - n_def;
                            let csz = sub_size[cbi];
                            sz += csz;
                            def_cnt += subtree_defects[cbi];
                            if csz > best_sz {
                                best_sz = csz;
                                best_c = cbi as u32;
                            }
                        }
                    }
                    if def_cnt < 3 || (def_cnt & 1) == 0 {
                        return Err(WarpError::CertificateInvalid);
                    }
                    sub_size[node] = sz;
                    subtree_defects[node] = def_cnt;
                    heavy_child[node] = best_c;
                    b_order.push(node as u32);
                } else {
                    dfs_stack.push((node, true));
                    let node_z = b_prefix_z[node];
                    for &child_u32 in &child_list[c_lo..c_hi] {
                        let cu = child_u32 as usize;
                        if cu >= n_def {
                            let cbi = cu - n_def;
                            b_prefix_z[cbi] = node_z
                                .checked_add(i64::from(blossom_duals[cbi].z_2x))
                                .ok_or(WarpError::WeightOverflow)?;
                            dfs_stack.push((cbi, false));
                        }
                    }
                }
            }
        }
        drop(sub_size);
        drop(subtree_defects);
        drop(dfs_stack);

        let mut hld_head = vec![NONE_U32; n_blossoms];
        let mut hld_stack: Vec<(usize, u32)> = Vec::with_capacity(n_blossoms);
        for &root in &b_roots {
            hld_stack.push((root, root as u32));
            while let Some((node, head)) = hld_stack.pop() {
                hld_head[node] = head;
                let hc = heavy_child[node];
                let c_lo = child_off[node] as usize;
                let c_hi = child_off[node + 1] as usize;
                for &child_u32 in &child_list[c_lo..c_hi] {
                    let cu = child_u32 as usize;
                    if cu >= n_def {
                        let cbi = cu - n_def;
                        let child_head = if (cbi as u32) == hc {
                            head
                        } else {
                            cbi as u32
                        };
                        hld_stack.push((cbi, child_head));
                    }
                }
            }
        }
        drop(hld_stack);
        drop(heavy_child);
        drop(b_roots);

        Ok(Self {
            b_parent,
            b_depth,
            deepest_blossom,
            b_prefix_z,
            hld_head,
            child_off,
            child_list,
            b_order,
        })
    }

    #[inline]
    pub(crate) fn dual_objective_2x(
        defects: &[NodeId],
        node_duals_2x: &[i32],
        blossom_duals: &[BlossomDualEntry],
    ) -> Result<i64, WarpError> {
        let mut dual_sum = 0i64;
        for &d in defects {
            dual_sum = dual_sum
                .checked_add(i64::from(node_duals_2x[d.0 as usize]))
                .ok_or(WarpError::WeightOverflow)?;
        }
        for b in blossom_duals {
            dual_sum = dual_sum
                .checked_add(i64::from(b.z_2x))
                .ok_or(WarpError::WeightOverflow)?;
        }
        Ok(dual_sum)
    }

    #[inline]
    pub(crate) fn deepest_of(&self, di: usize) -> u32 {
        if self.deepest_blossom.is_empty() {
            NONE_U32
        } else {
            self.deepest_blossom[di]
        }
    }

    #[inline]
    pub(crate) fn prefix_sum_2x(&self, du: usize) -> i64 {
        let bu = self.deepest_of(du);
        if bu == NONE_U32 {
            0
        } else {
            self.b_prefix_z[bu as usize]
        }
    }

    #[inline]
    pub(crate) fn pair_blossom_sum_2x(&self, du: usize, dv: usize) -> i64 {
        if self.deepest_blossom.is_empty() {
            return 0;
        }
        let bu = self.deepest_blossom[du];
        let bv = self.deepest_blossom[dv];
        let sum_u_all = if bu == NONE_U32 {
            0
        } else {
            self.b_prefix_z[bu as usize]
        };
        let sum_v_all = if bv == NONE_U32 {
            0
        } else {
            self.b_prefix_z[bv as usize]
        };
        let lca = if bu == NONE_U32 || bv == NONE_U32 {
            NONE_U32
        } else if bu == bv {
            bu
        } else {
            let mut u = bu;
            let mut w_node = bv;
            loop {
                let hu = self.hld_head[u as usize];
                let hw = self.hld_head[w_node as usize];
                if hu == hw {
                    break if self.b_depth[u as usize] <= self.b_depth[w_node as usize] {
                        u
                    } else {
                        w_node
                    };
                }
                if self.b_depth[hu as usize] >= self.b_depth[hw as usize] {
                    u = self.b_parent[hu as usize];
                    if u == NONE_U32 {
                        break NONE_U32;
                    }
                } else {
                    w_node = self.b_parent[hw as usize];
                    if w_node == NONE_U32 {
                        break NONE_U32;
                    }
                }
            }
        };
        let lca_z = if lca == NONE_U32 {
            0
        } else {
            self.b_prefix_z[lca as usize]
        };
        (sum_u_all - lca_z) + (sum_v_all - lca_z)
    }
}

pub fn verify_primal_dual_certificate(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    solution: &MatchingSolution,
    certificate: &DualCertificate,
) -> Result<(), WarpError> {
    grid.validate_edge_weights(weight_mode, edge_weights)?;
    let n_nodes = grid.num_nodes() as usize;
    if certificate.node_duals_2x.len() != n_nodes {
        return Err(WarpError::CertificateInvalid);
    }

    let is_torus = grid.is_torus();
    let open_boundary = grid.has_open_boundary();
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);

    if !open_boundary && (defects.len() & 1) != 0 {
        return Err(WarpError::OddDefectCount);
    }

    for &d in defects {
        if (d.0 as usize) >= n_nodes {
            return Err(WarpError::OutOfBoundsNode);
        }
    }
    let mut defect_idx = vec![0u32; n_nodes];
    for (i, &d) in defects.iter().enumerate() {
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
    let mut calc_winding = [false, false];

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
                if unit_weight {
                    let (dist, cross) = grid.manhattan_distance(pair.u, v);
                    if pair.weight != dist || pair.torus_crossing != cross {
                        return Err(WarpError::CertificateInvalid);
                    }
                }
                if is_torus {
                    calc_winding[0] ^= pair.torus_crossing[0];
                    calc_winding[1] ^= pair.torus_crossing[1];
                } else if pair.torus_crossing != [false, false] {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                if !open_boundary {
                    return Err(WarpError::CertificateInvalid);
                }
                if pair.torus_crossing != [false, false] {
                    return Err(WarpError::CertificateInvalid);
                }
                if unit_weight && pair.weight != grid.boundary_distance(pair.u.0) {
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
    drop(matched_count);
    if sum_weight != solution.total_weight || sum_weight != certificate.primal_weight {
        return Err(WarpError::CertificateInvalid);
    }
    let expected_winding = if is_torus { Some(calc_winding) } else { None };
    if solution.homology_winding != expected_winding {
        return Err(WarpError::CertificateInvalid);
    }

    let n_blossoms = certificate.blossom_duals.len();
    let forest = ValidatedBlossomForest::build(
        n_nodes,
        n_def,
        &defect_idx,
        &certificate.blossom_duals,
        false,
    )?;

    let dual_sum = ValidatedBlossomForest::dual_objective_2x(
        defects,
        &certificate.node_duals_2x,
        &certificate.blossom_duals,
    )?;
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
                let total = yu + yv + forest.pair_blossom_sum_2x(du, dv);
                if total != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                let total_u = yu + forest.prefix_sum_2x(du);
                if total_u != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }
    drop(defect_idx);

    let ValidatedBlossomForest {
        child_off,
        child_list,
        b_order,
        ..
    } = forest;
    let has_witnesses = certificate.pair_step_witnesses.is_some();

    match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => {
            verify_grid_moats::<true, false, true>(
                grid,
                defects,
                None,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if let Some(witnesses) = certificate.pair_step_witnesses.as_deref() {
                verify_grid_step_witnesses::<true, false, true>(
                    grid,
                    None,
                    solution,
                    witnesses,
                )?;
            }
            Ok(())
        }
        (false, false, true) => {
            verify_grid_moats::<false, false, true>(
                grid,
                defects,
                None,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if let Some(witnesses) = certificate.pair_step_witnesses.as_deref() {
                verify_grid_step_witnesses::<false, false, true>(
                    grid,
                    None,
                    solution,
                    witnesses,
                )?;
            }
            Ok(())
        }
        (false, true, true) => {
            verify_grid_moats::<false, true, true>(
                grid,
                defects,
                None,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if let Some(witnesses) = certificate.pair_step_witnesses.as_deref() {
                verify_grid_step_witnesses::<false, true, true>(
                    grid,
                    None,
                    solution,
                    witnesses,
                )?;
            }
            Ok(())
        }
        (true, false, false) => {
            verify_grid_moats::<true, false, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if has_witnesses {
                verify_grid_step_witnesses::<true, false, false>(
                    grid,
                    edge_weights,
                    solution,
                    certificate.pair_step_witnesses.as_deref().expect("checked"),
                )
            } else {
                verify_grid_primal_paths::<true, false>(grid, edge_weights, solution)
            }
        }
        (false, false, false) => {
            verify_grid_moats::<false, false, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if has_witnesses {
                verify_grid_step_witnesses::<false, false, false>(
                    grid,
                    edge_weights,
                    solution,
                    certificate.pair_step_witnesses.as_deref().expect("checked"),
                )
            } else {
                verify_grid_primal_paths::<false, false>(grid, edge_weights, solution)
            }
        }
        (false, true, false) => {
            verify_grid_moats::<false, true, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                n_blossoms,
                child_off,
                child_list,
                b_order,
            )?;
            if has_witnesses {
                verify_grid_step_witnesses::<false, true, false>(
                    grid,
                    edge_weights,
                    solution,
                    certificate.pair_step_witnesses.as_deref().expect("checked"),
                )
            } else {
                verify_grid_primal_paths::<false, true>(grid, edge_weights, solution)
            }
        }
        (true, true, _) => Err(WarpError::InvalidDimensions),
    }
}

fn verify_grid_step_witnesses<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    solution: &MatchingSolution,
    witnesses: &[Vec<u8>],
) -> Result<(), WarpError> {
    if witnesses.len() != solution.pairs.len() {
        return Err(WarpError::CertificateInvalid);
    }
    let w = grid.width();
    let h = grid.height();
    for (pair, steps) in solution.pairs.iter().zip(witnesses.iter()) {
        let mut cur = pair.u.0;
        let mut total_w = 0u64;
        let mut cross = [false, false];
        match pair.v {
            Some(v) => {
                for &dir in steps {
                    if dir > DIR_DOWN {
                        return Err(WarpError::CertificateInvalid);
                    }
                    let (y, x) = grid.divmod_width(cur);
                    let ew =
                        (grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(x, y, dir, edge_weights)
                            / 2) as u64;
                    total_w = total_w.checked_add(ew).ok_or(WarpError::WeightOverflow)?;
                    if IS_TORUS {
                        match dir {
                            DIR_LEFT => {
                                if x == 0 {
                                    cross[0] = !cross[0];
                                    cur = y * w + (w - 1);
                                } else {
                                    cur -= 1;
                                }
                            }
                            DIR_RIGHT => {
                                if x + 1 == w {
                                    cross[0] = !cross[0];
                                    cur = y * w;
                                } else {
                                    cur += 1;
                                }
                            }
                            DIR_UP => {
                                if y == 0 {
                                    cross[1] = !cross[1];
                                    cur = (h - 1) * w + x;
                                } else {
                                    cur -= w;
                                }
                            }
                            _ => {
                                if y + 1 == h {
                                    cross[1] = !cross[1];
                                    cur = x;
                                } else {
                                    cur += w;
                                }
                            }
                        }
                    } else {
                        match dir {
                            DIR_LEFT => {
                                if x == 0 {
                                    return Err(WarpError::CertificateInvalid);
                                }
                                cur -= 1;
                            }
                            DIR_RIGHT => {
                                if x + 1 == w {
                                    return Err(WarpError::CertificateInvalid);
                                }
                                cur += 1;
                            }
                            DIR_UP => {
                                if y == 0 {
                                    return Err(WarpError::CertificateInvalid);
                                }
                                cur -= w;
                            }
                            _ => {
                                if y + 1 == h {
                                    return Err(WarpError::CertificateInvalid);
                                }
                                cur += w;
                            }
                        }
                    }
                }
                if cur != v.0
                    || cross != pair.torus_crossing
                    || total_w != u64::from(pair.weight)
                {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                if !OPEN_BOUNDARY || pair.torus_crossing != [false, false] || steps.is_empty() {
                    return Err(WarpError::CertificateInvalid);
                }
                let last_idx = steps.len() - 1;
                for &dir in &steps[..last_idx] {
                    if dir > DIR_DOWN {
                        return Err(WarpError::CertificateInvalid);
                    }
                    let (y, x) = grid.divmod_width(cur);
                    let ew = (grid.dir_weight_2x_xy::<false, UNIT_WEIGHT>(x, y, dir, edge_weights)
                        / 2) as u64;
                    total_w = total_w.checked_add(ew).ok_or(WarpError::WeightOverflow)?;
                    match dir {
                        DIR_LEFT => {
                            if x == 0 {
                                return Err(WarpError::CertificateInvalid);
                            }
                            cur -= 1;
                        }
                        DIR_RIGHT => {
                            if x + 1 == w {
                                return Err(WarpError::CertificateInvalid);
                            }
                            cur += 1;
                        }
                        DIR_UP => {
                            if y == 0 {
                                return Err(WarpError::CertificateInvalid);
                            }
                            cur -= w;
                        }
                        _ => {
                            if y + 1 == h {
                                return Err(WarpError::CertificateInvalid);
                            }
                            cur += w;
                        }
                    }
                }
                if steps[last_idx] != DIR_BOUNDARY {
                    return Err(WarpError::CertificateInvalid);
                }
                let (y, x) = grid.divmod_width(cur);
                if !(x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                    return Err(WarpError::CertificateInvalid);
                }
                let bw = (grid.dir_weight_2x_xy::<false, UNIT_WEIGHT>(
                    x,
                    y,
                    DIR_BOUNDARY,
                    edge_weights,
                ) / 2) as u64;
                total_w = total_w.checked_add(bw).ok_or(WarpError::WeightOverflow)?;
                if total_w != u64::from(pair.weight) {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn populate_grid_certificate_witnesses(
    grid: &ImplicitGrid,
    weight_mode: WeightMode,
    edge_weights: Option<&GridEdgeWeights>,
    solution: &MatchingSolution,
    certificate: &mut DualCertificate,
) -> Result<(), WarpError> {
    grid.validate_edge_weights(weight_mode, edge_weights)?;
    let n_nodes = grid.num_nodes();
    if certificate.node_duals_2x.len() != (n_nodes as usize) {
        return Err(WarpError::CertificateInvalid);
    }
    for pair in &solution.pairs {
        if pair.u.0 >= n_nodes || pair.v.is_some_and(|v| v.0 >= n_nodes) {
            return Err(WarpError::OutOfBoundsNode);
        }
    }
    let is_torus = grid.is_torus();
    let open_boundary = grid.has_open_boundary();
    let unit_weight = matches!(weight_mode, WeightMode::UnitWeight);
    let witnesses = match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => build_grid_unit_witnesses::<true, false>(grid, solution)?,
        (false, false, true) => build_grid_unit_witnesses::<false, false>(grid, solution)?,
        (false, true, true) => build_grid_unit_witnesses::<false, true>(grid, solution)?,
        (true, false, false) => {
            build_grid_weighted_witnesses::<true, false>(grid, edge_weights, solution)?
        }
        (false, false, false) => {
            build_grid_weighted_witnesses::<false, false>(grid, edge_weights, solution)?
        }
        (false, true, false) => {
            build_grid_weighted_witnesses::<false, true>(grid, edge_weights, solution)?
        }
        (true, true, _) => return Err(WarpError::InvalidDimensions),
    };
    certificate.pair_step_witnesses = Some(witnesses);
    Ok(())
}

fn build_grid_unit_witnesses<const IS_TORUS: bool, const OPEN_BOUNDARY: bool>(
    grid: &ImplicitGrid,
    solution: &MatchingSolution,
) -> Result<Vec<Vec<u8>>, WarpError> {
    let w = grid.width();
    let h = grid.height();
    let mut out = Vec::with_capacity(solution.pairs.len());
    for pair in &solution.pairs {
        let (uy, ux) = grid.divmod_width(pair.u.0);
        let mut steps = Vec::new();
        match pair.v {
            Some(v) => {
                let (vy, vx) = grid.divmod_width(v.0);
                let (hx_dir, hx_cnt) = if IS_TORUS && pair.torus_crossing[0] {
                    if ux <= vx {
                        (DIR_LEFT, ux + 1 + (w - 1 - vx))
                    } else {
                        (DIR_RIGHT, (w - 1 - ux) + 1 + vx)
                    }
                } else if vx >= ux {
                    (DIR_RIGHT, vx - ux)
                } else {
                    (DIR_LEFT, ux - vx)
                };
                steps.resize(steps.len() + hx_cnt as usize, hx_dir);

                let (vy_dir, vy_cnt) = if IS_TORUS && pair.torus_crossing[1] {
                    if uy <= vy {
                        (DIR_UP, uy + 1 + (h - 1 - vy))
                    } else {
                        (DIR_DOWN, (h - 1 - uy) + 1 + vy)
                    }
                } else if vy >= uy {
                    (DIR_DOWN, vy - uy)
                } else {
                    (DIR_UP, uy - vy)
                };
                steps.resize(steps.len() + vy_cnt as usize, vy_dir);
            }
            None => {
                if !OPEN_BOUNDARY {
                    return Err(WarpError::CertificateInvalid);
                }
                let d_left = ux + 1;
                let d_right = w - ux;
                let d_up = uy + 1;
                let d_down = h - uy;
                let min_d = d_left.min(d_right).min(d_up).min(d_down);
                let (dir, cnt) = if min_d == d_left {
                    (DIR_LEFT, ux)
                } else if min_d == d_right {
                    (DIR_RIGHT, w - 1 - ux)
                } else if min_d == d_up {
                    (DIR_UP, uy)
                } else {
                    (DIR_DOWN, h - 1 - uy)
                };
                steps.resize(cnt as usize, dir);
                steps.push(DIR_BOUNDARY);
            }
        }
        out.push(steps);
    }
    Ok(out)
}

fn build_grid_weighted_witnesses<const IS_TORUS: bool, const OPEN_BOUNDARY: bool>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    solution: &MatchingSolution,
) -> Result<Vec<Vec<u8>>, WarpError> {
    let n_nodes = grid.num_nodes() as usize;
    let state_count = if IS_TORUS { n_nodes * 4 } else { n_nodes };
    let w = grid.width();
    let h = grid.height();
    let mut dist_u32: Vec<u32> = Vec::new();
    let mut prev_state: Vec<u32> = Vec::new();
    let mut prev_dir: Vec<u8> = Vec::new();
    let mut touched_u32: Vec<u32> = Vec::new();
    let mut radix_heap: RadixHeap<u32> = RadixHeap::new();
    let mut out = Vec::with_capacity(solution.pairs.len());

    for pair in &solution.pairs {
        let u = pair.u.0;
        let target = u64::from(pair.weight);
        let target_parity = if IS_TORUS {
            (pair.torus_crossing[0] as usize) | ((pair.torus_crossing[1] as usize) << 1)
        } else {
            0
        };
        let target_state = pair.v.map(|v| {
            if IS_TORUS {
                ((v.0 as usize) << 2) | target_parity
            } else {
                v.0 as usize
            }
        });
        let start_state = if IS_TORUS { (u as usize) << 2 } else { u as usize };

        let mut steps = Vec::new();
        if target < u64::from(u32::MAX) {
            let target_u32 = target as u32;
            if dist_u32.is_empty() {
                dist_u32.resize(state_count, u32::MAX);
                prev_state.resize(state_count, NONE_U32);
                prev_dir.resize(state_count, 0);
            }
            radix_heap.clear();
            touched_u32.clear();
            dist_u32[start_state] = 0;
            prev_state[start_state] = NONE_U32;
            touched_u32.push(start_state as u32);
            radix_heap.push(0, start_state as u32);

            let mut end_state: Option<usize> = None;
            let mut add_boundary = false;
            while let Some((d_cur, s_u32)) = radix_heap.pop_min() {
                let s = s_u32 as usize;
                if d_cur > dist_u32[s] {
                    continue;
                }
                if d_cur > target_u32 {
                    break;
                }
                let node = if IS_TORUS { s_u32 >> 2 } else { s_u32 };
                let parity = if IS_TORUS { s & 3 } else { 0 };
                let (y, x) = grid.divmod_width(node);
                match target_state {
                    Some(ts) => {
                        if s == ts && u64::from(d_cur) == target {
                            end_state = Some(s);
                            break;
                        }
                    }
                    None => {
                        if OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                            let bw = (grid.dir_weight_2x_xy::<IS_TORUS, false>(
                                x,
                                y,
                                DIR_BOUNDARY,
                                edge_weights,
                            ) / 2) as u32;
                            if u64::from(d_cur) + u64::from(bw) == target {
                                end_state = Some(s);
                                add_boundary = true;
                                break;
                            }
                        }
                    }
                }
                if IS_TORUS {
                    let row_base = y * w;
                    let lx = if x == 0 { w - 1 } else { x - 1 };
                    let rx = if x + 1 == w { 0 } else { x + 1 };
                    let uy_n = if y == 0 { h - 1 } else { y - 1 };
                    let dy_n = if y + 1 == h { 0 } else { y + 1 };
                    let neighbors = [
                        (row_base + lx, DIR_LEFT, usize::from(x == 0)),
                        (row_base + rx, DIR_RIGHT, usize::from(x + 1 == w)),
                        (uy_n * w + x, DIR_UP, if y == 0 { 2usize } else { 0usize }),
                        (dy_n * w + x, DIR_DOWN, if y + 1 == h { 2usize } else { 0usize }),
                    ];
                    for (nx, dir, p_flip) in neighbors {
                        let ew = (grid.dir_weight_2x_xy::<true, false>(x, y, dir, edge_weights)
                            / 2) as u32;
                        let nd = u64::from(d_cur) + u64::from(ew);
                        if nd <= target {
                            let ns = ((nx as usize) << 2) | (parity ^ p_flip);
                            let nd_u32 = nd as u32;
                            if nd_u32 < dist_u32[ns] {
                                if dist_u32[ns] == u32::MAX {
                                    touched_u32.push(ns as u32);
                                }
                                dist_u32[ns] = nd_u32;
                                prev_state[ns] = s_u32;
                                prev_dir[ns] = dir;
                                radix_heap.push(nd_u32, ns as u32);
                            }
                        }
                    }
                } else {
                    let neighbors = [
                        if x > 0 { Some((node - 1, DIR_LEFT)) } else { None },
                        if x + 1 < w {
                            Some((node + 1, DIR_RIGHT))
                        } else {
                            None
                        },
                        if y > 0 { Some((node - w, DIR_UP)) } else { None },
                        if y + 1 < h {
                            Some((node + w, DIR_DOWN))
                        } else {
                            None
                        },
                    ];
                    for item in neighbors {
                        let Some((nx, dir)) = item else {
                            continue;
                        };
                        let ew = (grid.dir_weight_2x_xy::<false, false>(x, y, dir, edge_weights)
                            / 2) as u32;
                        let nd = u64::from(d_cur) + u64::from(ew);
                        if nd <= target {
                            let ns = nx as usize;
                            let nd_u32 = nd as u32;
                            if nd_u32 < dist_u32[ns] {
                                if dist_u32[ns] == u32::MAX {
                                    touched_u32.push(ns as u32);
                                }
                                dist_u32[ns] = nd_u32;
                                prev_state[ns] = s_u32;
                                prev_dir[ns] = dir;
                                radix_heap.push(nd_u32, ns as u32);
                            }
                        }
                    }
                }
            }
            if let Some(mut cur_s) = end_state {
                while cur_s != start_state {
                    steps.push(prev_dir[cur_s]);
                    cur_s = prev_state[cur_s] as usize;
                }
                steps.reverse();
                if add_boundary {
                    steps.push(DIR_BOUNDARY);
                }
            }
            for &t in &touched_u32 {
                dist_u32[t as usize] = u32::MAX;
                prev_state[t as usize] = NONE_U32;
            }
            touched_u32.clear();
            radix_heap.clear();
            if end_state.is_none() {
                return Err(WarpError::CertificateInvalid);
            }
        } else {
            let mut dist_u64 = vec![u64::MAX; state_count];
            let mut ps = vec![NONE_U32; state_count];
            let mut pd = vec![0u8; state_count];
            let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
            dist_u64[start_state] = 0;
            heap.push(Reverse((0, start_state)));
            let mut end_state: Option<usize> = None;
            let mut add_boundary = false;
            while let Some(Reverse((d_cur, s))) = heap.pop() {
                if d_cur > dist_u64[s] {
                    continue;
                }
                if d_cur > target {
                    break;
                }
                let node = if IS_TORUS { (s >> 2) as u32 } else { s as u32 };
                let parity = if IS_TORUS { s & 3 } else { 0 };
                let (y, x) = grid.divmod_width(node);
                match target_state {
                    Some(ts) => {
                        if s == ts && d_cur == target {
                            end_state = Some(s);
                            break;
                        }
                    }
                    None => {
                        if OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                            let bw = (grid.dir_weight_2x_xy::<IS_TORUS, false>(
                                x,
                                y,
                                DIR_BOUNDARY,
                                edge_weights,
                            ) / 2) as u32;
                            if d_cur.saturating_add(u64::from(bw)) == target {
                                end_state = Some(s);
                                add_boundary = true;
                                break;
                            }
                        }
                    }
                }
                if IS_TORUS {
                    let row_base = y * w;
                    let lx = if x == 0 { w - 1 } else { x - 1 };
                    let rx = if x + 1 == w { 0 } else { x + 1 };
                    let uy_n = if y == 0 { h - 1 } else { y - 1 };
                    let dy_n = if y + 1 == h { 0 } else { y + 1 };
                    let neighbors = [
                        (row_base + lx, DIR_LEFT, usize::from(x == 0)),
                        (row_base + rx, DIR_RIGHT, usize::from(x + 1 == w)),
                        (uy_n * w + x, DIR_UP, if y == 0 { 2usize } else { 0usize }),
                        (dy_n * w + x, DIR_DOWN, if y + 1 == h { 2usize } else { 0usize }),
                    ];
                    for (nx, dir, p_flip) in neighbors {
                        let ew = (grid.dir_weight_2x_xy::<true, false>(x, y, dir, edge_weights)
                            / 2) as u32;
                        let nd = d_cur.saturating_add(u64::from(ew));
                        if nd <= target {
                            let ns = ((nx as usize) << 2) | (parity ^ p_flip);
                            if nd < dist_u64[ns] {
                                dist_u64[ns] = nd;
                                ps[ns] = s as u32;
                                pd[ns] = dir;
                                heap.push(Reverse((nd, ns)));
                            }
                        }
                    }
                } else {
                    let neighbors = [
                        if x > 0 { Some((node - 1, DIR_LEFT)) } else { None },
                        if x + 1 < w {
                            Some((node + 1, DIR_RIGHT))
                        } else {
                            None
                        },
                        if y > 0 { Some((node - w, DIR_UP)) } else { None },
                        if y + 1 < h {
                            Some((node + w, DIR_DOWN))
                        } else {
                            None
                        },
                    ];
                    for item in neighbors {
                        let Some((nx, dir)) = item else {
                            continue;
                        };
                        let ew = (grid.dir_weight_2x_xy::<false, false>(x, y, dir, edge_weights)
                            / 2) as u32;
                        let nd = d_cur.saturating_add(u64::from(ew));
                        if nd <= target {
                            let ns = nx as usize;
                            if nd < dist_u64[ns] {
                                dist_u64[ns] = nd;
                                ps[ns] = s as u32;
                                pd[ns] = dir;
                                heap.push(Reverse((nd, ns)));
                            }
                        }
                    }
                }
            }
            let Some(mut cur_s) = end_state else {
                return Err(WarpError::CertificateInvalid);
            };
            while cur_s != start_state {
                steps.push(pd[cur_s]);
                cur_s = ps[cur_s] as usize;
            }
            steps.reverse();
            if add_boundary {
                steps.push(DIR_BOUNDARY);
            }
        }
        out.push(steps);
    }
    Ok(out)
}

fn verify_grid_primal_paths<const IS_TORUS: bool, const OPEN_BOUNDARY: bool>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    solution: &MatchingSolution,
) -> Result<(), WarpError> {
    let n_nodes = grid.num_nodes() as usize;
    let state_count = if IS_TORUS { n_nodes * 4 } else { n_nodes };
    let w = grid.width();
    let h = grid.height();

    let mut dist_u32: Vec<u32> = Vec::new();
    let mut touched_u32: Vec<u32> = Vec::new();
    let mut radix_heap: RadixHeap<u32> = RadixHeap::new();

    for pair in &solution.pairs {
        let u = pair.u.0;
        let target = u64::from(pair.weight);
        let (uy, ux) = grid.divmod_width(u);

        match pair.v {
            None => {
                if OPEN_BOUNDARY
                    && (ux == 0 || ux + 1 == w || uy == 0 || uy + 1 == h)
                    && u64::from(
                        (grid.dir_weight_2x_xy::<IS_TORUS, false>(
                            ux,
                            uy,
                            DIR_BOUNDARY,
                            edge_weights,
                        ) / 2) as u32,
                    ) <= target
                {
                    continue;
                }
            }
            Some(v) => {
                let v_id = v.0;
                let target_parity = if IS_TORUS {
                    (pair.torus_crossing[0] as u8) | ((pair.torus_crossing[1] as u8) << 1)
                } else {
                    0
                };
                let mut direct = false;
                if IS_TORUS {
                    let row_base = uy * w;
                    let lx = if ux == 0 { w - 1 } else { ux - 1 };
                    let rx = if ux + 1 == w { 0 } else { ux + 1 };
                    let uy_n = if uy == 0 { h - 1 } else { uy - 1 };
                    let dy_n = if uy + 1 == h { 0 } else { uy + 1 };
                    let neighbors = [
                        (row_base + lx, DIR_LEFT, u8::from(ux == 0)),
                        (row_base + rx, DIR_RIGHT, u8::from(ux + 1 == w)),
                        (uy_n * w + ux, DIR_UP, if uy == 0 { 2u8 } else { 0u8 }),
                        (dy_n * w + ux, DIR_DOWN, if uy + 1 == h { 2u8 } else { 0u8 }),
                    ];
                    for (nx, dir, p_flip) in neighbors {
                        if nx == v_id && p_flip == target_parity {
                            let ew = (grid.dir_weight_2x_xy::<true, false>(
                                ux,
                                uy,
                                dir,
                                edge_weights,
                            ) / 2) as u32;
                            if u64::from(ew) <= target {
                                direct = true;
                                break;
                            }
                        }
                    }
                } else {
                    let neighbors = [
                        if ux > 0 { Some((u - 1, DIR_LEFT)) } else { None },
                        if ux + 1 < w {
                            Some((u + 1, DIR_RIGHT))
                        } else {
                            None
                        },
                        if uy > 0 { Some((u - w, DIR_UP)) } else { None },
                        if uy + 1 < h {
                            Some((u + w, DIR_DOWN))
                        } else {
                            None
                        },
                    ];
                    for item in neighbors {
                        let Some((nx, dir)) = item else {
                            continue;
                        };
                        if nx == v_id {
                            let ew = (grid.dir_weight_2x_xy::<false, false>(
                                ux,
                                uy,
                                dir,
                                edge_weights,
                            ) / 2) as u32;
                            if u64::from(ew) <= target {
                                direct = true;
                                break;
                            }
                        }
                    }
                }
                if direct {
                    continue;
                }
            }
        }

        let target_parity = if IS_TORUS {
            (pair.torus_crossing[0] as usize) | ((pair.torus_crossing[1] as usize) << 1)
        } else {
            0
        };
        let target_state = pair.v.map(|v| {
            if IS_TORUS {
                ((v.0 as usize) << 2) | target_parity
            } else {
                v.0 as usize
            }
        });
        let start_state = if IS_TORUS { (u as usize) << 2 } else { u as usize };

        let reachable = if target < u64::from(u32::MAX) {
            let target_u32 = target as u32;
            if dist_u32.is_empty() {
                dist_u32.resize(state_count, u32::MAX);
            }
            radix_heap.clear();
            touched_u32.clear();
            dist_u32[start_state] = 0;
            touched_u32.push(start_state as u32);
            radix_heap.push(0, start_state as u32);

            let mut found = false;
            while let Some((d_cur, s_u32)) = radix_heap.pop_min() {
                let s = s_u32 as usize;
                if d_cur > dist_u32[s] {
                    continue;
                }
                if d_cur > target_u32 {
                    break;
                }
                let node = if IS_TORUS { s_u32 >> 2 } else { s_u32 };
                let parity = if IS_TORUS { s & 3 } else { 0 };
                let (y, x) = grid.divmod_width(node);
                match target_state {
                    Some(ts) => {
                        if s == ts {
                            found = true;
                            break;
                        }
                    }
                    None => {
                        if OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                            let bw = (grid.dir_weight_2x_xy::<IS_TORUS, false>(
                                x,
                                y,
                                DIR_BOUNDARY,
                                edge_weights,
                            ) / 2) as u32;
                            if u64::from(d_cur) + u64::from(bw) <= target {
                                found = true;
                                break;
                            }
                        }
                    }
                }
                if IS_TORUS {
                    let row_base = y * w;
                    let lx = if x == 0 { w - 1 } else { x - 1 };
                    let rx = if x + 1 == w { 0 } else { x + 1 };
                    let uy_n = if y == 0 { h - 1 } else { y - 1 };
                    let dy_n = if y + 1 == h { 0 } else { y + 1 };
                    let neighbors = [
                        (row_base + lx, DIR_LEFT, usize::from(x == 0)),
                        (row_base + rx, DIR_RIGHT, usize::from(x + 1 == w)),
                        (uy_n * w + x, DIR_UP, if y == 0 { 2usize } else { 0usize }),
                        (dy_n * w + x, DIR_DOWN, if y + 1 == h { 2usize } else { 0usize }),
                    ];
                    for (nx, dir, p_flip) in neighbors {
                        let ew = (grid.dir_weight_2x_xy::<true, false>(
                            x,
                            y,
                            dir,
                            edge_weights,
                        ) / 2) as u32;
                        let nd = u64::from(d_cur) + u64::from(ew);
                        if nd <= target {
                            let ns = ((nx as usize) << 2) | (parity ^ p_flip);
                            let nd_u32 = nd as u32;
                            if nd_u32 < dist_u32[ns] {
                                if dist_u32[ns] == u32::MAX {
                                    touched_u32.push(ns as u32);
                                }
                                dist_u32[ns] = nd_u32;
                                radix_heap.push(nd_u32, ns as u32);
                            }
                        }
                    }
                } else {
                    let neighbors = [
                        if x > 0 { Some((node - 1, DIR_LEFT)) } else { None },
                        if x + 1 < w {
                            Some((node + 1, DIR_RIGHT))
                        } else {
                            None
                        },
                        if y > 0 { Some((node - w, DIR_UP)) } else { None },
                        if y + 1 < h {
                            Some((node + w, DIR_DOWN))
                        } else {
                            None
                        },
                    ];
                    for item in neighbors {
                        let Some((nx, dir)) = item else {
                            continue;
                        };
                        let ew = (grid.dir_weight_2x_xy::<false, false>(
                            x,
                            y,
                            dir,
                            edge_weights,
                        ) / 2) as u32;
                        let nd = u64::from(d_cur) + u64::from(ew);
                        if nd <= target {
                            let ns = nx as usize;
                            let nd_u32 = nd as u32;
                            if nd_u32 < dist_u32[ns] {
                                if dist_u32[ns] == u32::MAX {
                                    touched_u32.push(ns as u32);
                                }
                                dist_u32[ns] = nd_u32;
                                radix_heap.push(nd_u32, ns as u32);
                            }
                        }
                    }
                }
            }

            for &t in &touched_u32 {
                dist_u32[t as usize] = u32::MAX;
            }
            touched_u32.clear();
            radix_heap.clear();
            found
        } else {
            let mut dist_u64 = vec![u64::MAX; state_count];
            let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
            dist_u64[start_state] = 0;
            heap.push(Reverse((0, start_state)));
            let mut found = false;
            while let Some(Reverse((d_cur, s))) = heap.pop() {
                if d_cur > dist_u64[s] {
                    continue;
                }
                if d_cur > target {
                    break;
                }
                let node = if IS_TORUS { (s >> 2) as u32 } else { s as u32 };
                let parity = if IS_TORUS { s & 3 } else { 0 };
                let (y, x) = grid.divmod_width(node);
                match target_state {
                    Some(ts) => {
                        if s == ts {
                            found = true;
                            break;
                        }
                    }
                    None => {
                        if OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                            let bw = (grid.dir_weight_2x_xy::<IS_TORUS, false>(
                                x,
                                y,
                                DIR_BOUNDARY,
                                edge_weights,
                            ) / 2) as u32;
                            if d_cur.saturating_add(u64::from(bw)) <= target {
                                found = true;
                                break;
                            }
                        }
                    }
                }
                if IS_TORUS {
                    let row_base = y * w;
                    let lx = if x == 0 { w - 1 } else { x - 1 };
                    let rx = if x + 1 == w { 0 } else { x + 1 };
                    let uy_n = if y == 0 { h - 1 } else { y - 1 };
                    let dy_n = if y + 1 == h { 0 } else { y + 1 };
                    let neighbors = [
                        (row_base + lx, DIR_LEFT, usize::from(x == 0)),
                        (row_base + rx, DIR_RIGHT, usize::from(x + 1 == w)),
                        (uy_n * w + x, DIR_UP, if y == 0 { 2usize } else { 0usize }),
                        (dy_n * w + x, DIR_DOWN, if y + 1 == h { 2usize } else { 0usize }),
                    ];
                    for (nx, dir, p_flip) in neighbors {
                        let ew = (grid.dir_weight_2x_xy::<true, false>(
                            x,
                            y,
                            dir,
                            edge_weights,
                        ) / 2) as u32;
                        let nd = d_cur.saturating_add(u64::from(ew));
                        if nd <= target {
                            let ns = ((nx as usize) << 2) | (parity ^ p_flip);
                            if nd < dist_u64[ns] {
                                dist_u64[ns] = nd;
                                heap.push(Reverse((nd, ns)));
                            }
                        }
                    }
                } else {
                    let neighbors = [
                        if x > 0 { Some((node - 1, DIR_LEFT)) } else { None },
                        if x + 1 < w {
                            Some((node + 1, DIR_RIGHT))
                        } else {
                            None
                        },
                        if y > 0 { Some((node - w, DIR_UP)) } else { None },
                        if y + 1 < h {
                            Some((node + w, DIR_DOWN))
                        } else {
                            None
                        },
                    ];
                    for item in neighbors {
                        let Some((nx, dir)) = item else {
                            continue;
                        };
                        let ew = (grid.dir_weight_2x_xy::<false, false>(
                            x,
                            y,
                            dir,
                            edge_weights,
                        ) / 2) as u32;
                        let nd = d_cur.saturating_add(u64::from(ew));
                        if nd <= target {
                            let ns = nx as usize;
                            if nd < dist_u64[ns] {
                                dist_u64[ns] = nd;
                                heap.push(Reverse((nd, ns)));
                            }
                        }
                    }
                }
            }
            found
        };

        if !reachable {
            return Err(WarpError::CertificateInvalid);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_grid_moats<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    certificate: &DualCertificate,
    n_blossoms: usize,
    child_off: Vec<u32>,
    child_list: Vec<u32>,
    b_order: Vec<u32>,
) -> Result<(), WarpError> {
    let n_nodes = grid.num_nodes() as usize;
    let n_def = defects.len();
    let total_regions = n_def + n_blossoms;
    let track_owned = n_blossoms > 0;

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

    let mut bfs_buckets: Vec<Vec<u32>> = Vec::new();
    let mut bfs_heap: RadixHeap<u32> = RadixHeap::new();

    for (di, &defect_id) in defects.iter().enumerate() {
        let r = di as u32;
        let d = defect_id.0;
        let ex = reg_excess[d as usize];
        propagate_region::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
            grid,
            edge_weights,
            r,
            &[(d, ex)],
            &mut reg_owner,
            &mut reg_excess,
            &mut reg_head,
            &mut vert_next,
            &mut bfs_buckets,
            &mut bfs_heap,
        )?;
    }

    let w = grid.width();
    let h = grid.height();
    let mut seeds: Vec<(u32, i32)> = Vec::new();
    for bi_u32 in b_order {
        let bi = bi_u32 as usize;
        let r = (n_def + bi) as u32;
        let r_plus1 = r + 1;
        let z = i32::try_from(certificate.blossom_duals[bi].z_2x)
            .map_err(|_| WarpError::WeightOverflow)?;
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
                    .ok_or(WarpError::WeightOverflow)?;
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
                let (y, x) = grid.divmod_width(v);
                let mut is_frontier =
                    OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h);
                if !is_frontier {
                    if IS_TORUS {
                        let row_base = y * w;
                        let lx = if x == 0 { w - 1 } else { x - 1 };
                        let rx = if x + 1 == w { 0 } else { x + 1 };
                        let uy = if y == 0 { h - 1 } else { y - 1 };
                        let dy = if y + 1 == h { 0 } else { y + 1 };
                        if reg_owner[(row_base + lx) as usize] != r_plus1
                            || reg_owner[(row_base + rx) as usize] != r_plus1
                            || reg_owner[(uy * w + x) as usize] != r_plus1
                            || reg_owner[(dy * w + x) as usize] != r_plus1
                        {
                            is_frontier = true;
                        }
                    } else if (x > 0 && reg_owner[vi - 1] != r_plus1)
                        || (x + 1 < w && reg_owner[vi + 1] != r_plus1)
                        || (y > 0 && reg_owner[vi - w as usize] != r_plus1)
                        || (y + 1 < h && reg_owner[vi + w as usize] != r_plus1)
                    {
                        is_frontier = true;
                    }
                }
                if is_frontier {
                    seeds.push((v, reg_excess[vi]));
                }
                v = vert_next[vi];
            }
            propagate_region::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT>(
                grid,
                edge_weights,
                r,
                &seeds,
                &mut reg_owner,
                &mut reg_excess,
                &mut reg_head,
                &mut vert_next,
                &mut bfs_buckets,
                &mut bfs_heap,
            )?;
        }
    }

    drop(child_off);
    drop(child_list);
    drop(seeds);
    drop(bfs_buckets);
    drop(bfs_heap);
    drop(reg_head);
    drop(vert_next);

    for y in 0..h {
        let row_base = y * w;
        let is_y_perim = y == 0 || y + 1 == h;
        let down_row = if y + 1 < h { row_base + w } else { 0 };
        for x in 0..w {
            let u = row_base + x;
            let ui = u as usize;
            let ou = reg_owner[ui];
            let ex_u = if ou == 0 { 0 } else { reg_excess[ui] };
            if OPEN_BOUNDARY && ou != 0 && (is_y_perim || x == 0 || x + 1 == w) {
                let bw = grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                    x,
                    y,
                    DIR_BOUNDARY,
                    edge_weights,
                );
                if ex_u > bw {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            if IS_TORUS || x + 1 < w {
                let v = if x + 1 < w { u + 1 } else { row_base };
                let vi = v as usize;
                let ov = reg_owner[vi];
                if ou != ov {
                    let ex_v = if ov == 0 { 0 } else { reg_excess[vi] };
                    let w_2x = grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                        x,
                        y,
                        DIR_RIGHT,
                        edge_weights,
                    );
                    if i64::from(ex_u) + i64::from(ex_v) > i64::from(w_2x) {
                        return Err(WarpError::CertificateInvalid);
                    }
                }
            }
            if IS_TORUS || y + 1 < h {
                let v = down_row + x;
                let vi = v as usize;
                let ov = reg_owner[vi];
                if ou != ov {
                    let ex_v = if ov == 0 { 0 } else { reg_excess[vi] };
                    let w_2x = grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(
                        x,
                        y,
                        DIR_DOWN,
                        edge_weights,
                    );
                    if i64::from(ex_u) + i64::from(ex_v) > i64::from(w_2x) {
                        return Err(WarpError::CertificateInvalid);
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn relax_vertex<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
    F: FnMut(i32, u32),
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    r: u32,
    u: u32,
    cur_ex: i32,
    reg_owner: &mut [u32],
    reg_excess: &mut [i32],
    reg_head: &mut [u32],
    vert_next: &mut [u32],
    mut push_fn: F,
) -> Result<(), WarpError> {
    let r_plus1 = r + 1;
    let ui = u as usize;
    if reg_owner[ui] != r_plus1 || reg_excess[ui] != cur_ex {
        return Ok(());
    }
    let w = grid.width();
    let h = grid.height();
    let (y, x) = grid.divmod_width(u);
    if OPEN_BOUNDARY && (x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
        let bw =
            grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(x, y, DIR_BOUNDARY, edge_weights);
        if cur_ex > bw {
            return Err(WarpError::CertificateInvalid);
        }
    }
    let row_base = y * w;
    let neighbors: [Option<(u32, u8)>; 4] = if IS_TORUS {
        let lx = if x == 0 { w - 1 } else { x - 1 };
        let rx = if x + 1 == w { 0 } else { x + 1 };
        let uy = if y == 0 { h - 1 } else { y - 1 };
        let dy = if y + 1 == h { 0 } else { y + 1 };
        [
            Some((row_base + lx, DIR_LEFT)),
            Some((row_base + rx, DIR_RIGHT)),
            Some((uy * w + x, DIR_UP)),
            Some((dy * w + x, DIR_DOWN)),
        ]
    } else {
        [
            if x > 0 { Some((u - 1, DIR_LEFT)) } else { None },
            if x + 1 < w {
                Some((u + 1, DIR_RIGHT))
            } else {
                None
            },
            if y > 0 { Some((u - w, DIR_UP)) } else { None },
            if y + 1 < h {
                Some((u + w, DIR_DOWN))
            } else {
                None
            },
        ]
    };
    for item in neighbors {
        let Some((v, dir)) = item else {
            continue;
        };
        let vi = v as usize;
        let w_2x = grid.dir_weight_2x_xy::<IS_TORUS, UNIT_WEIGHT>(x, y, dir, edge_weights);
        let ov = reg_owner[vi];
        if ov == r_plus1 {
            let cand = cur_ex - w_2x;
            if cand > reg_excess[vi] {
                reg_excess[vi] = cand;
                push_fn(cand, v);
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
                push_fn(cand, v);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn propagate_region<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    edge_weights: Option<&GridEdgeWeights>,
    r: u32,
    seeds: &[(u32, i32)],
    reg_owner: &mut [u32],
    reg_excess: &mut [i32],
    reg_head: &mut [u32],
    vert_next: &mut [u32],
    bfs_buckets: &mut Vec<Vec<u32>>,
    bfs_heap: &mut RadixHeap<u32>,
) -> Result<(), WarpError> {
    if seeds.is_empty() {
        return Ok(());
    }
    let mut max_ex = 0i32;
    for &(_, ex) in seeds {
        if ex < 0 {
            return Err(WarpError::CertificateInvalid);
        }
        if ex > max_ex {
            max_ex = ex;
        }
    }

    if !UNIT_WEIGHT || max_ex > BUCKET_MAX_EXCESS {
        bfs_heap.clear();
        let max_ex_i64 = i64::from(max_ex);
        for &(v, ex) in seeds {
            let key = u32::try_from(max_ex_i64 - i64::from(ex))
                .map_err(|_| WarpError::WeightOverflow)?;
            bfs_heap.push(key, v);
        }
        while let Some((dist_key, u)) = bfs_heap.pop_min() {
            let cur_ex = (max_ex_i64 - i64::from(dist_key)) as i32;
            relax_vertex::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                edge_weights,
                r,
                u,
                cur_ex,
                reg_owner,
                reg_excess,
                reg_head,
                vert_next,
                |cand, v| {
                    let next_key = (max_ex_i64 - i64::from(cand)) as u32;
                    bfs_heap.push(next_key, v);
                },
            )?;
        }
        return Ok(());
    }

    let needed = (max_ex as usize) + 1;
    if bfs_buckets.len() < needed {
        bfs_buckets.resize_with(needed, Vec::new);
    }
    let mut queued = 0usize;
    for &(v, ex) in seeds {
        bfs_buckets[ex as usize].push(v);
        queued += 1;
    }

    let mut cur_ex = max_ex;
    while cur_ex >= 0 && queued > 0 {
        while let Some(u) = bfs_buckets[cur_ex as usize].pop() {
            queued -= 1;
            relax_vertex::<IS_TORUS, OPEN_BOUNDARY, UNIT_WEIGHT, _>(
                grid,
                edge_weights,
                r,
                u,
                cur_ex,
                reg_owner,
                reg_excess,
                reg_head,
                vert_next,
                |cand, v| {
                    bfs_buckets[cand as usize].push(v);
                    queued += 1;
                },
            )?;
        }
        if bfs_buckets[cur_ex as usize].capacity() > BUCKET_SHRINK_THRESHOLD {
            bfs_buckets[cur_ex as usize].shrink_to(BUCKET_SHRINK_TARGET);
        }
        cur_ex -= 1;
    }
    debug_assert_eq!(queued, 0);

    Ok(())
}
