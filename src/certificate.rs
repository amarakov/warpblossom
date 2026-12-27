use crate::arena::NONE_U32;
use crate::grid::{ImplicitGrid, DIR_BOUNDARY};
use crate::traits::DualGridMetric;
use crate::types::{
    DualCertificate, GridEdgeWeights, MatchingSolution, NodeId, WarpError, WeightMode,
};
use std::collections::HashMap;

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
    let mut calc_winding = [false, false];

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
                if unit_weight {
                    let (dist, cross) = grid.manhattan_distance(pair.u, v);
                    if pair.weight != dist || pair.torus_crossing != cross {
                        return Err(WarpError::CertificateInvalid);
                    }
                }
                if is_torus {
                    calc_winding[0] ^= pair.torus_crossing[0];
                    calc_winding[1] ^= pair.torus_crossing[1];
                }
            }
            None => {
                if !open_boundary {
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
    if sum_weight != solution.total_weight || sum_weight != certificate.primal_weight {
        return Err(WarpError::CertificateInvalid);
    }
    let expected_winding = if is_torus { Some(calc_winding) } else { None };
    if solution.homology_winding != expected_winding {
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

    match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => verify_grid_moats::<true, false, true>(
            grid,
            defects,
            None,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (false, false, true) => verify_grid_moats::<false, false, true>(
            grid,
            defects,
            None,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (false, true, true) => verify_grid_moats::<false, true, true>(
            grid,
            defects,
            None,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (true, false, false) => verify_grid_moats::<true, false, false>(
            grid,
            defects,
            edge_weights,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (false, false, false) => verify_grid_moats::<false, false, false>(
            grid,
            defects,
            edge_weights,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (false, true, false) => verify_grid_moats::<false, true, false>(
            grid,
            defects,
            edge_weights,
            certificate,
            &b_parent,
            &b_depth,
            &deepest_blossom,
        ),
        (true, true, _) => Err(WarpError::InvalidDimensions),
    }
}

fn verify_grid_moats<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    certificate: &DualCertificate,
    b_parent: &[u32],
    b_depth: &[u32],
    deepest_blossom: &[u32],
) -> Result<(), WarpError> {
    let n_nodes = grid.num_nodes() as usize;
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

    let mut bfs_buckets: Vec<Vec<u32>> = Vec::new();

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
                reg_excess[vi] += z;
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
                let mut is_frontier = OPEN_BOUNDARY && grid.is_perimeter(v);
                if !is_frontier {
                    for dir in 0..4u8 {
                        if let Some(nbr) = grid.neighbor_dir::<IS_TORUS>(v, dir) {
                            if reg_owner[nbr as usize] != r {
                                is_frontier = true;
                                break;
                            }
                        }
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
            )?;
        }
    }

    for u in 0..(n_nodes as u32) {
        let ou = reg_owner[u as usize];
        let ex_u = if ou == NONE_U32 { 0 } else { reg_excess[u as usize] };
        if OPEN_BOUNDARY && ou != NONE_U32 && grid.is_perimeter(u) {
            let bw = grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, DIR_BOUNDARY, edge_weights);
            if ex_u > bw {
                return Err(WarpError::CertificateInvalid);
            }
        }
        for dir in 0..4u8 {
            if let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                if v < u {
                    continue;
                }
                let ov = reg_owner[v as usize];
                if ou != ov {
                    let ex_v = if ov == NONE_U32 { 0 } else { reg_excess[v as usize] };
                    let w_2x = grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, dir, edge_weights);
                    if ex_u + ex_v > w_2x {
                        return Err(WarpError::CertificateInvalid);
                    }
                }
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
            let ui = u as usize;
            if reg_owner[ui] != r || reg_excess[ui] != cur_ex {
                continue;
            }
            if OPEN_BOUNDARY && grid.is_perimeter(u) {
                let bw =
                    grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, DIR_BOUNDARY, edge_weights);
                if cur_ex > bw {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            for dir in 0..4u8 {
                let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) else {
                    continue;
                };
                let vi = v as usize;
                let w_2x = grid.dir_weight_2x::<IS_TORUS, UNIT_WEIGHT>(u, dir, edge_weights);
                let ov = reg_owner[vi];
                if ov == r {
                    let cand = cur_ex - w_2x;
                    if cand > reg_excess[vi] {
                        reg_excess[vi] = cand;
                        bfs_buckets[cand as usize].push(v);
                        queued += 1;
                    }
                } else if ov != NONE_U32 {
                    if cur_ex + reg_excess[vi] > w_2x {
                        return Err(WarpError::CertificateInvalid);
                    }
                } else if cur_ex >= w_2x {
                    let cand = cur_ex - w_2x;
                    reg_owner[vi] = r;
                    reg_excess[vi] = cand;
                    vert_next[vi] = reg_head[r as usize];
                    reg_head[r as usize] = v;
                    if cand > 0 {
                        bfs_buckets[cand as usize].push(v);
                        queued += 1;
                    }
                }
            }
        }
        cur_ex -= 1;
    }

    Ok(())
}
