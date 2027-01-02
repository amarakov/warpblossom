use crate::arena::NONE_U32;
use crate::grid::{ImplicitGrid, DIR_BOUNDARY, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP};
use crate::radix_heap::RadixHeap;
use crate::traits::DualGridMetric;
use crate::types::{
    DualCertificate, GridEdgeWeights, MatchingSolution, NodeId, WarpError, WeightMode,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const BUCKET_MAX_EXCESS: i32 = 256;
const BUCKET_SHRINK_THRESHOLD: usize = 4096;
const BUCKET_SHRINK_TARGET: usize = 1024;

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
    if n_def.saturating_add(n_blossoms) >= (u32::MAX as usize) {
        return Err(WarpError::CertificateInvalid);
    }

    let (b_parent, b_depth, deepest_blossom, b_prefix_z, hld_head) = if n_blossoms == 0 {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    } else {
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
        let mut membership_count = vec![0u32; n_def];
        let mut seen_member_epoch = vec![0u32; n_def];

        for (bi, b) in certificate.blossom_duals.iter().enumerate() {
            let epoch = (bi + 1) as u32;
            let bd = b_depth[bi];
            for &node in &b.member_nodes {
                let ni = node.0 as usize;
                if ni >= n_nodes || defect_idx[ni] == 0 {
                    return Err(WarpError::CertificateInvalid);
                }
                let di = (defect_idx[ni] - 1) as usize;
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
        drop(membership_count);
        drop(seen_member_epoch);

        let mut b_child_off = vec![0u32; n_blossoms + 1];
        let mut b_roots: Vec<usize> = Vec::new();
        for (i, &p) in b_parent.iter().enumerate() {
            if p == NONE_U32 {
                b_roots.push(i);
            } else {
                b_child_off[(p as usize) + 1] += 1;
            }
        }
        for i in 0..n_blossoms {
            b_child_off[i + 1] += b_child_off[i];
        }
        let mut b_child_list = vec![0u32; b_child_off[n_blossoms] as usize];
        let mut b_child_cur = b_child_off[..n_blossoms].to_vec();
        for (i, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = b_child_cur[pi] as usize;
                b_child_list[pos] = i as u32;
                b_child_cur[pi] = (pos + 1) as u32;
            }
        }
        drop(b_child_cur);

        let mut tin = vec![0u32; n_blossoms];
        let mut tout = vec![0u32; n_blossoms];
        let mut b_prefix_z = vec![0i64; n_blossoms];
        let mut sub_size = vec![1u32; n_blossoms];
        let mut heavy_child = vec![NONE_U32; n_blossoms];
        let mut timer = 0u32;
        let mut euler_stack: Vec<(usize, bool)> = Vec::with_capacity(n_blossoms * 2);
        for &root in &b_roots {
            b_prefix_z[root] = i64::from(certificate.blossom_duals[root].z_2x);
            euler_stack.push((root, false));
            while let Some((node, exiting)) = euler_stack.pop() {
                let c_lo = b_child_off[node] as usize;
                let c_hi = b_child_off[node + 1] as usize;
                if exiting {
                    tout[node] = timer;
                    let mut best_c = NONE_U32;
                    let mut best_sz = 0u32;
                    let mut sz = 1u32;
                    for &child_u32 in &b_child_list[c_lo..c_hi] {
                        let csz = sub_size[child_u32 as usize];
                        sz += csz;
                        if csz > best_sz {
                            best_sz = csz;
                            best_c = child_u32;
                        }
                    }
                    sub_size[node] = sz;
                    heavy_child[node] = best_c;
                } else {
                    timer += 1;
                    tin[node] = timer;
                    euler_stack.push((node, true));
                    let node_z = b_prefix_z[node];
                    for &child_u32 in &b_child_list[c_lo..c_hi] {
                        let child = child_u32 as usize;
                        b_prefix_z[child] = node_z
                            .checked_add(i64::from(certificate.blossom_duals[child].z_2x))
                            .ok_or(WarpError::WeightOverflow)?;
                        euler_stack.push((child, false));
                    }
                }
            }
        }
        drop(sub_size);
        drop(euler_stack);

        let mut hld_head = vec![NONE_U32; n_blossoms];
        let mut hld_stack: Vec<(usize, u32)> = Vec::with_capacity(n_blossoms);
        for &root in &b_roots {
            hld_stack.push((root, root as u32));
            while let Some((node, head)) = hld_stack.pop() {
                hld_head[node] = head;
                let hc = heavy_child[node];
                let c_lo = b_child_off[node] as usize;
                let c_hi = b_child_off[node + 1] as usize;
                for &child_u32 in &b_child_list[c_lo..c_hi] {
                    let child_head = if child_u32 == hc { head } else { child_u32 };
                    hld_stack.push((child_u32 as usize, child_head));
                }
            }
        }
        drop(hld_stack);
        drop(heavy_child);
        drop(b_child_off);
        drop(b_child_list);
        drop(b_roots);

        for (bi, b) in certificate.blossom_duals.iter().enumerate() {
            let bi_in = tin[bi];
            let bi_out = tout[bi];
            for &node in &b.member_nodes {
                let di = (defect_idx[node.0 as usize] - 1) as usize;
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
        drop(tin);
        drop(tout);

        (b_parent, b_depth, deepest_blossom, b_prefix_z, hld_head)
    };

    let mut dual_sum = 0i64;
    for &d in defects {
        dual_sum = dual_sum
            .checked_add(i64::from(certificate.node_duals_2x[d.0 as usize]))
            .ok_or(WarpError::WeightOverflow)?;
    }
    for b in &certificate.blossom_duals {
        dual_sum = dual_sum
            .checked_add(i64::from(b.z_2x))
            .ok_or(WarpError::WeightOverflow)?;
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

    for pair in &solution.pairs {
        let du = (defect_idx[pair.u.0 as usize] - 1) as usize;
        let yu = i64::from(certificate.node_duals_2x[pair.u.0 as usize]);
        let bu = if n_blossoms == 0 {
            NONE_U32
        } else {
            deepest_blossom[du]
        };
        let sum_u_all = if bu == NONE_U32 {
            0
        } else {
            b_prefix_z[bu as usize]
        };
        match pair.v {
            Some(v) => {
                let dv = (defect_idx[v.0 as usize] - 1) as usize;
                let yv = i64::from(certificate.node_duals_2x[v.0 as usize]);
                let bv = if n_blossoms == 0 {
                    NONE_U32
                } else {
                    deepest_blossom[dv]
                };
                let sum_v_all = if bv == NONE_U32 {
                    0
                } else {
                    b_prefix_z[bv as usize]
                };
                let lca = if bu == NONE_U32 || bv == NONE_U32 {
                    NONE_U32
                } else if bu == bv {
                    bu
                } else {
                    let mut u = bu;
                    let mut w_node = bv;
                    loop {
                        let hu = hld_head[u as usize];
                        let hw = hld_head[w_node as usize];
                        if hu == hw {
                            break if b_depth[u as usize] <= b_depth[w_node as usize] {
                                u
                            } else {
                                w_node
                            };
                        }
                        if b_depth[hu as usize] >= b_depth[hw as usize] {
                            u = b_parent[hu as usize];
                            if u == NONE_U32 {
                                break NONE_U32;
                            }
                        } else {
                            w_node = b_parent[hw as usize];
                            if w_node == NONE_U32 {
                                break NONE_U32;
                            }
                        }
                    }
                };
                let lca_z = if lca == NONE_U32 {
                    0
                } else {
                    b_prefix_z[lca as usize]
                };
                let total = yu + yv + (sum_u_all - lca_z) + (sum_v_all - lca_z);
                if total != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
            None => {
                let total_u = yu + sum_u_all;
                if total_u != i64::from(pair.weight) * 2 {
                    return Err(WarpError::CertificateInvalid);
                }
            }
        }
    }
    drop(defect_idx);
    drop(hld_head);
    drop(b_prefix_z);

    match (is_torus, open_boundary, unit_weight) {
        (true, false, true) => verify_grid_moats::<true, false, true>(
            grid,
            defects,
            None,
            certificate,
            b_parent,
            b_depth,
            deepest_blossom,
        ),
        (false, false, true) => verify_grid_moats::<false, false, true>(
            grid,
            defects,
            None,
            certificate,
            b_parent,
            b_depth,
            deepest_blossom,
        ),
        (false, true, true) => verify_grid_moats::<false, true, true>(
            grid,
            defects,
            None,
            certificate,
            b_parent,
            b_depth,
            deepest_blossom,
        ),
        (true, false, false) => {
            verify_grid_moats::<true, false, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                b_parent,
                b_depth,
                deepest_blossom,
            )?;
            verify_grid_primal_paths::<true, false>(grid, edge_weights, solution)
        }
        (false, false, false) => {
            verify_grid_moats::<false, false, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                b_parent,
                b_depth,
                deepest_blossom,
            )?;
            verify_grid_primal_paths::<false, false>(grid, edge_weights, solution)
        }
        (false, true, false) => {
            verify_grid_moats::<false, true, false>(
                grid,
                defects,
                edge_weights,
                certificate,
                b_parent,
                b_depth,
                deepest_blossom,
            )?;
            verify_grid_primal_paths::<false, true>(grid, edge_weights, solution)
        }
        (true, true, _) => Err(WarpError::InvalidDimensions),
    }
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

fn verify_grid_moats<
    const IS_TORUS: bool,
    const OPEN_BOUNDARY: bool,
    const UNIT_WEIGHT: bool,
>(
    grid: &ImplicitGrid,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    certificate: &DualCertificate,
    b_parent: Vec<u32>,
    b_depth: Vec<u32>,
    deepest_blossom: Vec<u32>,
) -> Result<(), WarpError> {
    let n_nodes = grid.num_nodes() as usize;
    let n_def = defects.len();
    let n_blossoms = certificate.blossom_duals.len();
    let total_regions = n_def + n_blossoms;
    let track_owned = n_blossoms > 0;

    let (child_off, child_list, b_order) = if n_blossoms == 0 {
        drop(deepest_blossom);
        drop(b_parent);
        drop(b_depth);
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        let mut child_off = vec![0u32; n_blossoms + 1];
        for &db in &deepest_blossom {
            if db != NONE_U32 {
                child_off[(db as usize) + 1] += 1;
            }
        }
        for &p in &b_parent {
            if p != NONE_U32 {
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
        drop(deepest_blossom);
        for (bi, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = child_cur[pi] as usize;
                child_list[pos] = (n_def + bi) as u32;
                child_cur[pi] = (pos + 1) as u32;
            }
        }
        drop(b_parent);
        drop(child_cur);

        let mut b_order: Vec<u32> = (0..(n_blossoms as u32)).collect();
        b_order.sort_by(|&a, &b| b_depth[b as usize].cmp(&b_depth[a as usize]));
        drop(b_depth);
        (child_off, child_list, b_order)
    };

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
