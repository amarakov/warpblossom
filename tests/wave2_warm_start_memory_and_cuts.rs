use warpblossom::{
    BoundaryMode, DualCertificate, GridEdgeWeights, MatchingSolution, NodeId, SeamAxis, SeamShift,
    SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode, WindowPlacement,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_range(&mut self, upper: u32) -> u32 {
        (self.next_u64() % u64::from(upper)) as u32
    }
}

fn gen_defects(
    width: u32,
    height: u32,
    count: usize,
    seed: u64,
    even: bool,
) -> Vec<NodeId> {
    let n = (width as usize) * (height as usize);
    let mut target = count.min(n);
    if even && (target & 1) != 0 {
        target -= 1;
    }
    let mut used = vec![false; n];
    let mut out = Vec::with_capacity(target);
    let mut rng = XorShift64::new(seed);
    while out.len() < target {
        let v = rng.next_range(n as u32) as usize;
        if !used[v] {
            used[v] = true;
            out.push(NodeId(v as u32));
        }
    }
    out
}

fn gen_weights(topo: Topology, max_w: u16, seed: u64) -> GridEdgeWeights {
    let (w, h) = topo.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let (nh, nv) = if topo.is_torus() {
        (h_usize * w_usize, h_usize * w_usize)
    } else {
        (
            h_usize * w_usize.saturating_sub(1),
            h_usize.saturating_sub(1) * w_usize,
        )
    };
    let mut rng = XorShift64::new(seed);
    let mut horizontal = Vec::with_capacity(nh);
    for _ in 0..nh {
        horizontal.push((rng.next_range(u32::from(max_w)) as u16) + 1);
    }
    let mut vertical = Vec::with_capacity(nv);
    for _ in 0..nv {
        vertical.push((rng.next_range(u32::from(max_w)) as u16) + 1);
    }
    GridEdgeWeights {
        horizontal,
        vertical,
    }
}

fn extract_window_defects_and_weights(
    torus_w: u32,
    torus_h: u32,
    torus_defects: &[NodeId],
    torus_ew: Option<&GridEdgeWeights>,
    new_topo: Topology,
    placement: WindowPlacement,
) -> (Vec<NodeId>, Option<GridEdgeWeights>) {
    let (nw, nh) = new_topo.dimensions();
    let mut defs = Vec::new();
    for &d in torus_defects {
        let tx = d.0 % torus_w;
        let ty = d.0 / torus_w;
        let gx = (tx + torus_w - placement.origin_x()) % torus_w;
        let gy = (ty + torus_h - placement.origin_y()) % torus_h;
        if gx < nw && gy < nh {
            defs.push(NodeId(gy * nw + gx));
        }
    }
    let ew_opt = torus_ew.map(|tew| {
        let tw = torus_w as usize;
        let th = torus_h as usize;
        let nw_u = nw as usize;
        let nh_u = nh as usize;
        let h_stride = if new_topo.is_torus() {
            nw_u
        } else {
            nw_u.saturating_sub(1)
        };
        let v_rows = if new_topo.is_torus() {
            nh_u
        } else {
            nh_u.saturating_sub(1)
        };
        let mut horizontal = Vec::with_capacity(nh_u * h_stride);
        for gy in 0..nh_u {
            let ty = ((placement.origin_y() as usize) + gy) % th;
            for gx in 0..h_stride {
                let tx = ((placement.origin_x() as usize) + gx) % tw;
                horizontal.push(tew.horizontal[ty * tw + tx]);
            }
        }
        let mut vertical = Vec::with_capacity(v_rows * nw_u);
        for gy in 0..v_rows {
            let ty = ((placement.origin_y() as usize) + gy) % th;
            for gx in 0..nw_u {
                let tx = ((placement.origin_x() as usize) + gx) % tw;
                vertical.push(tew.vertical[ty * tw + tx]);
            }
        }
        GridEdgeWeights {
            horizontal,
            vertical,
        }
    });
    (defs, ew_opt)
}

fn assert_warm_state_exact_parity(
    topo: Topology,
    defects: &[NodeId],
    sol: &MatchingSolution,
    cert: &DualCertificate,
    warm: &WarmState,
) {
    let (w, h) = topo.dimensions();
    let n_nodes = (w as usize) * (h as usize);

    assert_eq!(warm.topology(), topo);
    assert_eq!(warm.node_duals_2x(), cert.node_duals_2x.as_slice());
    assert_eq!(warm.blossom_duals(), cert.blossom_duals.as_slice());

    let mut expected_mate = vec![NodeId::NONE; n_nodes];
    for p in &sol.pairs {
        if let Some(v) = p.v {
            expected_mate[p.u.index()] = v;
            expected_mate[v.index()] = p.u;
        }
    }
    assert_eq!(warm.mate_node(), expected_mate.as_slice());

    let mut expected_flags = vec![0u64; n_nodes.div_ceil(64)];
    for &d in defects {
        let idx = d.index();
        expected_flags[idx >> 6] |= 1u64 << (idx & 63);
    }
    assert_eq!(warm.defect_flags(), expected_flags.as_slice());

    let cloned = warm.clone();
    assert_eq!(cloned.node_duals_2x(), cert.node_duals_2x.as_slice());
    assert_eq!(cloned.mate_node(), expected_mate.as_slice());
    assert_eq!(cloned.blossom_duals(), cert.blossom_duals.as_slice());
    assert_eq!(cloned.defect_flags(), expected_flags.as_slice());
}

fn assert_cold_parity(
    topo: Topology,
    weight_mode: WeightMode,
    defects: &[NodeId],
    ew: Option<&GridEdgeWeights>,
    warm_sol: &MatchingSolution,
) {
    let cold_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut cold = WarpBlossomSolver::new(topo, weight_mode, cold_cfg).expect("cold solver");
    let (cold_sol, _cold_cert) = cold
        .solve_with_certificate(defects, ew)
        .expect("cold solve");
    assert_eq!(warm_sol.total_weight, cold_sol.total_weight);
    assert_eq!(warm_sol.dual_objective_2x, cold_sol.dual_objective_2x);
}

#[test]
fn warm_state_traits_and_multithreaded_lazy_sync_reads() {
    fn assert_traits<T: Clone + std::fmt::Debug + Send + Sync + 'static>() {}
    assert_traits::<WarmState>();

    let topo = Topology::TorusGrid2D {
        width: 48,
        height: 48,
    };
    let weight_mode = WeightMode::SmallIntegerWeight { max_edge_weight: 5 };
    let ew = gen_weights(topo, 5, 0x51A7_0001);
    let defects = gen_defects(48, 48, 360, 0x51A7_0002, true);
    let cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((2, 2)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).expect("solver");
    let (sol, warm) = solver
        .solve_with_warm_state(&defects, Some(&ew))
        .expect("warm solve");
    let (sol_cert, cert) = solver
        .solve_with_certificate(&defects, Some(&ew))
        .expect("cert solve");
    assert_eq!(sol.total_weight, sol_cert.total_weight);
    assert_eq!(sol.dual_objective_2x, sol_cert.dual_objective_2x);

    let warm_ref = &warm;
    let mut results = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..8usize {
            handles.push(s.spawn(move || {
                match t & 3 {
                    0 => (
                        warm_ref.node_duals_2x().to_vec(),
                        warm_ref.mate_node().to_vec(),
                        warm_ref.blossom_duals().to_vec(),
                        warm_ref.defect_flags().to_vec(),
                    ),
                    1 => (
                        {
                            let m = warm_ref.mate_node().to_vec();
                            let d = warm_ref.node_duals_2x().to_vec();
                            let b = warm_ref.blossom_duals().to_vec();
                            let f = warm_ref.defect_flags().to_vec();
                            let _ = m;
                            let _ = b;
                            let _ = f;
                            d
                        },
                        warm_ref.mate_node().to_vec(),
                        warm_ref.blossom_duals().to_vec(),
                        warm_ref.defect_flags().to_vec(),
                    ),
                    2 => {
                        let b = warm_ref.blossom_duals().to_vec();
                        let f = warm_ref.defect_flags().to_vec();
                        let d = warm_ref.node_duals_2x().to_vec();
                        let m = warm_ref.mate_node().to_vec();
                        (d, m, b, f)
                    }
                    _ => {
                        let f = warm_ref.defect_flags().to_vec();
                        let d = warm_ref.node_duals_2x().to_vec();
                        let m = warm_ref.mate_node().to_vec();
                        let b = warm_ref.blossom_duals().to_vec();
                        (d, m, b, f)
                    }
                }
            }));
        }
        for h in handles {
            results.push(h.join().expect("thread join"));
        }
    });

    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }

    let mut expected_mate = vec![NodeId::NONE; 48 * 48];
    for p in &sol.pairs {
        if let Some(v) = p.v {
            expected_mate[p.u.index()] = v;
            expected_mate[v.index()] = p.u;
        }
    }
    assert_eq!(warm.mate_node(), expected_mate.as_slice());

    let mut expected_flags = vec![0u64; (48 * 48usize).div_ceil(64)];
    for &d in &defects {
        expected_flags[d.index() >> 6] |= 1u64 << (d.index() & 63);
    }
    assert_eq!(warm.defect_flags(), expected_flags.as_slice());
    assert!(!warm.blossom_duals().is_empty());

    let debug_str = format!("{:?}", warm.topology());
    assert!(debug_str.contains("TorusGrid2D"));
    assert_eq!(warm.node_duals_2x().len(), cert.node_duals_2x.len());
}

#[test]
fn lazy_warm_state_exact_parity_across_topologies_weights_and_zero_defects() {
    let cases = [
        (
            Topology::TorusGrid2D {
                width: 32,
                height: 32,
            },
            WeightMode::UnitWeight,
            false,
            1usize,
        ),
        (
            Topology::TorusGrid2D {
                width: 36,
                height: 28,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 6 },
            false,
            1usize,
        ),
        (
            Topology::PlanarGrid2D {
                width: 32,
                height: 24,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            false,
            1usize,
        ),
        (
            Topology::PlanarGrid2D {
                width: 32,
                height: 24,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            true,
            1usize,
        ),
        (
            Topology::PlanarGrid2D {
                width: 32,
                height: 28,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
            true,
            1usize,
        ),
        (
            Topology::TorusGrid2D {
                width: 64,
                height: 64,
            },
            WeightMode::UnitWeight,
            false,
            4usize,
        ),
        (
            Topology::PlanarGrid2D {
                width: 64,
                height: 64,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 4 },
            true,
            4usize,
        ),
    ];

    for (idx, &(topo, weight_mode, allow_odd, threads)) in cases.iter().enumerate() {
        let (w, h) = topo.dimensions();
        let ew = match weight_mode {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(topo, max_edge_weight, 0xCAFE_0000 + (idx as u64)))
            }
        };
        let cfg = SolverConfig {
            parallel_threads: threads,
            tile_grid: if threads > 1 { Some((2, 2)) } else { None },
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).expect("solver");

        let (empty_sol, empty_warm) = solver
            .solve_with_warm_state(&[], ew.as_ref())
            .expect("empty solve");
        let empty_cert = DualCertificate {
            node_duals_2x: vec![0; (w as usize) * (h as usize)],
            blossom_duals: Vec::new(),
            primal_weight: 0,
            dual_objective_2x: 0,
            pair_step_witnesses: None,
        };
        assert_warm_state_exact_parity(topo, &[], &empty_sol, &empty_cert, &empty_warm);

        let count = if allow_odd { 171 } else { 180 };
        let defects = gen_defects(w, h, count, 0xBEEF_0000 + (idx as u64), !allow_odd);
        let (sol1, warm1, cert1) = solver
            .re_solve_incremental_with_certificate(&empty_warm, &defects, ew.as_ref())
            .expect("from empty");
        assert_warm_state_exact_parity(topo, &defects, &sol1, &cert1, &warm1);

        let mut defects2 = defects.clone();
        defects2.truncate(defects2.len() - 6);
        let extra = gen_defects(w, h, 30, 0xFEED_0000 + (idx as u64), false);
        for d in extra {
            if !defects2.contains(&d) {
                defects2.push(d);
            }
            if defects2.len() >= count + 4 {
                break;
            }
        }
        if !allow_odd && (defects2.len() & 1) != 0 {
            defects2.pop();
        }
        let (sol2, warm2, cert2) = solver
            .re_solve_incremental_with_certificate(&warm1, &defects2, ew.as_ref())
            .expect("incremental step");
        assert_warm_state_exact_parity(topo, &defects2, &sol2, &cert2, &warm2);
        assert_cold_parity(topo, weight_mode, &defects2, ew.as_ref(), &sol2);

        let (sol_zero, warm_zero, cert_zero) = solver
            .re_solve_incremental_with_certificate(&warm2, &[], ew.as_ref())
            .expect("to empty");
        assert_warm_state_exact_parity(topo, &[], &sol_zero, &cert_zero, &warm_zero);
    }
}

#[test]
fn enforce_warm_tile_cuts_nested_blossoms_across_horizontal_and_vertical_cuts() {
    let configs = [
        (
            Topology::TorusGrid2D {
                width: 96,
                height: 96,
            },
            WeightMode::UnitWeight,
            (2u32, 2u32),
            true,
        ),
        (
            Topology::TorusGrid2D {
                width: 96,
                height: 80,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 7 },
            (2u32, 2u32),
            true,
        ),
        (
            Topology::TorusGrid2D {
                width: 96,
                height: 96,
            },
            WeightMode::UnitWeight,
            (4u32, 2u32),
            false,
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 96,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
            (2u32, 4u32),
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 80,
                height: 96,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 6 },
            (2u32, 2u32),
            true,
        ),
    ];

    for (case_idx, &(topo, weight_mode, tile_grid, retain_blossoms)) in configs.iter().enumerate() {
        let (w, h) = topo.dimensions();
        let allow_odd = topo.has_open_boundary();
        let ew = match weight_mode {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(topo, max_edge_weight, 0x1111_0000 + (case_idx as u64)))
            }
        };

        let mut used = vec![false; (w as usize) * (h as usize)];
        let mut defects = Vec::new();
        let mut push_pt = |x: u32, y: u32| {
            let id = (y * w + x) as usize;
            if !used[id] {
                used[id] = true;
                defects.push(NodeId(id as u32));
            }
        };

        let cx = w / 2;
        let cy = h / 2;
        for dy in [0u32, 1, 2, 3, 4, 6, 7, 8, 9, 10] {
            for dx in [0u32, 1, 2, 3, 4, 5, 6, 7] {
                let x = (cx - 4 + dx) % w;
                let y = (cy - 5 + dy) % h;
                if ((dx + dy) & 1) == 0 || dx == 3 || dy == 4 {
                    push_pt(x, y);
                }
            }
        }
        for band_y in (4..h - 4).step_by(6) {
            push_pt(cx - 2, band_y);
            push_pt(cx - 1, band_y + 1);
            push_pt(cx, band_y);
            push_pt(cx + 1, band_y + 1);
            push_pt(cx + 2, band_y + 2);
            push_pt(0, band_y);
            push_pt(w - 1, band_y + 1);
            push_pt(w - 2, band_y);
        }
        for band_x in (4..w - 4).step_by(6) {
            push_pt(band_x, cy - 2);
            push_pt(band_x + 1, cy - 1);
            push_pt(band_x, cy);
            push_pt(band_x + 1, cy + 1);
            push_pt(band_x + 2, cy + 2);
            push_pt(band_x, 0);
            push_pt(band_x + 1, h - 1);
            push_pt(band_x, h - 2);
        }
        let mut rng = XorShift64::new(0x2222_0000 + (case_idx as u64));
        while defects.len() < 1100 {
            let v = rng.next_range(w * h) as usize;
            if !used[v] {
                used[v] = true;
                defects.push(NodeId(v as u32));
            }
        }
        if !allow_odd && (defects.len() & 1) != 0 {
            defects.pop();
        }

        let cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some(tile_grid),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            warm_start_retain_blossoms: retain_blossoms,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).expect("solver");
        let (_sol0, warm0) = solver
            .solve_with_warm_state(&defects, ew.as_ref())
            .expect("base solve");
        assert!(!warm0.blossom_duals().is_empty());

        let mut next_defects = Vec::with_capacity(defects.len() + 260);
        let mut next_used = vec![false; (w as usize) * (h as usize)];
        for (i, &d) in defects.iter().enumerate() {
            if i % 7 == 0 && i < 700 {
                continue;
            }
            next_used[d.index()] = true;
            next_defects.push(d);
        }
        let mut added = 0usize;
        while added < 260 {
            let v = rng.next_range(w * h) as usize;
            if !next_used[v] {
                next_used[v] = true;
                next_defects.push(NodeId(v as u32));
                added += 1;
            }
        }
        if !allow_odd && (next_defects.len() & 1) != 0 {
            next_defects.pop();
        }

        let mut next_ew = ew.clone();
        if let Some(ref mut weights) = next_ew {
            let max_w = match weight_mode {
                WeightMode::SmallIntegerWeight { max_edge_weight } => max_edge_weight,
                WeightMode::UnitWeight => 1,
            };
            for k in 0..24usize {
                let h_idx = (rng.next_range(weights.horizontal.len() as u32)) as usize;
                weights.horizontal[h_idx] =
                    ((weights.horizontal[h_idx] % max_w) + 1).max(1);
                if k % 2 == 0 {
                    let v_idx = (rng.next_range(weights.vertical.len() as u32)) as usize;
                    weights.vertical[v_idx] = ((weights.vertical[v_idx] % max_w) + 1).max(1);
                }
            }
        }

        let (sol1, warm1, cert1) = solver
            .re_solve_incremental_with_certificate(&warm0, &next_defects, next_ew.as_ref())
            .expect("warm tiled incremental");

        assert!(warm1.released_defects() >= 200);
        assert!(warm1.retained_defects() > 0);
        assert_warm_state_exact_parity(topo, &next_defects, &sol1, &cert1, &warm1);
        assert_cold_parity(topo, weight_mode, &next_defects, next_ew.as_ref(), &sol1);
    }
}

#[test]
fn identity_placement_weighted_diff_edge_cases_and_seam_shifts() {
    for &(w, h, is_torus) in &[
        (64u32, 48u32, true),
        (48u32, 64u32, false),
        (1u32, 24u32, false),
        (24u32, 1u32, false),
    ] {
        let topo = if is_torus {
            Topology::TorusGrid2D {
                width: w,
                height: h,
            }
        } else {
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::Free,
            }
        };
        let weight_mode = WeightMode::SmallIntegerWeight { max_edge_weight: 8 };
        let ew0 = gen_weights(topo, 8, 0x7777_0000 + u64::from(w * 31 + h));
        let n_def = ((w * h) as usize / 6).max(4) & !1;
        let defs0 = gen_defects(w, h, n_def, 0x8888_0000 + u64::from(w * 17 + h), true);

        let cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).expect("solver");
        let (_s0, warm0) = solver
            .solve_with_warm_state(&defs0, Some(&ew0))
            .expect("init");

        let mut defs1 = defs0.clone();
        if defs1.len() >= 4 {
            defs1.truncate(defs1.len() - 2);
        }
        let (s1, warm1, c1) = solver
            .re_solve_incremental_with_certificate(&warm0, &defs1, Some(&ew0))
            .expect("unchanged weights");
        assert_warm_state_exact_parity(topo, &defs1, &s1, &c1, &warm1);
        assert_cold_parity(topo, weight_mode, &defs1, Some(&ew0), &s1);

        let mut ew1 = ew0.clone();
        if !ew1.horizontal.is_empty() {
            let last_h = ew1.horizontal.len() - 1;
            ew1.horizontal[0] = 1;
            ew1.horizontal[last_h] = 1;
            if is_torus {
                let wrap_col_edge = (w as usize) - 1;
                ew1.horizontal[wrap_col_edge] = 1;
            }
        }
        if !ew1.vertical.is_empty() {
            let last_v = ew1.vertical.len() - 1;
            ew1.vertical[0] = 1;
            ew1.vertical[last_v] = 1;
            if is_torus {
                let wrap_row_edge = ((h as usize) - 1) * (w as usize);
                ew1.vertical[wrap_row_edge] = 1;
            }
        }

        let (s2, warm2, c2) = solver
            .re_solve_incremental_with_certificate(&warm1, &defs1, Some(&ew1))
            .expect("wrap edge weight drop");
        assert_warm_state_exact_parity(topo, &defs1, &s2, &c2, &warm2);
        assert_cold_parity(topo, weight_mode, &defs1, Some(&ew1), &s2);

        if w >= 16 && h >= 16 {
            let mut ew2 = ew1.clone();
            let seam_x = w / 2;
            let h_stride = if is_torus { w as usize } else { (w - 1) as usize };
            for y in 0..(h as usize) {
                if (seam_x as usize) < h_stride {
                    ew2.horizontal[y * h_stride + (seam_x as usize)] = 1;
                }
                if seam_x >= 3 {
                    ew2.horizontal[y * h_stride + ((seam_x - 3) as usize)] = 2;
                }
            }
            let shift = SeamShift {
                axis: SeamAxis::VerticalX,
                old_seam_index: seam_x - 2,
                new_seam_index: seam_x,
                dirty_margin: 2,
                dirty_nodes: vec![NodeId(0), NodeId(w * h - 1)],
            };
            let (s3, warm3, c3) = solver
                .re_solve_shifted_window_with_certificate(&warm2, &shift, &defs1, Some(&ew2))
                .expect("shifted seam weighted");
            assert_warm_state_exact_parity(topo, &defs1, &s3, &c3, &warm3);
            assert_cold_parity(topo, weight_mode, &defs1, Some(&ew2), &s3);

            let shift_y = SeamShift {
                axis: SeamAxis::HorizontalY,
                old_seam_index: h / 2 - 2,
                new_seam_index: h / 2,
                dirty_margin: 2,
                dirty_nodes: vec![NodeId(w / 2)],
            };
            let (s4, warm4, c4) = solver
                .re_solve_shifted_window_with_certificate(&warm3, &shift_y, &defs1, Some(&ew2))
                .expect("shifted seam y");
            assert_warm_state_exact_parity(topo, &defs1, &s4, &c4, &warm4);
            assert_cold_parity(topo, weight_mode, &defs1, Some(&ew2), &s4);
        }
    }
}

#[test]
fn shifted_cropped_window_and_topology_transitions_weighted_and_unit() {
    let torus_w = 80u32;
    let torus_h = 64u32;
    let torus_topo = Topology::TorusGrid2D {
        width: torus_w,
        height: torus_h,
    };

    for &weight_mode in &[
        WeightMode::UnitWeight,
        WeightMode::SmallIntegerWeight { max_edge_weight: 6 },
    ] {
        let torus_ew = match weight_mode {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(torus_topo, max_edge_weight, 0x9999_0001))
            }
        };
        let torus_defs = gen_defects(torus_w, torus_h, 640, 0x9999_0002, true);

        let cfg_par = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut torus_solver =
            WarpBlossomSolver::new(torus_topo, weight_mode, cfg_par).expect("torus solver");
        let (_s0, warm_torus) = torus_solver
            .solve_with_warm_state(&torus_defs, torus_ew.as_ref())
            .expect("torus warm");

        let shifted_torus_place = WindowPlacement::from_origin(torus_w, torus_h, 23, 19);
        let (shifted_defs, mut shifted_ew) = extract_window_defects_and_weights(
            torus_w,
            torus_h,
            &torus_defs,
            torus_ew.as_ref(),
            torus_topo,
            shifted_torus_place,
        );
        if let Some(ref mut ew) = shifted_ew {
            ew.horizontal[0] = 1;
            ew.vertical[torus_w as usize + 5] = 1;
        }
        let (s_sh, warm_sh, c_sh) = torus_solver
            .re_solve_window_with_certificate(
                &warm_torus,
                shifted_torus_place,
                &shifted_defs,
                shifted_ew.as_ref(),
            )
            .expect("shifted torus");
        assert_warm_state_exact_parity(torus_topo, &shifted_defs, &s_sh, &c_sh, &warm_sh);
        assert_cold_parity(
            torus_topo,
            weight_mode,
            &shifted_defs,
            shifted_ew.as_ref(),
            &s_sh,
        );

        let same_size_planar = Topology::PlanarGrid2D {
            width: torus_w,
            height: torus_h,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let p0 = WindowPlacement::from_origin(torus_w, torus_h, 0, 0);
        let (t2p_defs, t2p_ew) = extract_window_defects_and_weights(
            torus_w,
            torus_h,
            &torus_defs,
            torus_ew.as_ref(),
            same_size_planar,
            p0,
        );
        let mut t2p_solver =
            WarpBlossomSolver::new(same_size_planar, weight_mode, cfg_par).expect("t2p");
        let (s_t2p, warm_t2p, c_t2p) = t2p_solver
            .re_solve_window_with_certificate(&warm_torus, p0, &t2p_defs, t2p_ew.as_ref())
            .expect("torus to same-size planar");
        assert_warm_state_exact_parity(same_size_planar, &t2p_defs, &s_t2p, &c_t2p, &warm_t2p);
        assert_cold_parity(
            same_size_planar,
            weight_mode,
            &t2p_defs,
            t2p_ew.as_ref(),
            &s_t2p,
        );

        let cropped_topo = Topology::PlanarGrid2D {
            width: 68,
            height: 56,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        };
        let crop_place_1 = WindowPlacement::from_origin(torus_w, torus_h, 60, 48);
        let (crop_defs_1, mut crop_ew_1) = extract_window_defects_and_weights(
            torus_w,
            torus_h,
            &torus_defs,
            torus_ew.as_ref(),
            cropped_topo,
            crop_place_1,
        );
        if let Some(ref mut ew) = crop_ew_1 {
            let seam_gx = (torus_w - crop_place_1.origin_x()) as usize;
            let h_stride = 67usize;
            for gy in 0..56usize {
                if seam_gx > 0 && seam_gx - 1 < h_stride {
                    ew.horizontal[gy * h_stride + (seam_gx - 1)] = 1;
                }
            }
        }
        let mut crop_solver =
            WarpBlossomSolver::new(cropped_topo, weight_mode, cfg_par).expect("crop solver");
        let (s_c1, warm_c1, c_c1) = crop_solver
            .re_solve_window_with_certificate(
                &warm_torus,
                crop_place_1,
                &crop_defs_1,
                crop_ew_1.as_ref(),
            )
            .expect("wrapped crop 1");
        assert_warm_state_exact_parity(cropped_topo, &crop_defs_1, &s_c1, &c_c1, &warm_c1);
        assert_cold_parity(
            cropped_topo,
            weight_mode,
            &crop_defs_1,
            crop_ew_1.as_ref(),
            &s_c1,
        );

        let crop_place_2 = WindowPlacement::from_origin(torus_w, torus_h, 66, 52);
        let (crop_defs_2, crop_ew_2) = extract_window_defects_and_weights(
            torus_w,
            torus_h,
            &torus_defs,
            torus_ew.as_ref(),
            cropped_topo,
            crop_place_2,
        );
        let (s_c2, warm_c2, c_c2) = crop_solver
            .re_solve_window_with_certificate(
                &warm_c1,
                crop_place_2,
                &crop_defs_2,
                crop_ew_2.as_ref(),
            )
            .expect("planar to shifted planar");
        assert_warm_state_exact_parity(cropped_topo, &crop_defs_2, &s_c2, &c_c2, &warm_c2);
        assert_cold_parity(
            cropped_topo,
            weight_mode,
            &crop_defs_2,
            crop_ew_2.as_ref(),
            &s_c2,
        );
    }
}

#[test]
fn large_single_tile_parallel_copy_identity_and_shifted_parity() {
    let w = 256u32;
    let h = 256u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let weight_mode = WeightMode::SmallIntegerWeight { max_edge_weight: 4 };
    let ew = gen_weights(topo, 4, 0xABCD_1234);
    let defs0 = gen_defects(w, h, 800, 0xABCD_5678, true);

    let cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((1, 1)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).expect("solver");
    let (_s0, warm0) = solver
        .solve_with_warm_state(&defs0, Some(&ew))
        .expect("init 256");

    let mut defs1 = defs0.clone();
    defs1.truncate(defs1.len() - 10);
    let extra = gen_defects(w, h, 24, 0xABCD_9999, false);
    for d in extra {
        if !defs1.contains(&d) {
            defs1.push(d);
        }
        if defs1.len() >= 810 {
            break;
        }
    }
    if (defs1.len() & 1) != 0 {
        defs1.pop();
    }

    let (s_id, warm_id, c_id) = solver
        .re_solve_incremental_with_certificate(&warm0, &defs1, Some(&ew))
        .expect("par copy identity");
    assert!(warm_id.retained_defects() > 500);
    assert_warm_state_exact_parity(topo, &defs1, &s_id, &c_id, &warm_id);
    assert_cold_parity(topo, weight_mode, &defs1, Some(&ew), &s_id);

    let shifted_place = WindowPlacement::from_origin(w, h, 37, 53);
    let (sh_defs, sh_ew) = extract_window_defects_and_weights(
        w,
        h,
        &defs1,
        Some(&ew),
        topo,
        shifted_place,
    );
    let (s_sh, warm_sh, c_sh) = solver
        .re_solve_window_with_certificate(&warm_id, shifted_place, &sh_defs, sh_ew.as_ref())
        .expect("par copy shifted");
    assert!(warm_sh.retained_defects() > 500);
    assert_warm_state_exact_parity(topo, &sh_defs, &s_sh, &c_sh, &warm_sh);
    assert_cold_parity(topo, weight_mode, &sh_defs, sh_ew.as_ref(), &s_sh);
}
