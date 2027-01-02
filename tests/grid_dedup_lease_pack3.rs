use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig, Topology,
    WarpBlossomSolver, WeightMode, WindowPlacement,
};

fn gen_defects(rng: &mut ChaCha8Rng, n: usize, density: f64, require_even: bool) -> Vec<NodeId> {
    let mut defs = Vec::new();
    for u in 0..n {
        if rng.random::<f64>() < density {
            defs.push(NodeId(u as u32));
        }
    }
    if require_even && (defs.len() & 1) != 0 {
        defs.pop();
    }
    defs
}

fn gen_weights(rng: &mut ChaCha8Rng, topo: Topology, max_w: u16) -> GridEdgeWeights {
    let (w, h) = topo.dimensions();
    let (h_len, v_len) = if topo.is_torus() {
        ((w * h) as usize, (w * h) as usize)
    } else {
        ((h * (w - 1)) as usize, ((h - 1) * w) as usize)
    };
    let horizontal = (0..h_len)
        .map(|_| rng.random_range(1..=max_w))
        .collect::<Vec<_>>();
    let vertical = (0..v_len)
        .map(|_| rng.random_range(1..=max_w))
        .collect::<Vec<_>>();
    GridEdgeWeights {
        horizontal,
        vertical,
    }
}

#[test]
fn issue_88_prematch_deg1_priority_and_wrap_aware_warm_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0088_2027_0001);
    let topos = [
        Topology::PlanarGrid2D {
            width: 32,
            height: 32,
            boundary_mode: BoundaryMode::Free,
        },
        Topology::PlanarGrid2D {
            width: 28,
            height: 28,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
        Topology::TorusGrid2D {
            width: 32,
            height: 32,
        },
    ];

    for topo in topos {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let require_even = !topo.has_open_boundary();
        let d0 = gen_defects(&mut rng, n, 0.35, require_even);
        let d1 = gen_defects(&mut rng, n, 0.25, require_even);

        let mut serial_on = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 1,
                enable_dist1_prematch: true,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            },
        )
        .unwrap();
        let mut serial_off = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 1,
                enable_dist1_prematch: false,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            },
        )
        .unwrap();
        let mut par_on = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 4,
                tile_grid: Some((2, 2)),
                enable_dist1_prematch: true,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            },
        )
        .unwrap();

        let (s_on, c_on) = serial_on.solve_with_certificate(&d0, None).unwrap();
        let (s_off, _) = serial_off.solve_with_certificate(&d0, None).unwrap();
        let (p_on, warm0) = par_on.solve_with_warm_state(&d0, None).unwrap();
        let (pc_sol, pc_on) = par_on.solve_with_certificate(&d0, None).unwrap();
        assert_eq!(s_on.total_weight, s_off.total_weight);
        assert_eq!(s_on.total_weight, p_on.total_weight);
        assert_eq!(pc_sol.total_weight, p_on.total_weight);
        serial_on
            .verify_certificate(&d0, None, &s_on, &c_on)
            .unwrap();
        par_on
            .verify_certificate(&d0, None, &pc_sol, &pc_on)
            .unwrap();

        let (w_sol, _w_next, w_cert) = par_on
            .re_solve_incremental_owned_with_certificate(warm0, &d1, None)
            .unwrap();
        let (ref_sol, _) = serial_off.solve_with_certificate(&d1, None).unwrap();
        assert_eq!(w_sol.total_weight, ref_sol.total_weight);
        par_on
            .verify_certificate(&d1, None, &w_sol, &w_cert)
            .unwrap();
    }
}

#[test]
fn issues_73_84_warm_single_multi_tile_cold_fallback_and_tile_lease_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0073_0084_0002);
    let topo = Topology::TorusGrid2D {
        width: 72,
        height: 72,
    };
    let (w, h) = topo.dimensions();
    let n = (w * h) as usize;
    let ew = gen_weights(&mut rng, topo, 15);
    let d0 = gen_defects(&mut rng, n, 0.16, true);
    let mut d1 = d0.clone();
    for i in 0..20 {
        let idx = (i * 197) % n;
        let nd = NodeId(idx as u32);
        if let Some(pos) = d1.iter().position(|&x| x == nd) {
            d1.remove(pos);
        } else {
            d1.push(nd);
        }
    }
    if (d1.len() & 1) != 0 {
        d1.pop();
    }
    let d_far = vec![NodeId(0), NodeId(w * 20 + 25), NodeId(w * 50 + 50), NodeId(w * 65 + 60)];

    let mut serial = WarpBlossomSolver::new(
        topo,
        WeightMode::SmallIntegerWeight {
            max_edge_weight: 15,
        },
        SolverConfig {
            parallel_threads: 1,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        },
    )
    .unwrap();
    let mut parallel = WarpBlossomSolver::new(
        topo,
        WeightMode::SmallIntegerWeight {
            max_edge_weight: 15,
        },
        SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((2, 2)),
            verify_certificate_debug: true,
            ..SolverConfig::default()
        },
    )
    .unwrap();

    let (sol0, warm0) = parallel.solve_with_warm_state(&d0, Some(&ew)).unwrap();
    let (sol0_c, cert0) = parallel.solve_with_certificate(&d0, Some(&ew)).unwrap();
    let (ref0, _) = serial.solve_with_certificate(&d0, Some(&ew)).unwrap();
    assert_eq!(sol0.total_weight, ref0.total_weight);
    assert_eq!(sol0_c.total_weight, ref0.total_weight);
    parallel
        .verify_certificate(&d0, Some(&ew), &sol0_c, &cert0)
        .unwrap();

    let (sol1, warm1, cert1) = parallel
        .re_solve_incremental_owned_with_certificate(warm0, &d1, Some(&ew))
        .unwrap();
    let (ref1, _) = serial.solve_with_certificate(&d1, Some(&ew)).unwrap();
    assert_eq!(sol1.total_weight, ref1.total_weight);
    parallel
        .verify_certificate(&d1, Some(&ew), &sol1, &cert1)
        .unwrap();

    let shift = SeamShift {
        axis: SeamAxis::HorizontalY,
        old_seam_index: h / 2,
        new_seam_index: (h / 2 + 3) % h,
        dirty_margin: 1,
        dirty_nodes: d1.iter().copied().take(8).collect(),
    };
    let (sol_sh, warm_sh, cert_sh) = parallel
        .re_solve_shifted_window_owned_with_certificate(warm1, &shift, &d1, Some(&ew))
        .unwrap();
    assert_eq!(sol_sh.total_weight, ref1.total_weight);
    parallel
        .verify_certificate(&d1, Some(&ew), &sol_sh, &cert_sh)
        .unwrap();

    let placement = WindowPlacement::try_new(w, h, 5, 7).unwrap();
    let (sol_fb, warm_fb, cert_fb) = parallel
        .re_solve_window_owned_with_certificate(warm_sh, placement, &d_far, Some(&ew))
        .unwrap();
    let (ref_far, _) = serial.solve_with_certificate(&d_far, Some(&ew)).unwrap();
    assert_eq!(sol_fb.total_weight, ref_far.total_weight);
    parallel
        .verify_certificate(&d_far, Some(&ew), &sol_fb, &cert_fb)
        .unwrap();

    let (sol_empty, warm_empty) = parallel
        .re_solve_incremental_owned(warm_fb, &[], Some(&ew))
        .unwrap();
    assert_eq!(sol_empty.total_weight, 0);
    let (sol_after_empty, _, cert_after_empty) = parallel
        .re_solve_incremental_owned_with_certificate(warm_empty, &d_far, Some(&ew))
        .unwrap();
    assert_eq!(sol_after_empty.total_weight, ref_far.total_weight);
    parallel
        .verify_certificate(&d_far, Some(&ew), &sol_after_empty, &cert_after_empty)
        .unwrap();
}
