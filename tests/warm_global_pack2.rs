use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, MatchingSolution, MwpmBackend, NodeId, SeamAxis, SeamShift,
    SerialWarpBlossomBackend, SolverConfig, Topology, WarpBlossomSolver, WarpError, WeightMode,
    WindowPlacement,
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

fn mutate_defects(
    rng: &mut ChaCha8Rng,
    n: usize,
    base: &[NodeId],
    flips: usize,
    require_even: bool,
) -> Vec<NodeId> {
    let mut present = vec![false; n];
    for &d in base {
        present[d.0 as usize] = true;
    }
    for _ in 0..flips {
        let u = rng.random_range(0..n);
        present[u] = !present[u];
    }
    let mut out = Vec::new();
    for (u, &on) in present.iter().enumerate() {
        if on {
            out.push(NodeId(u as u32));
        }
    }
    if require_even && (out.len() & 1) != 0 {
        if let Some(last) = out.pop() {
            let _ = last;
        }
    }
    out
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

fn assert_solution_parity(a: &MatchingSolution, b: &MatchingSolution, label: &str) {
    assert_eq!(a.total_weight, b.total_weight, "{label}: total_weight");
    assert_eq!(
        a.dual_objective_2x, b.dual_objective_2x,
        "{label}: dual_objective_2x"
    );
    assert_eq!(
        a.homology_winding, b.homology_winding,
        "{label}: homology_winding"
    );
    assert_eq!(a.pairs, b.pairs, "{label}: pairs");
}

#[test]
fn issue_6_owned_warm_apis_exact_parity_single_and_multi_tile() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0006_2027_0001);
    let cases = [
        (
            Topology::TorusGrid2D {
                width: 16,
                height: 16,
            },
            WeightMode::UnitWeight,
            1,
            None,
        ),
        (
            Topology::PlanarGrid2D {
                width: 16,
                height: 16,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            1,
            None,
        ),
        (
            Topology::PlanarGrid2D {
                width: 16,
                height: 16,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 25,
            },
            1,
            None,
        ),
        (
            Topology::TorusGrid2D {
                width: 24,
                height: 24,
            },
            WeightMode::UnitWeight,
            4,
            Some((2, 2)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 48,
                height: 44,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 30,
            },
            4,
            Some((2, 2)),
        ),
        (
            Topology::TorusGrid2D {
                width: 40,
                height: 44,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 20,
            },
            4,
            Some((2, 2)),
        ),
    ];

    for (idx, (topo, weight_mode, threads, tile_grid)) in cases.into_iter().enumerate() {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let require_even = !topo.has_open_boundary();
        let cfg = SolverConfig {
            parallel_threads: threads,
            tile_grid,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, weight_mode, cfg).unwrap();
        let ew = match weight_mode {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(&mut rng, topo, max_edge_weight))
            }
        };
        let d0 = gen_defects(&mut rng, n, 0.14, require_even);
        let d1 = mutate_defects(&mut rng, n, &d0, 8, require_even);
        let d2 = mutate_defects(&mut rng, n, &d1, 10, require_even);

        let (_sol0, warm0) = solver.solve_with_warm_state(&d0, ew.as_ref()).unwrap();

        let (s_inc_b, _w_inc_b) = solver
            .re_solve_incremental(&warm0, &d1, ew.as_ref())
            .unwrap();
        let (s_inc_o, w_inc_o) = solver
            .re_solve_incremental_owned(warm0.clone(), &d1, ew.as_ref())
            .unwrap();
        assert_solution_parity(&s_inc_b, &s_inc_o, &format!("case {idx} inc"));

        let (sc_inc_b, _wc_inc_b, cert_inc_b) = solver
            .re_solve_incremental_with_certificate(&warm0, &d1, ew.as_ref())
            .unwrap();
        let (sc_inc_o, _wc_inc_o, cert_inc_o) = solver
            .re_solve_incremental_owned_with_certificate(warm0.clone(), &d1, ew.as_ref())
            .unwrap();
        assert_solution_parity(&sc_inc_b, &sc_inc_o, &format!("case {idx} inc_cert"));
        assert_eq!(cert_inc_b.dual_objective_2x, cert_inc_o.dual_objective_2x);
        solver
            .verify_certificate(&d1, ew.as_ref(), &sc_inc_o, &cert_inc_o)
            .unwrap();

        let shift = SeamShift {
            axis: SeamAxis::VerticalX,
            old_seam_index: w / 2,
            new_seam_index: (w / 2 + 1) % w,
            dirty_margin: 1,
            dirty_nodes: d1.iter().copied().take(4).collect(),
        };
        let (s_sh_b, _w_sh_b) = solver
            .re_solve_shifted_window(&warm0, &shift, &d1, ew.as_ref())
            .unwrap();
        let (s_sh_o, _w_sh_o) = solver
            .re_solve_shifted_window_owned(warm0.clone(), &shift, &d1, ew.as_ref())
            .unwrap();
        assert_solution_parity(&s_sh_b, &s_sh_o, &format!("case {idx} shift"));

        let (sc_sh_b, _wc_sh_b, cert_sh_b) = solver
            .re_solve_shifted_window_with_certificate(&warm0, &shift, &d1, ew.as_ref())
            .unwrap();
        let (sc_sh_o, _wc_sh_o, cert_sh_o) = solver
            .re_solve_shifted_window_owned_with_certificate(warm0.clone(), &shift, &d1, ew.as_ref())
            .unwrap();
        assert_solution_parity(&sc_sh_b, &sc_sh_o, &format!("case {idx} shift_cert"));
        assert_eq!(cert_sh_b.dual_objective_2x, cert_sh_o.dual_objective_2x);
        solver
            .verify_certificate(&d1, ew.as_ref(), &sc_sh_o, &cert_sh_o)
            .unwrap();

        if topo.is_torus() {
            let new_placement = WindowPlacement::try_new(w, h, 1, 2).unwrap();
            let (s_win_b, _w_win_b) = solver
                .re_solve_window(&warm0, new_placement, &d2, ew.as_ref())
                .unwrap();
            let (s_win_o, _w_win_o) = solver
                .re_solve_window_owned(warm0.clone(), new_placement, &d2, ew.as_ref())
                .unwrap();
            assert_solution_parity(&s_win_b, &s_win_o, &format!("case {idx} win"));

            let (sc_win_b, _wc_win_b, cert_win_b) = solver
                .re_solve_window_with_certificate(&warm0, new_placement, &d2, ew.as_ref())
                .unwrap();
            let (sc_win_o, _wc_win_o, cert_win_o) = solver
                .re_solve_window_owned_with_certificate(warm0, new_placement, &d2, ew.as_ref())
                .unwrap();
            assert_solution_parity(&sc_win_b, &sc_win_o, &format!("case {idx} win_cert"));
            assert_eq!(cert_win_b.dual_objective_2x, cert_win_o.dual_objective_2x);
            solver
                .verify_certificate(&d2, ew.as_ref(), &sc_win_o, &cert_win_o)
                .unwrap();
        }

        let (s_chain, w_chain) = solver
            .re_solve_incremental_owned(w_inc_o, &[], ew.as_ref())
            .unwrap();
        assert_eq!(s_chain.total_weight, 0);
        assert!(s_chain.pairs.is_empty());
        let (s_back, _w_back, cert_back) = solver
            .re_solve_incremental_owned_with_certificate(w_chain, &d2, ew.as_ref())
            .unwrap();
        solver
            .verify_certificate(&d2, ew.as_ref(), &s_back, &cert_back)
            .unwrap();
    }
}

#[test]
fn issue_76_non_divisible_multi_tile_and_density_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0076_2027_0002);
    let cases = [
        (
            Topology::PlanarGrid2D {
                width: 37,
                height: 41,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            0.008,
            (3, 3),
        ),
        (
            Topology::PlanarGrid2D {
                width: 53,
                height: 47,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 20,
            },
            0.32,
            (3, 2),
        ),
        (
            Topology::TorusGrid2D {
                width: 65,
                height: 33,
            },
            WeightMode::UnitWeight,
            0.22,
            (4, 2),
        ),
        (
            Topology::TorusGrid2D {
                width: 49,
                height: 35,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 18,
            },
            0.28,
            (3, 3),
        ),
    ];

    for (topo, weight_mode, density, tile_grid) in cases {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let require_even = !topo.has_open_boundary();
        let defs = gen_defects(&mut rng, n, density, require_even);
        let ew = match weight_mode {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(&mut rng, topo, max_edge_weight))
            }
        };

        let mut serial = WarpBlossomSolver::new(
            topo,
            weight_mode,
            SolverConfig {
                parallel_threads: 1,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            },
        )
        .unwrap();
        let mut parallel = WarpBlossomSolver::new(
            topo,
            weight_mode,
            SolverConfig {
                parallel_threads: 4,
                tile_grid: Some(tile_grid),
                verify_certificate_debug: true,
                ..SolverConfig::default()
            },
        )
        .unwrap();

        let (sol_s, cert_s) = serial.solve_with_certificate(&defs, ew.as_ref()).unwrap();
        let (sol_p, cert_p) = parallel.solve_with_certificate(&defs, ew.as_ref()).unwrap();
        assert_eq!(sol_s.total_weight, sol_p.total_weight);
        assert_eq!(sol_s.dual_objective_2x, sol_p.dual_objective_2x);
        serial
            .verify_certificate(&defs, ew.as_ref(), &sol_s, &cert_s)
            .unwrap();
        parallel
            .verify_certificate(&defs, ew.as_ref(), &sol_p, &cert_p)
            .unwrap();
    }
}

#[test]
fn issue_82_empty_transition_and_serial_backend_preserves_cached_solver() {
    let topo = Topology::PlanarGrid2D {
        width: 12,
        height: 12,
        boundary_mode: BoundaryMode::Free,
    };
    let mut solver =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, SolverConfig::default()).unwrap();
    let d0 = vec![NodeId(0), NodeId(1), NodeId(24), NodeId(37)];
    let (s0, w0) = solver.solve_with_warm_state(&d0, None).unwrap();
    assert!(s0.total_weight > 0);
    let (s_empty, w_empty) = solver.re_solve_incremental(&w0, &[], None).unwrap();
    assert_eq!(s_empty.total_weight, 0);
    assert!(s_empty.pairs.is_empty());
    let (s_same, _w_same) = solver.re_solve_incremental(&w_empty, &[], None).unwrap();
    assert_eq!(s_same.total_weight, 0);
    assert!(s_same.pairs.is_empty());

    let mut backend = SerialWarpBlossomBackend::new(SolverConfig::default());
    let sol1 = backend
        .solve(topo, WeightMode::UnitWeight, &d0, None)
        .unwrap();
    assert_eq!(sol1.total_weight, s0.total_weight);
    let bad = Topology::PlanarGrid2D {
        width: 0,
        height: 8,
        boundary_mode: BoundaryMode::Free,
    };
    let err = backend
        .solve(bad, WeightMode::UnitWeight, &[], None)
        .unwrap_err();
    assert_eq!(err, WarpError::InvalidDimensions);
    let sol2 = backend
        .solve(topo, WeightMode::UnitWeight, &d0, None)
        .unwrap();
    assert_eq!(sol2.total_weight, s0.total_weight);
}

#[test]
fn skinny_grid_tile_count_clamps_to_u16_max_without_wraparound_or_ub() {
    let topo = Topology::PlanarGrid2D {
        width: 262_148,
        height: 4,
        boundary_mode: BoundaryMode::Free,
    };
    let cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((65_537, 1)),
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
    let defects = [NodeId(0), NodeId(262_144)];
    let (sol, cert) = solver.solve_with_certificate(&defects, None).unwrap();
    assert_eq!(sol.total_weight, 262_144);
    assert_eq!(sol.pairs.len(), 1);
    solver
        .verify_certificate(&defects, None, &sol, &cert)
        .unwrap();
}
