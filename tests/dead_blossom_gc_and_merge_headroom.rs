use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::grid::ImplicitGrid;
use warpblossom::parallel_blossom::{solve_parallel_with_executor, ParallelExecutor};
use warpblossom::{
    BoundaryMode, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig, Topology,
    WarpBlossomSolver, WeightMode, WindowPlacement,
};

fn gen_defects(rng: &mut ChaCha8Rng, n: usize, density: f64, require_even: bool) -> Vec<NodeId> {
    let mut defects = Vec::new();
    for u in 0..n {
        if rng.random::<f64>() < density {
            defects.push(NodeId(u as u32));
        }
    }
    if require_even && (defects.len() & 1) != 0 {
        if defects.len() == n {
            defects.pop();
        } else {
            let mut pick = rng.random_range(0..n) as u32;
            while defects.contains(&NodeId(pick)) {
                pick = (pick + 1) % (n as u32);
            }
            defects.push(NodeId(pick));
        }
    }
    defects
}

fn gen_weights(rng: &mut ChaCha8Rng, topo: Topology, max_w: u16) -> GridEdgeWeights {
    let (w, h) = topo.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let (n_h, n_v) = if topo.is_torus() {
        (h_usize * w_usize, h_usize * w_usize)
    } else {
        (
            h_usize * w_usize.saturating_sub(1),
            h_usize.saturating_sub(1) * w_usize,
        )
    };
    GridEdgeWeights {
        horizontal: (0..n_h).map(|_| rng.random_range(1..=max_w)).collect(),
        vertical: (0..n_v).map(|_| rng.random_range(1..=max_w)).collect(),
    }
}

#[test]
fn high_churn_dense_grids_unit_and_weighted_exact_parity_and_certificates() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB105_50AA_0001);
    let cases = [
        (
            Topology::TorusGrid2D {
                width: 160,
                height: 160,
            },
            WeightMode::UnitWeight,
            0.50,
            true,
            false,
            Some((2, 2)),
        ),
        (
            Topology::TorusGrid2D {
                width: 160,
                height: 160,
            },
            WeightMode::UnitWeight,
            0.50,
            true,
            true,
            Some((4, 4)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 160,
                height: 160,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            0.50,
            true,
            false,
            Some((4, 2)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 160,
                height: 160,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            0.50,
            false,
            false,
            Some((2, 4)),
        ),
        (
            Topology::TorusGrid2D {
                width: 144,
                height: 144,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 25,
            },
            0.48,
            true,
            true,
            Some((2, 2)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 144,
                height: 144,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 25,
            },
            0.48,
            false,
            true,
            Some((4, 4)),
        ),
    ];

    for (topo, wm, density, req_even, prematch, tile_grid) in cases {
        let (w, h) = topo.dimensions();
        let defects = gen_defects(&mut rng, (w * h) as usize, density, req_even);
        let ew = match wm {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(&mut rng, topo, max_edge_weight))
            }
        };

        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: prematch,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut serial_solver = WarpBlossomSolver::new(topo, wm, serial_cfg).expect("serial");
        let (serial_sol, serial_cert) = serial_solver
            .solve_with_certificate(&defects, ew.as_ref())
            .expect("serial solve");
        serial_solver
            .verify_certificate(&defects, ew.as_ref(), &serial_sol, &serial_cert)
            .expect("serial cert");
        assert!(
            serial_sol.stats.blossoms_expanded > 500,
            "expected high blossom churn on {:?} {:?}, got {}",
            topo,
            wm,
            serial_sol.stats.blossoms_expanded
        );

        let grid = ImplicitGrid::new(topo).expect("grid");
        let par_cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid,
            enable_dist1_prematch: prematch,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let (par_sol, par_cert_opt) = solve_parallel_with_executor(
                &grid,
                wm,
                &par_cfg,
                &defects,
                ew.as_ref(),
                true,
                executor,
                None,
            )
            .expect("parallel solve");
            let par_cert = par_cert_opt.expect("par cert");
            serial_solver
                .verify_certificate(&defects, ew.as_ref(), &par_sol, &par_cert)
                .expect("verify par cert");
            assert_eq!(par_sol.total_weight, serial_sol.total_weight);
            assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
            assert!(par_sol.stats.blossoms_expanded > 500);
        }
    }
}

#[test]
fn high_churn_warm_start_incremental_window_and_multitile_exact_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB105_50AA_0002);
    let topo = Topology::TorusGrid2D {
        width: 160,
        height: 160,
    };
    let n = 160 * 160;
    let defects_a = gen_defects(&mut rng, n, 0.50, true);

    let mut defects_b = defects_a.clone();
    for u in 0..n {
        let x = u % 160;
        let y = u / 160;
        if (!(24..136).contains(&x) || !(24..136).contains(&y)) && rng.random::<f64>() < 0.25 {
            let node = NodeId(u as u32);
            if let Some(pos) = defects_b.iter().position(|&d| d == node) {
                defects_b.swap_remove(pos);
            } else {
                defects_b.push(node);
            }
        }
    }
    if (defects_b.len() & 1) != 0 {
        defects_b.pop();
    }

    let cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((2, 2)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("valid solver");
    let (sol_a, warm_a) = solver
        .solve_with_warm_state(&defects_a, None)
        .expect("warm state a");
    assert!(sol_a.stats.blossoms_expanded > 2_000);

    let (sol_b_warm, warm_b, cert_b) = solver
        .re_solve_incremental_with_certificate(&warm_a, &defects_b, None)
        .expect("incremental warm");
    solver
        .verify_certificate(&defects_b, None, &sol_b_warm, &cert_b)
        .expect("incremental cert");

    let (sol_b_cold, _) = solver
        .solve_with_certificate(&defects_b, None)
        .expect("cold b");
    assert_eq!(sol_b_warm.total_weight, sol_b_cold.total_weight);

    let shift = SeamShift {
        axis: SeamAxis::HorizontalY,
        old_seam_index: 80,
        new_seam_index: 84,
        dirty_margin: 8,
        dirty_nodes: Vec::new(),
    };
    let (sol_c_warm, warm_c, cert_c) = solver
        .re_solve_shifted_window_with_certificate(&warm_b, &shift, &defects_a, None)
        .expect("shifted warm");
    solver
        .verify_certificate(&defects_a, None, &sol_c_warm, &cert_c)
        .expect("shifted cert");
    assert_eq!(sol_c_warm.total_weight, sol_a.total_weight);

    let win_topo = Topology::PlanarGrid2D {
        width: 144,
        height: 144,
        boundary_mode: BoundaryMode::Free,
    };
    let mut win_solver =
        WarpBlossomSolver::new(win_topo, WeightMode::UnitWeight, cfg).expect("win solver");
    let win_defects = gen_defects(&mut rng, 144 * 144, 0.50, true);
    let placement = WindowPlacement::from_origin(160, 160, 8, 8);
    let (sol_w_warm, _warm_w, cert_w) = win_solver
        .re_solve_window_with_certificate(&warm_c, placement, &win_defects, None)
        .expect("window warm");
    win_solver
        .verify_certificate(&win_defects, None, &sol_w_warm, &cert_w)
        .expect("window cert");

    let (sol_w_cold, _) = win_solver
        .solve_with_certificate(&win_defects, None)
        .expect("cold window");
    assert_eq!(sol_w_warm.total_weight, sol_w_cold.total_weight);
}

#[test]
fn high_churn_l500_50pct_torus_exact_parity_and_certificate() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB105_50AA_0500);
    let l = 500u32;
    let topo = Topology::TorusGrid2D {
        width: l,
        height: l,
    };
    let defects = gen_defects(&mut rng, (l * l) as usize, 0.50, true);

    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: true,
        verify_certificate_debug: false,
        ..SolverConfig::default()
    };
    let mut serial =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).expect("serial");
    let serial_sol = serial.solve(&defects, None).expect("serial solve");

    let par_cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((2, 2)),
        enable_dist1_prematch: true,
        verify_certificate_debug: false,
        ..SolverConfig::default()
    };
    let mut par = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, par_cfg).expect("par");
    let (par_sol, par_cert) = par
        .solve_with_certificate(&defects, None)
        .expect("par solve");
    par.verify_certificate(&defects, None, &par_sol, &par_cert)
        .expect("par cert");

    assert_eq!(par_sol.total_weight, serial_sol.total_weight);
    assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
    assert!(par_sol.stats.blossoms_created > 50_000);
    assert!(par_sol.stats.blossoms_expanded > 30_000);
}
