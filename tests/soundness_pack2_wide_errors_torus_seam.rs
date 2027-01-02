use warpblossom::{
    verify_csr_primal_dual_certificate, BoundaryMode, CsrEdgeInput, CsrGraph, CsrSolver,
    CsrSolverConfig, EdgeWeightTarget, EdgeWeightUpdate, GridEdgeWeights, NodeId, SeamAxis,
    SeamShift, SolverConfig, Topology, WarpBlossomSolver, WarpError, WeightMode, WindowPlacement,
};

#[test]
fn issue_50_weighted_49205_strip_serial_1tile_multitile_and_warm_match() {
    let width = 49_205u32;
    let topo = Topology::PlanarGrid2D {
        width,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let wm = WeightMode::SmallIntegerWeight {
        max_edge_weight: u16::MAX,
    };
    let ew = GridEdgeWeights {
        horizontal: vec![u16::MAX; (width - 1) as usize],
        vertical: vec![],
    };
    let defs = [NodeId(0), NodeId(16_400), NodeId(32_801), NodeId(49_204)];
    let expected = (16_400u64 + 16_403u64) * u64::from(u16::MAX);

    let cfg_serial = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        ..SolverConfig::default()
    };
    let mut serial = WarpBlossomSolver::new(topo, wm, cfg_serial).expect("serial solver");
    let (s_sol, s_cert) = serial
        .solve_with_certificate(&defs, Some(&ew))
        .expect("serial solve");
    assert_eq!(s_sol.total_weight, expected);
    assert_eq!(s_sol.dual_objective_2x, (expected as i64) * 2);
    serial
        .verify_certificate(&defs, Some(&ew), &s_sol, &s_cert)
        .expect("serial cert");

    let cfg_one = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((1, 1)),
        ..SolverConfig::default()
    };
    let mut one_tile = WarpBlossomSolver::new(topo, wm, cfg_one).expect("1-tile solver");
    let (o_sol, o_cert) = one_tile
        .solve_with_certificate(&defs, Some(&ew))
        .expect("1-tile solve");
    assert_eq!(o_sol.total_weight, expected);
    assert_eq!(o_sol.dual_objective_2x, (expected as i64) * 2);
    one_tile
        .verify_certificate(&defs, Some(&ew), &o_sol, &o_cert)
        .expect("1-tile cert");

    let cfg_multi = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((4, 1)),
        ..SolverConfig::default()
    };
    let mut multi = WarpBlossomSolver::new(topo, wm, cfg_multi).expect("multi-tile solver");
    let (m_sol, m_cert) = multi
        .solve_with_certificate(&defs, Some(&ew))
        .expect("multi-tile solve");
    assert_eq!(m_sol.total_weight, expected);
    assert_eq!(m_sol.dual_objective_2x, (expected as i64) * 2);
    multi
        .verify_certificate(&defs, Some(&ew), &m_sol, &m_cert)
        .expect("multi-tile cert");

    let (_, warm_seed) = multi
        .solve_with_warm_state(&[NodeId(0), NodeId(1)], Some(&ew))
        .expect("warm seed");
    let (w_sol, _warm2, w_cert) = multi
        .re_solve_incremental_with_certificate(&warm_seed, &defs, Some(&ew))
        .expect("warm fallback solve");
    assert_eq!(w_sol.total_weight, expected);
    assert_eq!(w_sol.dual_objective_2x, (expected as i64) * 2);
    multi
        .verify_certificate(&defs, Some(&ew), &w_sol, &w_cert)
        .expect("warm fallback cert");
}

#[test]
fn issue_52_csr_error_variants_distinguish_exhaustion_infeasibility_state_and_graph() {
    let diamonds = 17u32;
    let mut edges = Vec::new();
    for i in 0..diamonds {
        let start = i * 3;
        let top = start + 1;
        let bot = start + 2;
        let end = start + 3;
        edges.push(CsrEdgeInput {
            u: start,
            v: top,
            weight: 1,
            obs_mask: 0,
        });
        edges.push(CsrEdgeInput {
            u: top,
            v: end,
            weight: 1,
            obs_mask: 0,
        });
        edges.push(CsrEdgeInput {
            u: start,
            v: bot,
            weight: 1,
            obs_mask: 1u64 << i,
        });
        edges.push(CsrEdgeInput {
            u: bot,
            v: end,
            weight: 1,
            obs_mask: 0,
        });
    }
    let num_nodes = diamonds * 3 + 1;
    assert_eq!(num_nodes, 52);
    let g_diamond = CsrGraph::build(num_nodes, &edges, &[]).expect("17-diamond graph");
    let defs_d = [NodeId(0), NodeId(num_nodes - 1)];
    let mut d_solver = CsrSolver::new(g_diamond.clone(), CsrSolverConfig::default());
    let (d_sol, d_cert) = d_solver
        .solve_with_certificate(&defs_d)
        .expect("diamond solve");
    let mut impossible_sol = d_sol;
    impossible_sol.obs_mask = 1u64 << 60;
    impossible_sol.pairs[0].obs_mask = 1u64 << 60;
    assert_eq!(
        verify_csr_primal_dual_certificate(&g_diamond, &defs_d, &impossible_sol, &d_cert),
        Err(WarpError::SearchLimitExceeded)
    );

    let g_disc = CsrGraph::build(2, &[], &[]).expect("disconnected graph");
    let mut disc_solver = CsrSolver::new(g_disc, CsrSolverConfig::default());
    assert_eq!(
        disc_solver.solve(&[NodeId(0), NodeId(1)]),
        Err(WarpError::InfeasibleMatching)
    );

    let g_ok = CsrGraph::build(
        2,
        &[CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 4,
            obs_mask: 0,
        }],
        &[],
    )
    .expect("ok graph");
    let mut fresh = CsrSolver::new(g_ok, CsrSolverConfig::default());
    assert_eq!(
        fresh.extract_current_matched_edges(),
        Err(WarpError::NoLiveSolution)
    );
    assert_eq!(
        fresh.reweight_and_repair_in_place(&[EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(0),
            new_weight: 5,
        }]),
        Err(WarpError::NoLiveSolution)
    );
    assert_eq!(
        fresh.reweight_and_repair_with_certificate(
            &[NodeId(0), NodeId(1)],
            &[EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(0),
                new_weight: 5,
            }],
        ),
        Err(WarpError::NoLiveSolution)
    );

    fresh.solve(&[NodeId(0), NodeId(1)]).expect("seed solve");
    assert_eq!(
        fresh.reweight_and_repair_in_place(&[EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(99),
            new_weight: 5,
        }]),
        Err(WarpError::InvalidGraph)
    );

    assert_eq!(
        CsrGraph::build(
            2,
            &[CsrEdgeInput {
                u: 0,
                v: 0,
                weight: 1,
                obs_mask: 0,
            }],
            &[],
        )
        .unwrap_err(),
        WarpError::InvalidGraph
    );
}

#[test]
fn issue_60_weighted_torus_canonical_nonwrapping_tie_break_across_engines() {
    let wm = WeightMode::SmallIntegerWeight {
        max_edge_weight: 10,
    };

    let topo2 = Topology::TorusGrid2D {
        width: 2,
        height: 2,
    };
    let ew2 = GridEdgeWeights {
        horizontal: vec![1u16; 4],
        vertical: vec![1u16; 4],
    };

    for defs in [vec![NodeId(0), NodeId(1)], vec![NodeId(0), NodeId(3)]] {
        let expected_w = if defs[1] == NodeId(1) { 1u64 } else { 2u64 };
        for (threads, tiles) in [(1, None), (2, Some((1, 1))), (4, Some((2, 2)))] {
            let cfg = SolverConfig {
                parallel_threads: threads,
                tile_grid: tiles,
                ..SolverConfig::default()
            };
            let mut solver = WarpBlossomSolver::new(topo2, wm, cfg).expect("solver");
            let (sol, warm) = solver
                .solve_with_warm_state(&defs, Some(&ew2))
                .expect("solve");
            assert_eq!(sol.total_weight, expected_w);
            assert_eq!(sol.pairs[0].torus_crossing, [false, false]);
            assert_eq!(sol.homology_winding, Some([false, false]));

            let (w_sol, _, w_cert) = solver
                .re_solve_incremental_with_certificate(&warm, &defs, Some(&ew2))
                .expect("warm solve");
            assert_eq!(w_sol.total_weight, expected_w);
            assert_eq!(w_sol.pairs[0].torus_crossing, [false, false]);
            assert_eq!(w_sol.homology_winding, Some([false, false]));
            solver
                .verify_certificate(&defs, Some(&ew2), &w_sol, &w_cert)
                .expect("warm cert");
        }
    }

    let topo43 = Topology::TorusGrid2D {
        width: 4,
        height: 3,
    };
    let mut horiz = vec![9u16; 12];
    horiz[0] = 9;
    horiz[1] = 1;
    horiz[2] = 1;
    horiz[3] = 1;
    horiz[4] = 1;
    let mut vert = vec![9u16; 12];
    vert[0] = 1;
    vert[1] = 1;
    let ew43 = GridEdgeWeights {
        horizontal: horiz,
        vertical: vert,
    };
    let defs43 = [NodeId(0), NodeId(1)];
    for (threads, tiles) in [(1, None), (2, Some((1, 1))), (4, Some((2, 2)))] {
        let cfg = SolverConfig {
            parallel_threads: threads,
            tile_grid: tiles,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo43, wm, cfg).expect("solver 4x3");
        let (sol, cert) = solver
            .solve_with_certificate(&defs43, Some(&ew43))
            .expect("solve 4x3");
        assert_eq!(sol.total_weight, 3);
        assert_eq!(sol.pairs[0].torus_crossing, [false, false]);
        assert_eq!(sol.homology_winding, Some([false, false]));
        solver
            .verify_certificate(&defs43, Some(&ew43), &sol, &cert)
            .expect("cert 4x3");
    }
}

#[test]
fn issue_86_validated_window_placement_and_checked_seam_shift() {
    assert_eq!(
        WindowPlacement::try_new(0, 8, 0, 0),
        Err(WarpError::InvalidDimensions)
    );
    assert_eq!(
        WindowPlacement::try_new(8, 0, 0, 0),
        Err(WarpError::InvalidDimensions)
    );
    let p = WindowPlacement::try_new(8, 6, 17, 14).expect("valid placement");
    assert_eq!(p.torus_width(), 8);
    assert_eq!(p.torus_height(), 6);
    assert_eq!(p.origin_x(), 1);
    assert_eq!(p.origin_y(), 2);

    let topo = Topology::PlanarGrid2D {
        width: 8,
        height: 6,
        boundary_mode: BoundaryMode::Free,
    };
    let cfg = SolverConfig {
        parallel_threads: 1,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");
    let defs = [NodeId(0), NodeId(1)];
    let (_, warm) = solver.solve_with_warm_state(&defs, None).expect("warm");

    let bad_old_x = SeamShift {
        axis: SeamAxis::VerticalX,
        old_seam_index: 8,
        new_seam_index: 2,
        dirty_margin: 1,
        dirty_nodes: vec![],
    };
    assert_eq!(
        solver
            .re_solve_shifted_window(&warm, &bad_old_x, &defs, None)
            .unwrap_err(),
        WarpError::OutOfBoundsNode
    );

    let bad_new_y = SeamShift {
        axis: SeamAxis::HorizontalY,
        old_seam_index: 1,
        new_seam_index: 6,
        dirty_margin: 1,
        dirty_nodes: vec![],
    };
    assert_eq!(
        solver
            .re_solve_shifted_window_with_certificate(&warm, &bad_new_y, &defs, None)
            .unwrap_err(),
        WarpError::OutOfBoundsNode
    );

    let bad_dirty = SeamShift {
        axis: SeamAxis::VerticalX,
        old_seam_index: 1,
        new_seam_index: 2,
        dirty_margin: 1,
        dirty_nodes: vec![NodeId(48)],
    };
    assert_eq!(
        solver
            .re_solve_shifted_window(&warm, &bad_dirty, &defs, None)
            .unwrap_err(),
        WarpError::OutOfBoundsNode
    );
}
