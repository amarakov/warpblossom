use warpblossom::arena::SolverArena;
use warpblossom::bucket_queue::CircularBucketQueue;
use warpblossom::certificate::verify_primal_dual_certificate;
use warpblossom::grid::ImplicitGrid;
use warpblossom::parallel_blossom::solve_parallel;
use warpblossom::serial_blossom::solve_serial;
use warpblossom::{
    BoundaryMode, DualCertificate, MatchingSolution, NodeId, SolverConfig, Topology,
    WarpBlossomSolver, WarpError, WeightMode, WindowPlacement,
};

#[test]
fn solve_serial_rejects_undersized_and_truncated_arena_without_mutation() {
    let grid = ImplicitGrid::new(Topology::PlanarGrid2D {
        width: 2,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    })
    .expect("grid");
    let cfg = SolverConfig::default();
    let defects = [NodeId(0), NodeId(1)];

    let mut undersized = SolverArena::new(1, cfg.bucket_queue_radix);
    undersized.num_defects = 3;
    undersized.edge_queue.push(0, 99);
    let res = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut undersized,
        &defects,
        None,
        false,
    );
    assert_eq!(res, Err(WarpError::InvalidDimensions));
    assert_eq!(undersized.num_defects, 3);
    assert_eq!(undersized.edge_queue.len(), 1);

    let res_empty = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut undersized,
        &[],
        None,
        false,
    );
    assert_eq!(res_empty, Err(WarpError::InvalidDimensions));
    assert_eq!(undersized.num_defects, 3);
    assert_eq!(undersized.edge_queue.len(), 1);

    for field in 0..6 {
        let mut arena = SolverArena::new(2, cfg.bucket_queue_radix);
        match field {
            0 => arena.num_nodes = 1,
            1 => {
                arena.owner.pop();
            }
            2 => {
                arena.source_leaf.pop();
            }
            3 => {
                arena.vert_next.pop();
            }
            4 => {
                arena.frozen_excess.pop();
            }
            5 => {
                arena.defect_region.pop();
            }
            _ => unreachable!(),
        }
        arena.num_defects = 5;
        arena.edge_queue.push(1, 77);
        let err = solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &cfg,
            &mut arena,
            &defects,
            None,
            false,
        );
        assert_eq!(err, Err(WarpError::InvalidDimensions));
        assert_eq!(arena.num_defects, 5);
        assert_eq!(arena.edge_queue.len(), 1);
    }

    let big_grid = ImplicitGrid::new(Topology::PlanarGrid2D {
        width: 5,
        height: 2,
        boundary_mode: BoundaryMode::Free,
    })
    .expect("big grid");
    let small_grid = ImplicitGrid::new(Topology::PlanarGrid2D {
        width: 2,
        height: 2,
        boundary_mode: BoundaryMode::Free,
    })
    .expect("small grid");
    let mut dirty = SolverArena::new(10, cfg.bucket_queue_radix);
    let _ = solve_serial(
        &big_grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut dirty,
        &[NodeId(0), NodeId(9)],
        None,
        false,
    )
    .expect("big solve");
    dirty.owner.truncate(4);
    let res_dirty = solve_serial(
        &small_grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut dirty,
        &[NodeId(0), NodeId(1)],
        None,
        false,
    );
    assert_eq!(res_dirty, Err(WarpError::InvalidDimensions));
}

#[test]
fn bucket_queue_advance_to_and_peek_next_time_do_not_alias() {
    let mut q = CircularBucketQueue::new(4);
    q.push(1, 42u32);
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        q.advance_to(2);
    }));
    assert!(panic_res.is_err());
    assert!(q.has_at(1));
    assert!(!q.has_at(5));
    assert_eq!(q.peek_next_time(2), None);
    assert_eq!(q.peek_next_time(0), Some(1));
    assert_eq!(q.pop_at(1), Some(42));
    assert!(q.is_empty());

    q.advance_to(2);
    q.push(5, 55u32);
    assert_eq!(q.peek_next_time(0), Some(5));
    assert_eq!(q.peek_next_time(1), Some(5));
    assert_eq!(q.peek_next_time(5), Some(5));
    assert_eq!(q.peek_next_time(6), None);
    assert_eq!(q.pop_at(5), Some(55));
    assert!(q.is_empty());
}

fn shift_torus_defects(
    defects: &[NodeId],
    w: u32,
    h: u32,
    old_ox: u32,
    old_oy: u32,
    new_ox: u32,
    new_oy: u32,
) -> Vec<NodeId> {
    defects
        .iter()
        .map(|&NodeId(u)| {
            let ox = u % w;
            let oy = u / w;
            let gx = (old_ox + ox) % w;
            let gy = (old_oy + oy) % h;
            let nx = (gx + w - new_ox) % w;
            let ny = (gy + h - new_oy) % h;
            NodeId(ny * w + nx)
        })
        .collect()
}

#[test]
fn chained_torus_window_warm_preserves_nonzero_placement_and_retention() {
    let w = 24u32;
    let h = 24u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let cfg = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((2, 2)),
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");

    let coords = [
        (2u32, 2u32),
        (3, 2),
        (8, 4),
        (8, 6),
        (14, 9),
        (16, 9),
        (19, 15),
        (19, 17),
        (4, 18),
        (6, 18),
        (11, 20),
        (12, 21),
    ];
    let defects0: Vec<NodeId> = coords.iter().map(|&(x, y)| NodeId(y * w + x)).collect();

    let (sol0, warm0) = solver
        .solve_with_warm_state(&defects0, None)
        .expect("initial solve");
    assert_eq!(warm0.placement(), Some(WindowPlacement::from_origin(w, h, 0, 0)));

    let p1 = WindowPlacement::from_origin(w, h, 5, 7);
    let defects1 = shift_torus_defects(&defects0, w, h, 0, 0, p1.origin_x, p1.origin_y);
    let (sol1, warm1, cert1) = solver
        .re_solve_window_with_certificate(&warm0, p1, &defects1, None)
        .expect("shift 1");
    solver
        .verify_certificate(&defects1, None, &sol1, &cert1)
        .expect("cert 1");
    assert_eq!(sol1.total_weight, sol0.total_weight);
    assert_eq!(warm1.placement(), Some(p1));
    assert_eq!(warm1.retained_pairs(), (defects0.len() / 2) as u32);
    assert_eq!(warm1.dissolved_pairs(), 0);

    let p2 = WindowPlacement::from_origin(w, h, 11, 13);
    let defects2 = shift_torus_defects(
        &defects1,
        w,
        h,
        p1.origin_x,
        p1.origin_y,
        p2.origin_x,
        p2.origin_y,
    );
    let (sol2, warm2, cert2) = solver
        .re_solve_window_with_certificate(&warm1, p2, &defects2, None)
        .expect("shift 2");
    solver
        .verify_certificate(&defects2, None, &sol2, &cert2)
        .expect("cert 2");
    assert_eq!(sol2.total_weight, sol0.total_weight);
    assert_eq!(warm2.placement(), Some(p2));
    assert_eq!(warm2.retained_pairs(), (defects0.len() / 2) as u32);
    assert_eq!(warm2.dissolved_pairs(), 0);

    let bad_dims = warm1.clone().with_placement(WindowPlacement::from_origin(w + 1, h, 5, 7));
    assert_eq!(
        solver.re_solve_window(&bad_dims, p2, &defects2, None).unwrap_err(),
        WarpError::TopologyMismatch
    );
    let bad_origin = warm1.clone().with_placement(WindowPlacement {
        torus_width: w,
        torus_height: h,
        origin_x: w,
        origin_y: 0,
    });
    assert_eq!(
        solver.re_solve_window(&bad_origin, p2, &defects2, None).unwrap_err(),
        WarpError::TopologyMismatch
    );
    let bad_new_origin = WindowPlacement {
        torus_width: w,
        torus_height: h,
        origin_x: w,
        origin_y: 0,
    };
    assert_eq!(
        solver
            .re_solve_window(&warm1, bad_new_origin, &defects2, None)
            .unwrap_err(),
        WarpError::TopologyMismatch
    );
    assert_eq!(
        solver
            .re_solve_incremental(&bad_origin, &defects2, None)
            .unwrap_err(),
        WarpError::TopologyMismatch
    );

    let planar_topo = Topology::PlanarGrid2D {
        width: 8,
        height: 8,
        boundary_mode: BoundaryMode::Free,
    };
    let mut planar_solver =
        WarpBlossomSolver::new(planar_topo, WeightMode::UnitWeight, cfg).expect("planar solver");
    let (_, planar_warm) = planar_solver
        .solve_with_warm_state(&[NodeId(0), NodeId(1)], None)
        .expect("planar seed");
    let bad_planar_old = planar_warm.clone().with_placement(WindowPlacement {
        torus_width: 12,
        torus_height: 12,
        origin_x: 12,
        origin_y: 0,
    });
    let good_planar_new = WindowPlacement::from_origin(12, 12, 0, 0);
    assert_eq!(
        planar_solver
            .re_solve_window(&bad_planar_old, good_planar_new, &[NodeId(0), NodeId(1)], None)
            .unwrap_err(),
        WarpError::TopologyMismatch
    );
}

#[test]
fn defect_validation_precedence_matches_across_all_grid_entry_points() {
    let w = 8u32;
    let h = 8u32;
    let n = w * h;
    let topo_closed = Topology::PlanarGrid2D {
        width: w,
        height: h,
        boundary_mode: BoundaryMode::Free,
    };
    let topo_open = Topology::PlanarGrid2D {
        width: w,
        height: h,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };

    let topo_torus = Topology::TorusGrid2D {
        width: w,
        height: h,
    };

    let dup_then_oob = [NodeId(0), NodeId(0), NodeId(n), NodeId(1)];
    let oob_then_dup = [NodeId(n), NodeId(0), NodeId(0), NodeId(1)];
    let dup_only = [NodeId(0), NodeId(0), NodeId(2), NodeId(1)];
    let multi_dup = [NodeId(2), NodeId(1), NodeId(2), NodeId(1)];
    let odd_oob = [NodeId(0), NodeId(0), NodeId(n)];
    let odd_dup = [NodeId(0), NodeId(0), NodeId(1)];

    let closed_cases: &[(&[NodeId], WarpError)] = &[
        (&dup_then_oob, WarpError::OutOfBoundsNode),
        (&oob_then_dup, WarpError::OutOfBoundsNode),
        (&dup_only, WarpError::DuplicateDefect),
        (&multi_dup, WarpError::DuplicateDefect),
        (&odd_oob, WarpError::OddDefectCount),
        (&odd_dup, WarpError::OddDefectCount),
    ];

    let open_cases: &[(&[NodeId], WarpError)] = &[
        (&dup_then_oob, WarpError::OutOfBoundsNode),
        (&oob_then_dup, WarpError::OutOfBoundsNode),
        (&dup_only, WarpError::DuplicateDefect),
        (&odd_oob, WarpError::OutOfBoundsNode),
        (&odd_dup, WarpError::DuplicateDefect),
    ];

    for (topo, cases) in [
        (topo_closed, closed_cases),
        (topo_torus, closed_cases),
        (topo_open, open_cases),
    ] {
        let grid = ImplicitGrid::new(topo).expect("grid");
        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            ..SolverConfig::default()
        };
        let par_1tile_cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: Some((1, 1)),
            ..SolverConfig::default()
        };
        let par_multi_cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 2)),
            ..SolverConfig::default()
        };
        let mut arena = SolverArena::new(n as usize, serial_cfg.bucket_queue_radix);
        let mut solver_serial =
            WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).expect("serial");
        let mut solver_par =
            WarpBlossomSolver::new(topo, WeightMode::UnitWeight, par_multi_cfg).expect("par");
        let placement = WindowPlacement::from_origin(w, h, 0, 0);
        let (_, warm) = solver_serial
            .solve_with_warm_state(&[NodeId(0), NodeId(1)], None)
            .expect("warm seed");
        let warm_placed = warm.clone().with_placement(placement);
        let dummy_sol = MatchingSolution {
            total_weight: 0,
            dual_objective_2x: 0,
            pairs: Vec::new(),
            homology_winding: None,
            stats: Default::default(),
        };
        let dummy_cert = DualCertificate {
            node_duals_2x: vec![0; n as usize],
            blossom_duals: Vec::new(),
            primal_weight: 0,
            dual_objective_2x: 0,
        };

        for &(defs, ref expected) in cases {
            assert_eq!(
                solve_serial(
                    &grid,
                    WeightMode::UnitWeight,
                    &serial_cfg,
                    &mut arena,
                    defs,
                    None,
                    false
                )
                .unwrap_err(),
                *expected
            );
            assert_eq!(
                solve_parallel(
                    &grid,
                    WeightMode::UnitWeight,
                    &par_1tile_cfg,
                    defs,
                    None,
                    false,
                    None,
                )
                .unwrap_err(),
                *expected
            );
            assert_eq!(
                solve_parallel(
                    &grid,
                    WeightMode::UnitWeight,
                    &par_multi_cfg,
                    defs,
                    None,
                    false,
                    None,
                )
                .unwrap_err(),
                *expected
            );
            assert_eq!(solver_serial.solve(defs, None).unwrap_err(), *expected);
            assert_eq!(
                solver_serial
                    .solve_with_certificate(defs, None)
                    .unwrap_err(),
                *expected
            );
            assert_eq!(
                solver_serial.solve_with_warm_state(defs, None).unwrap_err(),
                *expected
            );
            assert_eq!(solver_par.solve(defs, None).unwrap_err(), *expected);
            assert_eq!(
                solver_par.solve_with_certificate(defs, None).unwrap_err(),
                *expected
            );
            assert_eq!(
                solver_par.solve_with_warm_state(defs, None).unwrap_err(),
                *expected
            );
            assert_eq!(
                solver_serial
                    .re_solve_incremental(&warm, defs, None)
                    .unwrap_err(),
                *expected
            );
            assert_eq!(
                solver_serial
                    .re_solve_window(&warm_placed, placement, defs, None)
                    .unwrap_err(),
                *expected
            );
            assert_eq!(
                verify_primal_dual_certificate(
                    &grid,
                    WeightMode::UnitWeight,
                    defs,
                    None,
                    &dummy_sol,
                    &dummy_cert,
                )
                .unwrap_err(),
                *expected
            );
        }
    }
}
