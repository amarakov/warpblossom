use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::arena::SolverArena;
use warpblossom::certificate::verify_primal_dual_certificate;
use warpblossom::grid::ImplicitGrid;
use warpblossom::parallel_blossom::{
    choose_tile_grid, solve_parallel_with_executor, ParallelExecutor,
};
use warpblossom::serial_blossom::solve_serial;
use warpblossom::{
    BoundaryMode, DualGridMetric, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig,
    Topology, WarpBlossomSolver, WarpError, WeightMode, WindowPlacement,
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
    let horizontal: Vec<u16> = (0..n_h).map(|_| rng.random_range(1..=max_w)).collect();
    let vertical: Vec<u16> = (0..n_v).map(|_| rng.random_range(1..=max_w)).collect();
    GridEdgeWeights {
        horizontal,
        vertical,
    }
}

fn assert_parallel_matches_serial_and_cert(
    topo: Topology,
    weight_mode: WeightMode,
    defects: &[NodeId],
    ew: Option<&GridEdgeWeights>,
    tile_grid: (u32, u32),
    threads: usize,
    enable_dist1: bool,
) {
    let grid = ImplicitGrid::new(topo).expect("grid");
    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        enable_dist1_prematch: enable_dist1,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut arena = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
    let (serial_sol, serial_cert) = solve_serial(
        &grid,
        weight_mode,
        &serial_cfg,
        &mut arena,
        defects,
        ew,
        true,
    )
    .expect("serial");
    let serial_cert = serial_cert.expect("serial cert");
    verify_primal_dual_certificate(&grid, weight_mode, defects, ew, &serial_sol, &serial_cert)
        .expect("serial cert valid");

    for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
        let par_cfg = SolverConfig {
            parallel_threads: threads,
            tile_grid: Some(tile_grid),
            enable_dist1_prematch: enable_dist1,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let (par_sol, par_cert) = solve_parallel_with_executor(
            &grid,
            weight_mode,
            &par_cfg,
            defects,
            ew,
            true,
            executor,
            None,
        )
        .expect("parallel");
        let par_cert = par_cert.expect("parallel cert");
        verify_primal_dual_certificate(&grid, weight_mode, defects, ew, &par_sol, &par_cert)
            .expect("parallel cert valid");
        assert_eq!(
            par_sol.total_weight, serial_sol.total_weight,
            "mismatch topo={topo:?} mode={weight_mode:?} tile={tile_grid:?} exec={executor:?}"
        );
        assert_eq!(par_sol.dual_objective_2x, serial_sol.dual_objective_2x);
        assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
    }
}

#[test]
fn choose_tile_grid_non_power_of_two_balanced_and_extremes() {
    let cfg_threads = |threads: usize| SolverConfig {
        parallel_threads: threads,
        tile_grid: None,
        ..SolverConfig::default()
    };

    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(1)), (1, 1));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(2)), (2, 1));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(3)), (3, 1));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(4)), (2, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(5)), (2, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(6)), (3, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(7)), (3, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(8)), (4, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(9)), (3, 3));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(10)), (5, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(11)), (5, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(12)), (4, 3));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(14)), (7, 2));
    assert_eq!(choose_tile_grid(4096, 4096, &cfg_threads(16)), (4, 4));

    assert_eq!(choose_tile_grid(4096, 64, &cfg_threads(8)), (4, 1));
    assert_eq!(choose_tile_grid(64, 4096, &cfg_threads(8)), (1, 4));
    assert_eq!(choose_tile_grid(16384, 2048, &cfg_threads(8)), (8, 1));
    assert_eq!(choose_tile_grid(2048, 16384, &cfg_threads(8)), (1, 8));
    assert_eq!(choose_tile_grid(4096, 2048, &cfg_threads(12)), (6, 2));
    assert_eq!(choose_tile_grid(2048, 4096, &cfg_threads(12)), (2, 6));

    let explicit = SolverConfig {
        parallel_threads: 1,
        tile_grid: Some((5, 3)),
        ..SolverConfig::default()
    };
    assert_eq!(choose_tile_grid(64, 64, &explicit), (5, 3));
    assert_eq!(choose_tile_grid(12, 8, &explicit), (3, 2));
}

#[test]
fn non_power_of_two_tile_grids_exact_parity_all_topologies_and_weights() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E301_0001);
    let topos = [
        (
            Topology::TorusGrid2D {
                width: 60,
                height: 48,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 60,
                height: 48,
                boundary_mode: BoundaryMode::Free,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 60,
                height: 48,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            false,
        ),
    ];
    let tile_grids = [
        ((3, 2), 6),
        ((5, 2), 10),
        ((4, 3), 12),
        ((3, 3), 9),
        ((3, 1), 3),
        ((1, 3), 3),
        ((7, 2), 14),
    ];

    for (topo, req_even) in topos {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let defects = gen_defects(&mut rng, n, 0.28, req_even);
        let ew = gen_weights(&mut rng, topo, 15);
        for &(tg, threads) in &tile_grids {
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &defects,
                None,
                tg,
                threads,
                true,
            );
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &defects,
                None,
                tg,
                threads,
                false,
            );
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::SmallIntegerWeight {
                    max_edge_weight: 15,
                },
                &defects,
                Some(&ew),
                tg,
                threads,
                false,
            );
        }
    }
}

#[test]
fn high_churn_blossom_lca_and_no_match_peer_leaf_stress() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E302_0002);
    let topos = [
        (
            Topology::TorusGrid2D {
                width: 96,
                height: 96,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 96,
                boundary_mode: BoundaryMode::Free,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 96,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            false,
        ),
    ];

    for (topo, req_even) in topos {
        let (w, h) = topo.dimensions();
        let mut defects = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let checker = ((x + y) & 1) == 0;
                let p = if checker { 0.85 } else { 0.15 };
                if rng.random::<f64>() < p {
                    defects.push(NodeId(y * w + x));
                }
            }
        }
        if req_even && (defects.len() & 1) != 0 {
            defects.pop();
        }
        let ew = gen_weights(&mut rng, topo, 9);
        let wmode = WeightMode::SmallIntegerWeight { max_edge_weight: 9 };

        let grid = ImplicitGrid::new(topo).expect("grid");
        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut arena_u = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
        let (serial_u, serial_u_cert) = solve_serial(
            &grid,
            WeightMode::UnitWeight,
            &serial_cfg,
            &mut arena_u,
            &defects,
            None,
            true,
        )
        .expect("serial unit");
        verify_primal_dual_certificate(
            &grid,
            WeightMode::UnitWeight,
            &defects,
            None,
            &serial_u,
            serial_u_cert.as_ref().expect("cert"),
        )
        .expect("valid serial unit cert");

        let mut arena_w = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
        let (serial_w, serial_w_cert) = solve_serial(
            &grid,
            wmode,
            &serial_cfg,
            &mut arena_w,
            &defects,
            Some(&ew),
            true,
        )
        .expect("serial weighted");
        verify_primal_dual_certificate(
            &grid,
            wmode,
            &defects,
            Some(&ew),
            &serial_w,
            serial_w_cert.as_ref().expect("cert"),
        )
        .expect("valid serial weighted cert");

        for (tg, threads) in [((2, 2), 4), ((3, 2), 6), ((4, 3), 12)] {
            for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
                let par_cfg = SolverConfig {
                    parallel_threads: threads,
                    tile_grid: Some(tg),
                    enable_dist1_prematch: false,
                    verify_certificate_debug: true,
                    ..SolverConfig::default()
                };
                let (sol_u, cert_u) = solve_parallel_with_executor(
                    &grid,
                    WeightMode::UnitWeight,
                    &par_cfg,
                    &defects,
                    None,
                    true,
                    executor,
                    None,
                )
                .expect("par unit");
                verify_primal_dual_certificate(
                    &grid,
                    WeightMode::UnitWeight,
                    &defects,
                    None,
                    &sol_u,
                    cert_u.as_ref().expect("cert"),
                )
                .expect("valid par unit cert");
                assert_eq!(sol_u.total_weight, serial_u.total_weight);
                assert!(sol_u.stats.blossoms_created > 100);
                assert!(sol_u.stats.blossoms_expanded > 50);

                let (sol_w, cert_w) = solve_parallel_with_executor(
                    &grid,
                    wmode,
                    &par_cfg,
                    &defects,
                    Some(&ew),
                    true,
                    executor,
                    None,
                )
                .expect("par weighted");
                verify_primal_dual_certificate(
                    &grid,
                    wmode,
                    &defects,
                    Some(&ew),
                    &sol_w,
                    cert_w.as_ref().expect("cert"),
                )
                .expect("valid par weighted cert");
                assert_eq!(sol_w.total_weight, serial_w.total_weight);
                assert!(sol_w.stats.blossoms_created > 100);
            }
        }
    }
}

#[test]
fn outer_seam_skip_and_kept_paused_interaction_across_multilevel_merges() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E303_0003);
    let w = 96u32;
    let h = 96u32;

    let mut clustered = Vec::new();
    let mut seen = vec![false; (w * h) as usize];
    let mut push_pt = |x: u32, y: u32| {
        let idx = (y * w + x) as usize;
        if !seen[idx] {
            seen[idx] = true;
            clustered.push(NodeId(idx as u32));
        }
    };

    for y in [0u32, 1, 2, h - 3, h - 2, h - 1, 23, 24, 47, 48, 71, 72] {
        for x in (0..w).step_by(3) {
            if rng.random::<f64>() < 0.75 {
                push_pt(x, y);
            }
        }
    }
    for x in [0u32, 1, 23, 24, 47, 48, 71, 72, w - 2, w - 1] {
        for y in (0..h).step_by(3) {
            if rng.random::<f64>() < 0.75 {
                push_pt(x, y);
            }
        }
    }
    for _ in 0..400 {
        let x = rng.random_range(0..w);
        let y = rng.random_range(0..h);
        push_pt(x, y);
    }
    if (clustered.len() & 1) != 0 {
        clustered.pop();
    }

    let topos = [
        Topology::TorusGrid2D {
            width: w,
            height: h,
        },
        Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        },
        Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
    ];

    for topo in topos {
        let ew = gen_weights(&mut rng, topo, 12);
        for (tg, threads) in [((4, 4), 16), ((4, 3), 12), ((5, 2), 10)] {
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &clustered,
                None,
                tg,
                threads,
                false,
            );
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &clustered,
                None,
                tg,
                threads,
                true,
            );
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::SmallIntegerWeight {
                    max_edge_weight: 12,
                },
                &clustered,
                Some(&ew),
                tg,
                threads,
                false,
            );
        }
    }
}

#[test]
fn sparse_owned_head_parallel_remap_spinpool_and_rayon_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E304_0004);
    let w = 512u32;
    let h = 512u32;
    let n = (w * h) as usize;

    let mut defects = Vec::new();
    let mut seen = vec![false; n];
    for (u, used) in seen.iter_mut().enumerate().take(n) {
        if rng.random::<f64>() < 0.075 {
            *used = true;
            defects.push(NodeId(u as u32));
        }
    }
    for (cx, cy) in [(96u32, 96u32), (384, 96), (96, 384), (384, 384)] {
        for dy in 0..16u32 {
            for dx in 0..16u32 {
                if ((dx + dy) & 1) == 0 && rng.random::<f64>() < 0.85 {
                    let u = ((cy + dy) * w + (cx + dx)) as usize;
                    if !seen[u] {
                        seen[u] = true;
                        defects.push(NodeId(u as u32));
                    }
                }
            }
        }
    }
    if (defects.len() & 1) != 0 {
        defects.pop();
    }
    assert!(defects.len() >= 19_000);

    for topo in [
        Topology::TorusGrid2D {
            width: w,
            height: h,
        },
        Topology::PlanarGrid2D {
            width: w,
            height: h,
            boundary_mode: BoundaryMode::Free,
        },
    ] {
        let ew = gen_weights(&mut rng, topo, 11);
        for (tg, threads) in [((2, 1), 4), ((2, 2), 4), ((3, 2), 6)] {
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &defects,
                None,
                tg,
                threads,
                true,
            );
            assert_parallel_matches_serial_and_cert(
                topo,
                WeightMode::UnitWeight,
                &defects,
                None,
                tg,
                threads,
                false,
            );
        }
        assert_parallel_matches_serial_and_cert(
            topo,
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 11,
            },
            &defects,
            Some(&ew),
            (2, 1),
            4,
            false,
        );
    }
}

#[test]
fn large_parallel_merge_above_32k_per_half_spinpool_and_rayon_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E306_0006);
    let w = 384u32;
    let h = 384u32;
    let n = (w * h) as usize;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let grid = ImplicitGrid::new(topo).expect("grid");
    let defects = gen_defects(&mut rng, n, 0.52, true);
    assert!(defects.len() >= 74_000);

    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut arena = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
    let (serial_sol, serial_cert) = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &serial_cfg,
        &mut arena,
        &defects,
        None,
        true,
    )
    .expect("serial");
    verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &defects,
        None,
        &serial_sol,
        serial_cert.as_ref().expect("cert"),
    )
    .expect("valid serial cert");

    for &(tg, threads, enable_dist1) in &[
        ((2, 1), 4, true),
        ((2, 1), 4, false),
        ((2, 2), 4, false),
    ] {
        for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let par_cfg = SolverConfig {
                parallel_threads: threads,
                tile_grid: Some(tg),
                enable_dist1_prematch: enable_dist1,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            };
            let (par_sol, par_cert) = solve_parallel_with_executor(
                &grid,
                WeightMode::UnitWeight,
                &par_cfg,
                &defects,
                None,
                true,
                executor,
                None,
            )
            .expect("parallel");
            verify_primal_dual_certificate(
                &grid,
                WeightMode::UnitWeight,
                &defects,
                None,
                &par_sol,
                par_cert.as_ref().expect("cert"),
            )
            .expect("valid par cert");
            assert_eq!(par_sol.total_weight, serial_sol.total_weight);
            assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
        }
    }
}

#[test]
fn warm_start_tiled_above_64x64_with_250_plus_released_defects_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E307_0007);
    let w = 96u32;
    let h = 96u32;
    let n = (w * h) as usize;

    for (topo, req_even) in [
        (
            Topology::TorusGrid2D {
                width: w,
                height: h,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            false,
        ),
    ] {
        let mut defects1 = gen_defects(&mut rng, n, 0.28, req_even);
        if !defects1.contains(&NodeId(0)) {
            defects1.insert(0, NodeId(0));
            if req_even && (defects1.len() & 1) != 0 {
                defects1.pop();
            }
        }
        let ew1 = gen_weights(&mut rng, topo, 10);

        let mut defects2 = defects1.clone();
        defects2.retain(|&d| d.0 != 0 && rng.random::<f64>() > 0.14);
        let mut used = vec![false; n];
        for &d in &defects2 {
            used[d.index()] = true;
        }
        let mut added = 0usize;
        while added < 360 {
            let pick = rng.random_range(1..n);
            if !used[pick] {
                used[pick] = true;
                defects2.push(NodeId(pick as u32));
                added += 1;
            }
        }
        if req_even && (defects2.len() & 1) != 0 {
            defects2.pop();
        }
        let mut ew2 = ew1.clone();
        for w_val in ew2.horizontal.iter_mut().step_by(97) {
            *w_val = rng.random_range(1..=10);
        }
        for w_val in ew2.vertical.iter_mut().step_by(101) {
            *w_val = rng.random_range(1..=10);
        }

        let grid = ImplicitGrid::new(topo).expect("grid");
        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        for (mode, ew_a, ew_b) in [
            (WeightMode::UnitWeight, None, None),
            (
                WeightMode::SmallIntegerWeight {
                    max_edge_weight: 10,
                },
                Some(&ew1),
                Some(&ew2),
            ),
        ] {
            let mut ref_arena =
                SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
            let (ref_sol, _) =
                solve_serial(&grid, mode, &serial_cfg, &mut ref_arena, &defects2, ew_b, false)
                    .expect("serial ref");

            for &(tg, threads) in &[((3, 2), 6), ((4, 3), 12)] {
                let cfg = SolverConfig {
                    parallel_threads: threads,
                    tile_grid: Some(tg),
                    enable_dist1_prematch: false,
                    verify_certificate_debug: true,
                    ..SolverConfig::default()
                };
                let mut solver = WarpBlossomSolver::new(topo, mode, cfg).expect("solver");
                let (_, warm1) = solver
                    .solve_with_warm_state(&defects1, ew_a)
                    .expect("base solve");
                let (sol2, warm2, cert2) = solver
                    .re_solve_incremental_with_certificate(&warm1, &defects2, ew_b)
                    .expect("tiled warm solve");
                assert!(
                    warm2.released_defects() >= 250,
                    "expected >= 250 released defects, got {}",
                    warm2.released_defects()
                );
                assert!(warm2.retained_defects() > 0);
                verify_primal_dual_certificate(&grid, mode, &defects2, ew_b, &sol2, &cert2)
                    .expect("valid tiled warm cert");
                assert_eq!(sol2.total_weight, ref_sol.total_weight);
                assert_eq!(sol2.dual_objective_2x, (sol2.total_weight as i64) * 2);
            }
        }
    }
}

#[test]
fn warm_start_compact_snapshot_nested_blossoms_and_region_zero_roundtrip() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0003_E305_0005);

    for (topo, req_even) in [
        (
            Topology::TorusGrid2D {
                width: 48,
                height: 48,
            },
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 48,
                height: 48,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            false,
        ),
    ] {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let mut defects1 = gen_defects(&mut rng, n, 0.32, req_even);
        if !defects1.contains(&NodeId(0)) {
            defects1.insert(0, NodeId(0));
            if req_even && (defects1.len() & 1) != 0 {
                defects1.pop();
            }
        }
        let ew1 = gen_weights(&mut rng, topo, 12);

        let mut defects2 = defects1.clone();
        defects2.retain(|&d| d.0 != 0 && d.0 != 1 && rng.random::<f64>() > 0.12);
        for _ in 0..80 {
            let pick = NodeId(rng.random_range(2..n) as u32);
            if !defects2.contains(&pick) {
                defects2.push(pick);
            }
        }
        if req_even && (defects2.len() & 1) != 0 {
            defects2.pop();
        }
        let mut ew2 = ew1.clone();
        for w_val in ew2.horizontal.iter_mut().step_by(17) {
            *w_val = rng.random_range(1..=12);
        }
        for w_val in ew2.vertical.iter_mut().step_by(19) {
            *w_val = rng.random_range(1..=12);
        }

        for (mode, ew_a, ew_b) in [
            (WeightMode::UnitWeight, None, None),
            (
                WeightMode::SmallIntegerWeight {
                    max_edge_weight: 12,
                },
                Some(&ew1),
                Some(&ew2),
            ),
        ] {
            for (tg, threads) in [((3, 2), 6), ((4, 3), 12)] {
                let cfg = SolverConfig {
                    parallel_threads: threads,
                    tile_grid: Some(tg),
                    enable_dist1_prematch: false,
                    verify_certificate_debug: true,
                    ..SolverConfig::default()
                };
                let mut solver = WarpBlossomSolver::new(topo, mode, cfg).expect("solver");
                let (sol1, warm1) = solver
                    .solve_with_warm_state(&defects1, ew_a)
                    .expect("cold with warm");
                let (sol2_warm, warm2, cert2) = solver
                    .re_solve_incremental_with_certificate(&warm1, &defects2, ew_b)
                    .expect("warm identity");

                let grid = ImplicitGrid::new(topo).expect("grid");
                verify_primal_dual_certificate(&grid, mode, &defects2, ew_b, &sol2_warm, &cert2)
                    .expect("warm cert2");

                let serial_cfg = SolverConfig {
                    parallel_threads: 1,
                    enable_dist1_prematch: false,
                    verify_certificate_debug: true,
                    ..SolverConfig::default()
                };
                let mut arena1 = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
                let (sol1_ref, _) =
                    solve_serial(&grid, mode, &serial_cfg, &mut arena1, &defects1, ew_a, false)
                        .expect("ref1");
                let mut arena2 = SolverArena::new(grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
                let (sol2_ref, _) =
                    solve_serial(&grid, mode, &serial_cfg, &mut arena2, &defects2, ew_b, false)
                        .expect("ref2");
                assert_eq!(sol1.total_weight, sol1_ref.total_weight);
                assert_eq!(sol2_warm.total_weight, sol2_ref.total_weight);

                let (sol3_warm, _, cert3) = solver
                    .re_solve_incremental_with_certificate(&warm2, &defects1, ew_a)
                    .expect("warm chain back");
                verify_primal_dual_certificate(&grid, mode, &defects1, ew_a, &sol3_warm, &cert3)
                    .expect("warm cert3");
                assert_eq!(sol3_warm.total_weight, sol1_ref.total_weight);
            }
        }
    }

    let full_topo = Topology::TorusGrid2D {
        width: 48,
        height: 48,
    };
    let crop_topo = Topology::PlanarGrid2D {
        width: 36,
        height: 36,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let wmode = WeightMode::SmallIntegerWeight { max_edge_weight: 8 };
    let defects_full = gen_defects(&mut rng, 48 * 48, 0.34, true);
    let ew_full = gen_weights(&mut rng, full_topo, 8);
    let cfg_full = SolverConfig {
        parallel_threads: 6,
        tile_grid: Some((3, 2)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut full_solver =
        WarpBlossomSolver::new(full_topo, wmode, cfg_full).expect("full solver");
    let (_, warm_full) = full_solver
        .solve_with_warm_state(&defects_full, Some(&ew_full))
        .expect("full solve");

    let defects_crop = gen_defects(&mut rng, 36 * 36, 0.30, false);
    let ew_crop = gen_weights(&mut rng, crop_topo, 8);
    let mut crop_solver = WarpBlossomSolver::new(crop_topo, wmode, cfg_full).expect("crop solver");
    let placement = WindowPlacement::from_origin(48, 48, 6, 6);
    let (crop_warm_sol, _, crop_warm_cert) = crop_solver
        .re_solve_window_with_certificate(&warm_full, placement, &defects_crop, Some(&ew_crop))
        .expect("shifted crop warm");

    let crop_grid = ImplicitGrid::new(crop_topo).expect("crop grid");
    verify_primal_dual_certificate(
        &crop_grid,
        wmode,
        &defects_crop,
        Some(&ew_crop),
        &crop_warm_sol,
        &crop_warm_cert,
    )
    .expect("valid warm crop cert");

    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut crop_arena = SolverArena::new(crop_grid.num_nodes() as usize, serial_cfg.bucket_queue_radix);
    let (crop_ref, crop_cert) = solve_serial(
        &crop_grid,
        wmode,
        &serial_cfg,
        &mut crop_arena,
        &defects_crop,
        Some(&ew_crop),
        true,
    )
    .expect("crop serial");
    verify_primal_dual_certificate(
        &crop_grid,
        wmode,
        &defects_crop,
        Some(&ew_crop),
        &crop_ref,
        crop_cert.as_ref().expect("cert"),
    )
    .expect("valid serial crop cert");
    assert_eq!(crop_warm_sol.total_weight, crop_ref.total_weight);
    assert_eq!(
        crop_warm_sol.dual_objective_2x,
        (crop_warm_sol.total_weight as i64) * 2
    );

    let shift = SeamShift {
        axis: SeamAxis::HorizontalY,
        old_seam_index: 16,
        new_seam_index: 20,
        dirty_margin: 3,
        dirty_nodes: vec![NodeId(0), NodeId(37)],
    };
    let (shift_sol, _, shift_cert) = full_solver
        .re_solve_shifted_window_with_certificate(&warm_full, &shift, &defects_full, Some(&ew_full))
        .expect("seam shift warm");
    let full_grid = ImplicitGrid::new(full_topo).expect("full grid");
    verify_primal_dual_certificate(
        &full_grid,
        wmode,
        &defects_full,
        Some(&ew_full),
        &shift_sol,
        &shift_cert,
    )
    .expect("valid seam shift cert");
}

#[test]
fn tiled_warm_start_prematch_checks_retained_regions_across_uncut_torus_axes() {
    let w = 64u32;
    let h = 64u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let grid = ImplicitGrid::new(topo).expect("grid");
    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let node = |x: u32, y: u32| NodeId(y * w + x);

    let init_h = vec![node(63, 10), node(61, 10)];
    let mut next_h = init_h.clone();
    next_h.push(node(0, 10));
    next_h.push(node(1, 10));
    for i in 0..=10u32 {
        for j in 0..=8u32 {
            next_h.push(node(4 + 4 * i, 36 + 2 * j));
            next_h.push(node(5 + 4 * i, 36 + 2 * j));
        }
    }
    assert_eq!(next_h.len(), 202);

    let mut serial_solver_h =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg)
            .expect("serial solver h");
    let (_, warm_h) = serial_solver_h
        .solve_with_warm_state(&init_h, None)
        .expect("serial warm h");
    let (ref_sol_h, ref_cert_h) = serial_solver_h
        .solve_with_certificate(&next_h, None)
        .expect("serial ref h");
    verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &next_h,
        None,
        &ref_sol_h,
        &ref_cert_h,
    )
    .expect("serial ref cert h");

    let warm_cfg_h = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((1, 2)),
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut warm_solver_h =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, warm_cfg_h).expect("warm solver h");
    let (sol_h, _, cert_h) = warm_solver_h
        .re_solve_incremental_with_certificate(&warm_h, &next_h, None)
        .expect("warm incremental h");
    verify_primal_dual_certificate(&grid, WeightMode::UnitWeight, &next_h, None, &sol_h, &cert_h)
        .expect("valid horizontal wrap warm cert");
    assert_eq!(sol_h.total_weight, ref_sol_h.total_weight);
    assert_eq!(sol_h.dual_objective_2x, (sol_h.total_weight as i64) * 2);

    let init_v = vec![node(10, 63), node(10, 61)];
    let mut next_v = init_v.clone();
    next_v.push(node(10, 0));
    next_v.push(node(10, 1));
    for i in 0..=10u32 {
        for j in 0..=8u32 {
            next_v.push(node(36 + 2 * j, 4 + 4 * i));
            next_v.push(node(36 + 2 * j, 5 + 4 * i));
        }
    }
    assert_eq!(next_v.len(), 202);

    let mut serial_solver_v =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).expect("serial solver v");
    let (_, warm_v) = serial_solver_v
        .solve_with_warm_state(&init_v, None)
        .expect("serial warm v");
    let (ref_sol_v, ref_cert_v) = serial_solver_v
        .solve_with_certificate(&next_v, None)
        .expect("serial ref v");
    verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &next_v,
        None,
        &ref_sol_v,
        &ref_cert_v,
    )
    .expect("serial ref cert v");

    let warm_cfg_v = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((2, 1)),
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut warm_solver_v =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, warm_cfg_v).expect("warm solver v");
    let (sol_v, _, cert_v) = warm_solver_v
        .re_solve_incremental_with_certificate(&warm_v, &next_v, None)
        .expect("warm incremental v");
    verify_primal_dual_certificate(&grid, WeightMode::UnitWeight, &next_v, None, &sol_v, &cert_v)
        .expect("valid vertical wrap warm cert");
    assert_eq!(sol_v.total_weight, ref_sol_v.total_weight);
    assert_eq!(sol_v.dual_objective_2x, (sol_v.total_weight as i64) * 2);
}

#[test]
fn weighted_torus_homology_matches_cheapest_wrapping_path() {
    let wmode = WeightMode::SmallIntegerWeight { max_edge_weight: 9 };

    let h_topo = Topology::TorusGrid2D {
        width: 4,
        height: 3,
    };
    let h_grid = ImplicitGrid::new(h_topo).expect("h grid");
    let mut h_horiz = vec![9u16; 4 * 3];
    h_horiz[0] = 9;
    h_horiz[1] = 1;
    h_horiz[2] = 1;
    h_horiz[3] = 1;
    let h_ew = GridEdgeWeights {
        horizontal: h_horiz,
        vertical: vec![9u16; 4 * 3],
    };
    let h_defects = vec![NodeId(0), NodeId(1)];
    for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 1)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let (sol, cert) = solve_parallel_with_executor(
            &h_grid,
            wmode,
            &cfg,
            &h_defects,
            Some(&h_ew),
            true,
            executor,
            None,
        )
        .expect("h parallel");
        verify_primal_dual_certificate(
            &h_grid,
            wmode,
            &h_defects,
            Some(&h_ew),
            &sol,
            cert.as_ref().expect("cert"),
        )
        .expect("h parallel cert");
        assert_eq!(sol.total_weight, 3);
        assert_eq!(sol.pairs.len(), 1);
        assert_eq!(sol.pairs[0].torus_crossing, [true, false]);
        assert_eq!(sol.homology_winding, Some([true, false]));
    }

    let warm_cfg = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((2, 1)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut h_solver = WarpBlossomSolver::new(h_topo, wmode, warm_cfg).expect("h solver");
    let uniform_ew = GridEdgeWeights {
        horizontal: vec![9u16; 4 * 3],
        vertical: vec![9u16; 4 * 3],
    };
    let (_, h_warm_init) = h_solver
        .solve_with_warm_state(&h_defects, Some(&uniform_ew))
        .expect("h warm init");
    let (h_inc_sol, h_warm2, h_inc_cert) = h_solver
        .re_solve_incremental_with_certificate(&h_warm_init, &h_defects, Some(&h_ew))
        .expect("h warm incremental");
    verify_primal_dual_certificate(&h_grid, wmode, &h_defects, Some(&h_ew), &h_inc_sol, &h_inc_cert)
        .expect("h warm inc cert");
    assert_eq!(h_inc_sol.total_weight, 3);
    assert_eq!(h_inc_sol.pairs[0].torus_crossing, [true, false]);
    assert_eq!(h_inc_sol.homology_winding, Some([true, false]));

    let h_shifted_defects = vec![NodeId(0), NodeId(3)];
    let mut h_shifted_horiz = vec![9u16; 4 * 3];
    h_shifted_horiz[0] = 1;
    h_shifted_horiz[1] = 1;
    h_shifted_horiz[2] = 1;
    h_shifted_horiz[3] = 9;
    let h_shifted_ew = GridEdgeWeights {
        horizontal: h_shifted_horiz,
        vertical: vec![9u16; 4 * 3],
    };
    let h_place = WindowPlacement::from_origin(4, 3, 1, 0);
    let (h_win_sol, _, h_win_cert) = h_solver
        .re_solve_window_with_certificate(
            &h_warm2,
            h_place,
            &h_shifted_defects,
            Some(&h_shifted_ew),
        )
        .expect("h warm window");
    verify_primal_dual_certificate(
        &h_grid,
        wmode,
        &h_shifted_defects,
        Some(&h_shifted_ew),
        &h_win_sol,
        &h_win_cert,
    )
    .expect("h warm win cert");
    assert_eq!(h_win_sol.total_weight, 3);
    assert_eq!(h_win_sol.pairs[0].torus_crossing, [false, false]);
    assert_eq!(h_win_sol.homology_winding, Some([false, false]));

    let h_win_wrap_ew = GridEdgeWeights {
        horizontal: vec![9, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9],
        vertical: vec![9u16; 4 * 3],
    };
    let (h_win_wrap_sol, _, h_win_wrap_cert) = h_solver
        .re_solve_window_with_certificate(
            &h_warm2,
            WindowPlacement::from_origin(4, 3, 0, 0),
            &h_defects,
            Some(&h_win_wrap_ew),
        )
        .expect("h warm window wrap");
    verify_primal_dual_certificate(
        &h_grid,
        wmode,
        &h_defects,
        Some(&h_win_wrap_ew),
        &h_win_wrap_sol,
        &h_win_wrap_cert,
    )
    .expect("h warm win wrap cert");
    assert_eq!(h_win_wrap_sol.total_weight, 3);
    assert_eq!(h_win_wrap_sol.pairs[0].torus_crossing, [true, false]);
    assert_eq!(h_win_wrap_sol.homology_winding, Some([true, false]));

    let mut serial_h_solver = WarpBlossomSolver::new(
        h_topo,
        wmode,
        SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        },
    )
    .expect("serial h solver");
    let (_, serial_h_warm) = serial_h_solver
        .solve_with_warm_state(&h_defects, Some(&h_ew))
        .expect("serial h warm");
    let (from_serial_sol, _, from_serial_cert) = h_solver
        .re_solve_incremental_with_certificate(&serial_h_warm, &h_defects, Some(&h_ew))
        .expect("warm from serial");
    verify_primal_dual_certificate(
        &h_grid,
        wmode,
        &h_defects,
        Some(&h_ew),
        &from_serial_sol,
        &from_serial_cert,
    )
    .expect("warm from serial cert");
    assert_eq!(from_serial_sol.total_weight, 3);
    assert_eq!(from_serial_sol.pairs[0].torus_crossing, [true, false]);
    assert_eq!(from_serial_sol.homology_winding, Some([true, false]));

    let v_topo = Topology::TorusGrid2D {
        width: 3,
        height: 4,
    };
    let v_grid = ImplicitGrid::new(v_topo).expect("v grid");
    let mut v_vert = vec![9u16; 3 * 4];
    v_vert[0] = 9;
    v_vert[3] = 1;
    v_vert[6] = 1;
    v_vert[9] = 1;
    let v_ew = GridEdgeWeights {
        horizontal: vec![9u16; 3 * 4],
        vertical: v_vert,
    };
    let v_defects = vec![NodeId(0), NodeId(3)];
    for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((1, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let (sol, cert) = solve_parallel_with_executor(
            &v_grid,
            wmode,
            &cfg,
            &v_defects,
            Some(&v_ew),
            true,
            executor,
            None,
        )
        .expect("v parallel");
        verify_primal_dual_certificate(
            &v_grid,
            wmode,
            &v_defects,
            Some(&v_ew),
            &sol,
            cert.as_ref().expect("cert"),
        )
        .expect("v parallel cert");
        assert_eq!(sol.total_weight, 3);
        assert_eq!(sol.pairs.len(), 1);
        assert_eq!(sol.pairs[0].torus_crossing, [false, true]);
        assert_eq!(sol.homology_winding, Some([false, true]));
    }
    let mut v_solver = WarpBlossomSolver::new(v_topo, wmode, warm_cfg).expect("v solver");
    let (_, v_warm) = v_solver
        .solve_with_warm_state(&v_defects, Some(&v_ew))
        .expect("v warm");
    let (v_inc_sol, _, v_inc_cert) = v_solver
        .re_solve_incremental_with_certificate(&v_warm, &v_defects, Some(&v_ew))
        .expect("v inc");
    verify_primal_dual_certificate(&v_grid, wmode, &v_defects, Some(&v_ew), &v_inc_sol, &v_inc_cert)
        .expect("v inc cert");
    assert_eq!(v_inc_sol.total_weight, 3);
    assert_eq!(v_inc_sol.pairs[0].torus_crossing, [false, true]);
    assert_eq!(v_inc_sol.homology_winding, Some([false, true]));

    let t2_topo = Topology::TorusGrid2D {
        width: 2,
        height: 2,
    };
    let t2_grid = ImplicitGrid::new(t2_topo).expect("t2 grid");
    let t2_ew = GridEdgeWeights {
        horizontal: vec![9, 1, 9, 9],
        vertical: vec![9, 9, 9, 9],
    };
    let t2_defects = vec![NodeId(0), NodeId(1)];
    let t2_cfg = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((1, 1)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let (t2_sol, t2_cert) = solve_parallel_with_executor(
        &t2_grid,
        wmode,
        &t2_cfg,
        &t2_defects,
        Some(&t2_ew),
        true,
        ParallelExecutor::SpinPool,
        None,
    )
    .expect("t2 parallel");
    verify_primal_dual_certificate(
        &t2_grid,
        wmode,
        &t2_defects,
        Some(&t2_ew),
        &t2_sol,
        t2_cert.as_ref().expect("cert"),
    )
    .expect("t2 cert");
    assert_eq!(t2_sol.total_weight, 1);
    assert_eq!(t2_sol.pairs[0].torus_crossing, [true, false]);
    assert_eq!(t2_sol.homology_winding, Some([true, false]));
}

#[test]
fn weighted_strip_avoids_doubled_i32_overflow_and_reports_true_overflow() {
    let wmode = WeightMode::SmallIntegerWeight {
        max_edge_weight: u16::MAX,
    };
    let ok_topo = Topology::PlanarGrid2D {
        width: 16_386,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let ok_grid = ImplicitGrid::new(ok_topo).expect("ok grid");
    let ok_ew = GridEdgeWeights {
        horizontal: vec![u16::MAX; 16_385],
        vertical: Vec::new(),
    };
    let ok_defects = [NodeId(0), NodeId(16_385)];
    for tile_grid in [(1, 1), (2, 1)] {
        for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let cfg = SolverConfig {
                parallel_threads: 2,
                tile_grid: Some(tile_grid),
                enable_dist1_prematch: false,
                verify_certificate_debug: true,
                ..SolverConfig::default()
            };
            let (sol, cert) = solve_parallel_with_executor(
                &ok_grid,
                wmode,
                &cfg,
                &ok_defects,
                Some(&ok_ew),
                true,
                executor,
                None,
            )
            .expect("valid large strip");
            let cert = cert.expect("cert");
            verify_primal_dual_certificate(
                &ok_grid,
                wmode,
                &ok_defects,
                Some(&ok_ew),
                &sol,
                &cert,
            )
            .expect("valid large strip cert");
            assert_eq!(sol.total_weight, 1_073_790_975);
            assert_eq!(sol.dual_objective_2x, 2_147_581_950);
        }
    }

    let ov_topo = Topology::PlanarGrid2D {
        width: 32_770,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let ov_grid = ImplicitGrid::new(ov_topo).expect("ov grid");
    let ov_ew = GridEdgeWeights {
        horizontal: vec![u16::MAX; 32_769],
        vertical: Vec::new(),
    };
    let ov_defects = [NodeId(0), NodeId(32_769)];
    for tile_grid in [(1, 1), (2, 1)] {
        let cfg = SolverConfig {
            parallel_threads: 2,
            tile_grid: Some(tile_grid),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let err = solve_parallel_with_executor(
            &ov_grid,
            wmode,
            &cfg,
            &ov_defects,
            Some(&ov_ew),
            false,
            ParallelExecutor::SpinPool,
            None,
        )
        .unwrap_err();
        assert_eq!(err, WarpError::WeightOverflow);
    }
}
