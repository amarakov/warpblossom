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
    Topology, WarpBlossomSolver, WeightMode, WindowPlacement,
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
