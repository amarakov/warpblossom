use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use warpblossom::arena::SolverArena;
use warpblossom::bucket_queue::{CircularBucketQueue, BUCKET_RELEASE_CAPACITY};
use warpblossom::grid::ImplicitGrid;
use warpblossom::parallel_blossom::{solve_parallel_with_executor, ParallelExecutor};
use warpblossom::serial_blossom::solve_serial;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig, Topology,
    WarpBlossomSolver, WeightMode, WindowPlacement,
};

fn gen_defects(
    rng: &mut ChaCha8Rng,
    n: usize,
    density: f64,
    require_even: bool,
    force_node_zero: bool,
) -> Vec<NodeId> {
    let mut defects = Vec::new();
    for u in 0..n {
        if (force_node_zero && u == 0) || rng.random::<f64>() < density {
            defects.push(NodeId(u as u32));
        }
    }
    if require_even && (defects.len() & 1) != 0 {
        if defects.len() == n {
            defects.pop();
        } else {
            let mut pick = rng.random_range(1..n) as u32;
            while defects.contains(&NodeId(pick)) {
                pick = (pick + 1) % (n as u32);
                if pick == 0 {
                    pick = 1;
                }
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
fn bucket_queue_radix4_and_oversized_empty_bucket_capacity_release() {
    let mut q = CircularBucketQueue::<u32>::new(1);
    assert_eq!(q.radix(), 4);
    assert!(q.is_empty());
    assert_eq!(q.len(), 0);

    let big_n = BUCKET_RELEASE_CAPACITY + 5_000;
    for i in 0..big_n {
        q.push(0, i as u32);
    }
    assert_eq!(q.len(), big_n);
    assert_eq!(q.overflow_len(), 0);
    assert!(q.max_bucket_capacity() > BUCKET_RELEASE_CAPACITY);

    let mut popped = 0usize;
    while q.pop_at(0).is_some() {
        popped += 1;
    }
    assert_eq!(popped, big_n);
    assert!(q.is_empty());
    assert_eq!(q.max_bucket_capacity(), 0);

    for i in 0..big_n {
        q.push(1, i as u32);
    }
    for i in 0..200u32 {
        q.push(2, i);
    }
    assert!(q.max_bucket_capacity() > BUCKET_RELEASE_CAPACITY);

    q.clear();
    assert!(q.is_empty());
    assert!(q.max_bucket_capacity() <= BUCKET_RELEASE_CAPACITY);
    assert!(q.max_bucket_capacity() >= 200);

    q.clear_and_release();
    assert_eq!(q.max_bucket_capacity(), 0);
    assert_eq!(q.overflow_capacity(), 0);
}

#[test]
fn bucket_queue_binary_heap_overflow_ordering_dups_large_gaps_and_oracle_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x90E0_B144_0001);

    for &radix in &[4usize, 16, 64, 256] {
        let mut q = CircularBucketQueue::<u32>::new(radix);
        assert_eq!(q.radix(), radix);
        let mut oracle: BTreeMap<i32, Vec<u32>> = BTreeMap::new();
        let mut cur_t = 0i32;

        for step in 0..4_000u32 {
            let n_push = rng.random_range(1..=6usize);
            for k in 0..n_push {
                let dt = match rng.random_range(0..5u8) {
                    0 => 0,
                    1 => rng.random_range(0..=(radix as i32) * 2),
                    2 => rng.random_range(0..=500),
                    3 => rng.random_range(10_000..=30_000),
                    _ => rng.random_range(100_000..=200_000),
                };
                let t = cur_t + dt;
                let item = step * 16 + (k as u32);
                q.push(t, item);
                oracle.entry(t).or_default().push(item);
            }

            let drain_steps = rng.random_range(1..=3usize);
            for _ in 0..drain_steps {
                let expected_t = oracle.keys().next().copied();
                let got_t = q.peek_next_time(cur_t);
                assert_eq!(got_t, expected_t);
                let Some(next_t) = got_t else {
                    break;
                };
                cur_t = next_t;
                q.advance_to(cur_t);

                let mut got_items = Vec::new();
                while let Some(v) = q.pop_at(cur_t) {
                    got_items.push(v);
                }
                let mut exp_items = oracle.remove(&cur_t).expect("oracle entry");
                got_items.sort_unstable();
                exp_items.sort_unstable();
                assert_eq!(got_items, exp_items);
            }
        }

        while let Some(next_t) = q.peek_next_time(cur_t) {
            let exp_t = oracle.keys().next().copied();
            assert_eq!(Some(next_t), exp_t);
            cur_t = next_t;
            q.advance_to(cur_t);
            let mut got_items = Vec::new();
            while let Some(v) = q.pop_at(cur_t) {
                got_items.push(v);
            }
            let mut exp_items = oracle.remove(&cur_t).expect("oracle entry");
            got_items.sort_unstable();
            exp_items.sort_unstable();
            assert_eq!(got_items, exp_items);
        }
        assert!(oracle.is_empty());
        assert!(q.is_empty());
        assert_eq!(q.overflow_len(), 0);
    }

    let mut q_ov = CircularBucketQueue::<u32>::new(4);
    let ov_n = BUCKET_RELEASE_CAPACITY + 4_096;
    for i in 0..ov_n {
        q_ov.push(50_000 + ((i & 7) as i32), i as u32);
    }
    assert_eq!(q_ov.overflow_len(), ov_n);
    assert!(q_ov.overflow_capacity() > BUCKET_RELEASE_CAPACITY);
    assert_eq!(q_ov.peek_next_time(0), Some(50_000));

    let mut t = 0i32;
    let mut popped = 0usize;
    while let Some(nt) = q_ov.peek_next_time(t) {
        t = nt;
        q_ov.advance_to(t);
        while q_ov.pop_at(t).is_some() {
            popped += 1;
        }
    }
    assert_eq!(popped, ov_n);
    assert!(q_ov.is_empty());
    assert_eq!(q_ov.overflow_len(), 0);
    assert_eq!(q_ov.overflow_capacity(), 0);

    let mut q_max = CircularBucketQueue::<u32>::new(4);
    let far_t = i32::MAX - 2;
    q_max.push(far_t, 77);
    assert_eq!(q_max.peek_next_time(0), Some(far_t));
    q_max.advance_to(far_t);
    assert_eq!(q_max.pop_at(far_t), Some(77));
    assert!(q_max.is_empty());
}

#[test]
fn bucket_queue_large_overflow_advances_cleanly_without_quadratic_scan() {
    let mut q = CircularBucketQueue::<u32>::new(4);
    for i in 0..50_000u32 {
        q.push(10_000 + (i as i32), i);
    }
    for t in 0..10_000i32 {
        q.push(t, t as u32);
    }
    let mut cur_t = 0i32;
    let mut total_popped = 0usize;
    while let Some(nt) = q.peek_next_time(cur_t) {
        assert!(nt >= cur_t);
        cur_t = nt;
        q.advance_to(cur_t);
        while q.pop_at(cur_t).is_some() {
            total_popped += 1;
        }
    }
    assert_eq!(total_popped, 60_000);
    assert!(q.is_empty());
    assert_eq!(q.overflow_len(), 0);
}

#[test]
fn serial_arena_unit_vs_weighted_radix_and_zero_page_top_owner_reuse() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5E71_A100_0002);
    let w = 64u32;
    let h = 64u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let grid = ImplicitGrid::new(topo).expect("grid");
    let n = (w * h) as usize;
    let mut arena = SolverArena::new(n, 64);

    assert!(arena.top_owner.iter().all(|&x| x == 0));
    assert!(arena.source_leaf.iter().all(|&x| x == 0));
    assert!(arena.vert_next.iter().all(|&x| x == 0));
    assert!(arena.frozen_excess.iter().all(|&x| x == 0));

    let defects = gen_defects(&mut rng, n, 0.35, true, true);
    let cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        bucket_queue_radix: 64,
        ..SolverConfig::default()
    };

    let (sol_unit, cert_unit) = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut arena,
        &defects,
        None,
        true,
    )
    .expect("unit serial");
    assert_eq!(arena.edge_queue.radix(), 4);
    assert_eq!(arena.shrink_queue.radix(), 64);
    warpblossom::certificate::verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &defects,
        None,
        &sol_unit,
        &cert_unit.expect("cert"),
    )
    .expect("unit cert");

    let ew = gen_weights(&mut rng, topo, 400);
    let wm_w = WeightMode::SmallIntegerWeight {
        max_edge_weight: 400,
    };
    let (sol_w, cert_w) = solve_serial(
        &grid,
        wm_w,
        &cfg,
        &mut arena,
        &defects,
        Some(&ew),
        true,
    )
    .expect("weighted serial");
    assert_eq!(arena.edge_queue.radix(), 64);
    assert_eq!(arena.shrink_queue.radix(), 64);
    warpblossom::certificate::verify_primal_dual_certificate(
        &grid,
        wm_w,
        &defects,
        Some(&ew),
        &sol_w,
        &cert_w.expect("cert"),
    )
    .expect("weighted cert");

    let (sol_unit2, cert_unit2) = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut arena,
        &defects,
        None,
        true,
    )
    .expect("unit serial 2");
    assert_eq!(arena.edge_queue.radix(), 4);
    assert_eq!(sol_unit2.total_weight, sol_unit.total_weight);
    warpblossom::certificate::verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &defects,
        None,
        &sol_unit2,
        &cert_unit2.expect("cert"),
    )
    .expect("unit cert 2");

    arena.clear_previous_solve();
    assert!(arena.top_owner.iter().all(|&x| x == 0));
    assert!(arena.source_leaf.iter().all(|&x| x == 0));
    assert!(arena.vert_next.iter().all(|&x| x == 0));
    assert!(arena.frozen_excess.iter().all(|&x| x == 0));
}

#[test]
fn weighted_high_weight_overflow_and_open_boundary_spinpool_rayon_serial_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x70E1_6070_0003);
    let cases = [
        (
            Topology::TorusGrid2D {
                width: 96,
                height: 96,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 500,
            },
            0.25,
            true,
            false,
            Some((4, 4)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 80,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 500,
            },
            0.30,
            true,
            false,
            Some((3, 2)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 96,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 450,
            },
            0.35,
            false,
            false,
            Some((4, 2)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 112,
                height: 112,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            0.42,
            false,
            false,
            Some((4, 4)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 112,
                height: 112,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            0.42,
            false,
            true,
            Some((2, 4)),
        ),
        (
            Topology::TorusGrid2D {
                width: 128,
                height: 128,
            },
            WeightMode::UnitWeight,
            0.48,
            true,
            false,
            Some((4, 4)),
        ),
        (
            Topology::TorusGrid2D {
                width: 128,
                height: 128,
            },
            WeightMode::UnitWeight,
            0.04,
            true,
            false,
            Some((4, 4)),
        ),
    ];

    for (topo, wm, density, req_even, prematch, tile_grid) in cases {
        let (w, h) = topo.dimensions();
        let defects = gen_defects(&mut rng, (w * h) as usize, density, req_even, true);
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

        let grid = ImplicitGrid::new(topo).expect("grid");
        let par_cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid,
            enable_dist1_prematch: prematch,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let (par_sol, par_cert) = solve_parallel_with_executor(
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
            serial_solver
                .verify_certificate(&defects, ew.as_ref(), &par_sol, &par_cert.expect("cert"))
                .expect("parallel cert");
            assert_eq!(par_sol.total_weight, serial_sol.total_weight);
            assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
        }
    }
}

#[test]
fn global_node_arena_region_zero_and_warm_start_roundtrips() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x0A0A_57A7_0004);
    for wm in [
        WeightMode::UnitWeight,
        WeightMode::SmallIntegerWeight {
            max_edge_weight: 120,
        },
    ] {
        let topo = Topology::TorusGrid2D {
            width: 96,
            height: 96,
        };
        let n = 96 * 96;
        let defects_a = gen_defects(&mut rng, n, 0.32, true, true);
        let ew = match wm {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                Some(gen_weights(&mut rng, topo, max_edge_weight))
            }
        };

        let mut defects_b = defects_a.clone();
        for u in 1..n {
            let x = u % 96;
            let y = u / 96;
            if x < 16 && y < 16 && rng.random::<f64>() < 0.30 {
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
        let mut solver = WarpBlossomSolver::new(topo, wm, cfg).expect("solver");
        let (sol_a, warm_a) = solver
            .solve_with_warm_state(&defects_a, ew.as_ref())
            .expect("warm a");
        let (sol_a_cold, cert_a_cold) = solver
            .solve_with_certificate(&defects_a, ew.as_ref())
            .expect("cold a");
        solver
            .verify_certificate(&defects_a, ew.as_ref(), &sol_a_cold, &cert_a_cold)
            .expect("cert a");
        assert_eq!(sol_a.total_weight, sol_a_cold.total_weight);

        let (sol_b_warm, warm_b, cert_b) = solver
            .re_solve_incremental_with_certificate(&warm_a, &defects_b, ew.as_ref())
            .expect("inc b");
        solver
            .verify_certificate(&defects_b, ew.as_ref(), &sol_b_warm, &cert_b)
            .expect("cert b");
        let (sol_b_cold, _) = solver
            .solve_with_certificate(&defects_b, ew.as_ref())
            .expect("cold b");
        assert_eq!(sol_b_warm.total_weight, sol_b_cold.total_weight);

        let shift = SeamShift {
            axis: SeamAxis::VerticalX,
            old_seam_index: 48,
            new_seam_index: 52,
            dirty_margin: 4,
            dirty_nodes: Vec::new(),
        };
        let (sol_c_warm, warm_c, cert_c) = solver
            .re_solve_shifted_window_with_certificate(&warm_b, &shift, &defects_a, ew.as_ref())
            .expect("shift c");
        solver
            .verify_certificate(&defects_a, ew.as_ref(), &sol_c_warm, &cert_c)
            .expect("cert c");
        assert_eq!(sol_c_warm.total_weight, sol_a.total_weight);

        if matches!(wm, WeightMode::UnitWeight) {
            let win_topo = Topology::PlanarGrid2D {
                width: 80,
                height: 80,
                boundary_mode: BoundaryMode::Free,
            };
            let mut win_solver = WarpBlossomSolver::new(win_topo, wm, cfg).expect("win solver");
            let win_defects = gen_defects(&mut rng, 80 * 80, 0.30, true, true);
            let placement = WindowPlacement::from_origin(96, 96, 4, 4);
            let (sol_w_warm, _, cert_w) = win_solver
                .re_solve_window_with_certificate(&warm_c, placement, &win_defects, None)
                .expect("window warm");
            win_solver
                .verify_certificate(&win_defects, None, &sol_w_warm, &cert_w)
                .expect("cert w");
            let (sol_w_cold, _) = win_solver
                .solve_with_certificate(&win_defects, None)
                .expect("cold w");
            assert_eq!(sol_w_warm.total_weight, sol_w_cold.total_weight);
        }
    }
}

#[test]
fn weighted_nested_blossoms_and_singleton_boundary_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB105_0E16_0005);
    for topo in [
        Topology::TorusGrid2D {
            width: 80,
            height: 80,
        },
        Topology::PlanarGrid2D {
            width: 80,
            height: 80,
            boundary_mode: BoundaryMode::Free,
        },
        Topology::PlanarGrid2D {
            width: 80,
            height: 80,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
    ] {
        let req_even = !topo.has_open_boundary();
        let (w, h) = topo.dimensions();
        let defects = gen_defects(&mut rng, (w * h) as usize, 0.50, req_even, true);
        let ew = gen_weights(&mut rng, topo, 80);
        let wm = WeightMode::SmallIntegerWeight {
            max_edge_weight: 80,
        };
        let grid = ImplicitGrid::new(topo).expect("grid");

        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut serial = WarpBlossomSolver::new(topo, wm, serial_cfg).expect("serial");
        let (s_sol, s_cert) = serial
            .solve_with_certificate(&defects, Some(&ew))
            .expect("serial solve");
        serial
            .verify_certificate(&defects, Some(&ew), &s_sol, &s_cert)
            .expect("serial cert");
        assert!(s_sol.stats.blossoms_created > 100);
        assert!(s_sol.stats.blossoms_expanded > 50);

        let par_cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: Some((4, 4)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        for executor in [ParallelExecutor::SpinPool, ParallelExecutor::Rayon] {
            let (p_sol, p_cert) = solve_parallel_with_executor(
                &grid,
                wm,
                &par_cfg,
                &defects,
                Some(&ew),
                true,
                executor,
                None,
            )
            .expect("par solve");
            serial
                .verify_certificate(&defects, Some(&ew), &p_sol, &p_cert.expect("cert"))
                .expect("par cert");
            assert_eq!(p_sol.total_weight, s_sol.total_weight);
            assert_eq!(p_sol.dual_objective_2x, (p_sol.total_weight as i64) * 2);
            assert!(p_sol.stats.blossoms_created > 100);
        }
    }
}

