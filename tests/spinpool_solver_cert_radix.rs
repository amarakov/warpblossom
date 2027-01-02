use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use warpblossom::certificate::verify_primal_dual_certificate;
use warpblossom::grid::ImplicitGrid;
use warpblossom::spin_pool::SpinPool;
use warpblossom::{
    BlossomDualEntry, BlossomId, BoundaryMode, DualCertificate, EventRadixHeap, GridEdgeWeights,
    MatchedPair, MatchingSolution, MwpmBackend, NodeId, RadixHeap, SeamAxis, SeamShift,
    SerialWarpBlossomBackend, SolveStats, SolverConfig, Topology, WarpBlossomSolver, WarpError,
    WeightMode, WindowPlacement,
};

#[test]
fn spin_pool_done_worker_parks_during_slow_oper_a_and_resumes_cleanly() {
    let pool = SpinPool::new(1);
    let (w0, w1) = pool.join(|| 10usize, || 20usize);
    assert_eq!(w0 + w1, 30);

    let b_finished = AtomicBool::new(false);
    let observed_parked_during_a = AtomicBool::new(false);
    let (ra, rb) = pool.join(
        || {
            while !b_finished.load(Ordering::Acquire) {
                thread::yield_now();
            }
            let deadline = Instant::now() + Duration::from_millis(60);
            while Instant::now() < deadline {
                if pool.parked_worker_count() == 1 {
                    observed_parked_during_a.store(true, Ordering::Release);
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(4));
            assert_eq!(pool.parked_worker_count(), 1);
            111usize
        },
        || {
            b_finished.store(true, Ordering::Release);
            222usize
        },
    );
    assert_eq!((ra, rb), (111, 222));
    assert!(observed_parked_during_a.load(Ordering::Acquire));
    assert_eq!(pool.parked_worker_count(), 1);

    let (r2a, r2b) = pool.join(|| 7usize, || 8usize);
    assert_eq!((r2a, r2b), (7, 8));

    let b_done_panic_a = AtomicBool::new(false);
    let caller_panic = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(
            || -> usize {
                while !b_done_panic_a.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                let deadline = Instant::now() + Duration::from_millis(50);
                while pool.parked_worker_count() < 1 && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(pool.parked_worker_count(), 1);
                panic!("slow caller panic after worker parked");
            },
            || -> usize {
                b_done_panic_a.store(true, Ordering::Release);
                9
            },
        )
    }));
    assert!(caller_panic.is_err());
    assert_eq!(pool.parked_worker_count(), 1);

    let b_started_panic = AtomicBool::new(false);
    let worker_panic = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(
            || -> usize {
                while !b_started_panic.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                let deadline = Instant::now() + Duration::from_millis(50);
                while pool.parked_worker_count() < 1 && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(pool.parked_worker_count(), 1);
                1
            },
            || -> usize {
                b_started_panic.store(true, Ordering::Release);
                panic!("fast worker panic before parking in done state");
            },
        )
    }));
    assert!(worker_panic.is_err());
    assert_eq!(pool.parked_worker_count(), 1);

    let (r3a, r3b) = pool.join(|| 40usize, || 2usize);
    assert_eq!(r3a + r3b, 42);

    let b_done_drop = AtomicBool::new(false);
    let _ = pool.join(
        || {
            while !b_done_drop.load(Ordering::Acquire) {
                thread::yield_now();
            }
            let deadline = Instant::now() + Duration::from_millis(50);
            while pool.parked_worker_count() < 1 && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(pool.parked_worker_count(), 1);
        },
        || {
            b_done_drop.store(true, Ordering::Release);
        },
    );
    assert_eq!(pool.parked_worker_count(), 1);
    drop(pool);
}

#[test]
fn spin_pool_slot_done_parked_concurrent_stress_no_deadlock() {
    let pool = SpinPool::new(4);
    let total_joins = AtomicUsize::new(0);

    thread::scope(|s| {
        for tid in 0..4usize {
            let pool_ref = &pool;
            let counter_ref = &total_joins;
            s.spawn(move || {
                for round in 0..32usize {
                    let sleep_us = ((tid * 13 + round * 37) % 1400) as u64;
                    let (a, b) = if (round & 1) == 0 {
                        pool_ref.join(
                            || {
                                if sleep_us > 0 {
                                    thread::sleep(Duration::from_micros(sleep_us));
                                }
                                round * 3 + tid
                            },
                            || round * 5 + tid,
                        )
                    } else {
                        pool_ref.join(
                            || round * 3 + tid,
                            || {
                                if sleep_us > 0 {
                                    thread::sleep(Duration::from_micros(sleep_us));
                                }
                                round * 5 + tid
                            },
                        )
                    };
                    assert_eq!(a, round * 3 + tid);
                    assert_eq!(b, round * 5 + tid);
                    counter_ref.fetch_add(1, Ordering::Relaxed);

                    for burst in 0..8usize {
                        let (ba, bb) = pool_ref.join(|| burst + 1, || burst + 2);
                        assert_eq!(ba + bb, 2 * burst + 3);
                    }
                }
            });
        }
    });

    assert_eq!(total_joins.load(Ordering::Relaxed), 4 * 32);
    drop(pool);
}

#[test]
fn warp_solver_zero_defect_fast_path_all_modes_and_validation() {
    let rayon_default = rayon::current_num_threads();
    let custom_threads = if rayon_default == 2 { 3 } else { 2 };
    let par_cfg = SolverConfig {
        parallel_threads: custom_threads,
        tile_grid: Some((2, 2)),
        ..SolverConfig::default()
    };

    let torus = Topology::TorusGrid2D {
        width: 32,
        height: 32,
    };
    let mut torus_solver = WarpBlossomSolver::new(torus, WeightMode::UnitWeight, par_cfg).unwrap();
    let dbg_initial = format!("{:?}", torus_solver);
    assert!(dbg_initial.contains("arena: None"));
    assert!(dbg_initial.contains("thread_pool: None"));

    let sol = torus_solver.solve(&[], None).unwrap();
    assert_eq!(sol.total_weight, 0);
    assert_eq!(sol.dual_objective_2x, 0);
    assert!(sol.pairs.is_empty());
    assert_eq!(sol.homology_winding, Some([false, false]));
    assert_eq!(sol.stats.num_nodes, 32 * 32);
    assert_eq!(sol.stats.num_defects, 0);

    let (sol_c, cert_c) = torus_solver.solve_with_certificate(&[], None).unwrap();
    assert_eq!(sol_c.total_weight, 0);
    assert_eq!(cert_c.node_duals_2x.len(), 32 * 32);
    assert!(cert_c.node_duals_2x.iter().all(|&y| y == 0));
    assert!(cert_c.blossom_duals.is_empty());
    torus_solver
        .verify_certificate(&[], None, &sol_c, &cert_c)
        .unwrap();

    let (sol_w, warm0) = torus_solver.solve_with_warm_state(&[], None).unwrap();
    assert_eq!(sol_w.total_weight, 0);
    assert_eq!(warm0.node_duals_2x().len(), 32 * 32);
    assert!(warm0.blossom_duals().is_empty());

    let dbg_after_zero = format!("{:?}", torus_solver);
    assert!(dbg_after_zero.contains("arena: None"));
    assert!(dbg_after_zero.contains("thread_pool: None"));

    let (z2z_sol, warm_z2z, z2z_cert) = torus_solver
        .re_solve_incremental_with_certificate(&warm0, &[], None)
        .unwrap();
    assert_eq!(z2z_sol.total_weight, 0);
    torus_solver
        .verify_certificate(&[], None, &z2z_sol, &z2z_cert)
        .unwrap();

    let next_defects = [NodeId(0), NodeId(3), NodeId(64), NodeId(67)];
    let (inc_sol, inc_warm, inc_cert) = torus_solver
        .re_solve_incremental_with_certificate(&warm_z2z, &next_defects, None)
        .unwrap();
    assert_eq!(inc_sol.total_weight, 4);
    torus_solver
        .verify_certificate(&next_defects, None, &inc_sol, &inc_cert)
        .unwrap();

    let dbg_after_warm = format!("{:?}", torus_solver);
    assert!(dbg_after_warm.contains("arena: None"));
    assert!(!dbg_after_warm.contains("thread_pool: None"));

    let shift = SeamShift {
        axis: SeamAxis::HorizontalY,
        old_seam_index: 0,
        new_seam_index: 2,
        dirty_margin: 1,
        dirty_nodes: vec![],
    };
    let (shift_sol, shift_warm, shift_cert) = torus_solver
        .re_solve_shifted_window_with_certificate(&inc_warm, &shift, &next_defects, None)
        .unwrap();
    assert_eq!(shift_sol.total_weight, 4);
    torus_solver
        .verify_certificate(&next_defects, None, &shift_sol, &shift_cert)
        .unwrap();

    let placement = WindowPlacement::from_origin(32, 32, 1, 1);
    let (win_sol, _, win_cert) = torus_solver
        .re_solve_window_with_certificate(&shift_warm, placement, &next_defects, None)
        .unwrap();
    assert_eq!(win_sol.total_weight, 4);
    torus_solver
        .verify_certificate(&next_defects, None, &win_sol, &win_cert)
        .unwrap();

    let planar_open = Topology::PlanarGrid2D {
        width: 24,
        height: 24,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let weighted_mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: 100,
    };
    let mut weighted_solver =
        WarpBlossomSolver::new(planar_open, weighted_mode, par_cfg).unwrap();
    assert_eq!(
        weighted_solver.solve(&[], None),
        Err(WarpError::WeightLengthMismatch)
    );
    let bad_len_ew = GridEdgeWeights {
        horizontal: vec![1u16; 10],
        vertical: vec![1u16; 10],
    };
    assert_eq!(
        weighted_solver.solve(&[], Some(&bad_len_ew)),
        Err(WarpError::WeightLengthMismatch)
    );
    let bad_val_ew = GridEdgeWeights {
        horizontal: vec![101u16; 24 * 23],
        vertical: vec![1u16; 23 * 24],
    };
    assert_eq!(
        weighted_solver.solve(&[], Some(&bad_val_ew)),
        Err(WarpError::WeightExceedsBound)
    );
    let valid_ew = GridEdgeWeights {
        horizontal: vec![7u16; 24 * 23],
        vertical: vec![9u16; 23 * 24],
    };
    let (wsol0, wcert0) = weighted_solver
        .solve_with_certificate(&[], Some(&valid_ew))
        .unwrap();
    assert_eq!(wsol0.total_weight, 0);
    assert_eq!(wsol0.homology_winding, None);
    weighted_solver
        .verify_certificate(&[], Some(&valid_ew), &wsol0, &wcert0)
        .unwrap();
    let (_, wwarm0) = weighted_solver
        .solve_with_warm_state(&[], Some(&valid_ew))
        .unwrap();
    let (winc_sol, _, winc_cert) = weighted_solver
        .re_solve_incremental_with_certificate(&wwarm0, &[NodeId(0), NodeId(1)], Some(&valid_ew))
        .unwrap();
    assert_eq!(winc_sol.total_weight, 2);
    weighted_solver
        .verify_certificate(&[NodeId(0), NodeId(1)], Some(&valid_ew), &winc_sol, &winc_cert)
        .unwrap();
}

#[test]
fn serial_backend_reuses_solver_and_handles_errors_and_mode_switches() {
    let mut backend = SerialWarpBlossomBackend::new(SolverConfig::default());
    assert_eq!(backend.name(), "warpblossom-serial");

    let planar_free = Topology::PlanarGrid2D {
        width: 16,
        height: 16,
        boundary_mode: BoundaryMode::Free,
    };
    let s1 = backend
        .solve(
            planar_free,
            WeightMode::UnitWeight,
            &[NodeId(0), NodeId(17)],
            None,
        )
        .unwrap();
    assert_eq!(s1.total_weight, 2);

    assert_eq!(
        backend.solve(planar_free, WeightMode::UnitWeight, &[NodeId(0)], None),
        Err(WarpError::OddDefectCount)
    );
    assert_eq!(
        backend.solve(
            planar_free,
            WeightMode::UnitWeight,
            &[NodeId(1), NodeId(1)],
            None,
        ),
        Err(WarpError::DuplicateDefect)
    );
    assert_eq!(
        backend.solve(
            planar_free,
            WeightMode::UnitWeight,
            &[NodeId(0), NodeId(999)],
            None,
        ),
        Err(WarpError::OutOfBoundsNode)
    );
    assert_eq!(
        backend.solve(
            Topology::PlanarGrid2D {
                width: 0,
                height: 4,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            &[],
            None,
        ),
        Err(WarpError::InvalidDimensions)
    );

    let s2 = backend
        .solve(
            planar_free,
            WeightMode::UnitWeight,
            &[NodeId(2), NodeId(5), NodeId(32), NodeId(36)],
            None,
        )
        .unwrap();
    assert_eq!(s2.total_weight, 7);

    let torus = Topology::TorusGrid2D {
        width: 12,
        height: 12,
    };
    let ew_torus = GridEdgeWeights {
        horizontal: vec![5u16; 12 * 12],
        vertical: vec![7u16; 12 * 12],
    };
    let s3 = backend
        .solve(
            torus,
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 10,
            },
            &[NodeId(0), NodeId(11)],
            Some(&ew_torus),
        )
        .unwrap();
    assert_eq!(s3.total_weight, 5);
    assert_eq!(s3.homology_winding, Some([true, false]));

    let planar_open = Topology::PlanarGrid2D {
        width: 10,
        height: 10,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let s4 = backend
        .solve(planar_open, WeightMode::UnitWeight, &[NodeId(0)], None)
        .unwrap();
    assert_eq!(s4.total_weight, 1);
}

#[test]
fn certificate_high_weight_binary_heap_valid_and_tampered() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xC327_4198_A55A);

    let planar = Topology::PlanarGrid2D {
        width: 14,
        height: 12,
        boundary_mode: BoundaryMode::Free,
    };
    let ew_planar = GridEdgeWeights {
        horizontal: (0..(12 * 13))
            .map(|_| rng.random_range(3500..=7500u16))
            .collect(),
        vertical: (0..(11 * 14))
            .map(|_| rng.random_range(3500..=7500u16))
            .collect(),
    };
    let mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: 10_000,
    };
    let defects_planar = vec![
        NodeId(0),
        NodeId(3),
        NodeId(14 + 2),
        NodeId(28 + 1),
        NodeId(14 * 5 + 7),
        NodeId(14 * 5 + 9),
        NodeId(14 * 6 + 8),
        NodeId(14 * 10 + 11),
    ];
    let mut solver =
        WarpBlossomSolver::new(planar, mode, SolverConfig::default()).unwrap();
    let (sol, cert) = solver
        .solve_with_certificate(&defects_planar, Some(&ew_planar))
        .unwrap();
    let max_node_dual = cert.node_duals_2x.iter().copied().max().unwrap_or(0);
    assert!(max_node_dual > 4096);
    solver
        .verify_certificate(&defects_planar, Some(&ew_planar), &sol, &cert)
        .unwrap();

    let mut bad_slack_cert = cert.clone();
    let d0 = defects_planar[0].index();
    let d1 = defects_planar[1].index();
    bad_slack_cert.node_duals_2x[d0] += 2;
    bad_slack_cert.node_duals_2x[d1] -= 2;
    assert_eq!(
        solver.verify_certificate(&defects_planar, Some(&ew_planar), &sol, &bad_slack_cert),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_pair_sol = sol.clone();
    bad_pair_sol.pairs[0].weight += 1;
    bad_pair_sol.total_weight += 1;
    let mut bad_pair_cert = cert.clone();
    bad_pair_cert.primal_weight += 1;
    bad_pair_cert.dual_objective_2x += 2;
    bad_pair_sol.dual_objective_2x += 2;
    bad_pair_cert.node_duals_2x[d0] += 2;
    assert_eq!(
        solver.verify_certificate(
            &defects_planar,
            Some(&ew_planar),
            &bad_pair_sol,
            &bad_pair_cert
        ),
        Err(WarpError::CertificateInvalid)
    );

    let torus_2x2 = Topology::TorusGrid2D {
        width: 2,
        height: 2,
    };
    let ew_2x2 = GridEdgeWeights {
        horizontal: vec![6000, 9000, 8000, 5000],
        vertical: vec![7000, 6500, 8500, 5500],
    };
    let mut solver_2x2 =
        WarpBlossomSolver::new(torus_2x2, mode, SolverConfig::default()).unwrap();
    let (sol_2, cert_2) = solver_2x2
        .solve_with_certificate(&[NodeId(0), NodeId(1)], Some(&ew_2x2))
        .unwrap();
    assert_eq!(sol_2.total_weight, 6000);
    assert!(cert_2.node_duals_2x.iter().copied().max().unwrap() > 4096);
    solver_2x2
        .verify_certificate(&[NodeId(0), NodeId(1)], Some(&ew_2x2), &sol_2, &cert_2)
        .unwrap();

    let ew_2x2_tighter_wrap = GridEdgeWeights {
        horizontal: vec![6000, 5999, 8000, 5000],
        vertical: vec![7000, 6500, 8500, 5500],
    };
    assert_eq!(
        solver_2x2.verify_certificate(
            &[NodeId(0), NodeId(1)],
            Some(&ew_2x2_tighter_wrap),
            &sol_2,
            &cert_2,
        ),
        Err(WarpError::CertificateInvalid)
    );

    let open_planar = Topology::PlanarGrid2D {
        width: 10,
        height: 10,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let ew_open = GridEdgeWeights {
        horizontal: vec![5000u16; 10 * 9],
        vertical: vec![5000u16; 9 * 10],
    };
    let mut solver_open =
        WarpBlossomSolver::new(open_planar, mode, SolverConfig::default()).unwrap();
    let d_open = [NodeId(5 * 10 + 5), NodeId(5 * 10 + 6), NodeId(0)];
    let (sol_o, cert_o) = solver_open
        .solve_with_certificate(&d_open, Some(&ew_open))
        .unwrap();
    assert!(cert_o.node_duals_2x.iter().copied().max().unwrap() > 4096);
    solver_open
        .verify_certificate(&d_open, Some(&ew_open), &sol_o, &cert_o)
        .unwrap();

    let mut bad_open_cert = cert_o.clone();
    bad_open_cert.node_duals_2x[0] = 4;
    let mut bad_open_sol = sol_o.clone();
    for pair in &mut bad_open_sol.pairs {
        if pair.u == NodeId(0) && pair.v.is_none() {
            pair.weight += 1;
        }
    }
    bad_open_sol.total_weight += 1;
    bad_open_sol.dual_objective_2x += 2;
    bad_open_cert.primal_weight += 1;
    bad_open_cert.dual_objective_2x += 2;
    assert_eq!(
        solver_open.verify_certificate(&d_open, Some(&ew_open), &bad_open_sol, &bad_open_cert),
        Err(WarpError::CertificateInvalid)
    );

    let mid_planar = Topology::PlanarGrid2D {
        width: 12,
        height: 10,
        boundary_mode: BoundaryMode::Free,
    };
    let mid_mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: 2000,
    };
    let mid_ew = GridEdgeWeights {
        horizontal: vec![1500u16; 10 * 11],
        vertical: vec![1500u16; 9 * 12],
    };
    let mut mid_solver =
        WarpBlossomSolver::new(mid_planar, mid_mode, SolverConfig::default()).unwrap();
    let mid_defects = [NodeId(0), NodeId(1), NodeId(12 * 5 + 3), NodeId(12 * 5 + 4)];
    let (mid_sol, mid_cert) = mid_solver
        .solve_with_certificate(&mid_defects, Some(&mid_ew))
        .unwrap();
    let mid_max_dual = mid_cert.node_duals_2x.iter().copied().max().unwrap_or(0);
    assert!(mid_max_dual > 256 && mid_max_dual <= 4096);
    mid_solver
        .verify_certificate(&mid_defects, Some(&mid_ew), &mid_sol, &mid_cert)
        .unwrap();
    let mut bad_mid_ew = mid_ew.clone();
    bad_mid_ew.horizontal[0] = 1499;
    assert_eq!(
        mid_solver.verify_certificate(&mid_defects, Some(&bad_mid_ew), &mid_sol, &mid_cert),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn certificate_deeply_nested_blossom_lca_checks() {
    let k: usize = 80;
    let n_nodes = 2 * k + 2;
    let topo = Topology::PlanarGrid2D {
        width: n_nodes as u32,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let grid = ImplicitGrid::new(topo).unwrap();
    let z_each: u32 = 80;
    let y_each: i32 = 2;
    let w_cross: u16 = ((k as u32 * z_each) / 2 + 2) as u16;
    let w_inner_pair: u16 = 2;
    let w_sep: u16 = w_cross + 100;

    let mut horizontal = vec![w_sep; n_nodes - 1];
    horizontal[0] = w_cross;
    horizontal[1] = w_inner_pair;
    for j in 0..k {
        horizontal[2 * j + 2] = w_inner_pair;
    }
    let ew = GridEdgeWeights {
        horizontal,
        vertical: Vec::new(),
    };
    let mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: w_sep,
    };

    let defects: Vec<NodeId> = (0..n_nodes as u32).map(NodeId).collect();
    let mut pairs = Vec::with_capacity(k + 1);
    pairs.push(MatchedPair {
        u: NodeId(0),
        v: Some(NodeId(1)),
        weight: u32::from(w_cross),
        torus_crossing: [false, false],
    });
    for j in 0..k {
        pairs.push(MatchedPair {
            u: NodeId((2 * j + 2) as u32),
            v: Some(NodeId((2 * j + 3) as u32)),
            weight: u32::from(w_inner_pair),
            torus_crossing: [false, false],
        });
    }
    let total_weight: u64 = pairs.iter().map(|p| u64::from(p.weight)).sum();
    let dual_objective_2x = (total_weight as i64) * 2;
    let sol = MatchingSolution {
        total_weight,
        dual_objective_2x,
        pairs,
        homology_winding: None,
        stats: SolveStats::default(),
    };

    let mut blossom_duals = Vec::with_capacity(k);
    for j in 0..k {
        let parent = if j + 1 < k {
            BlossomId((j + 1) as u32)
        } else {
            BlossomId::NONE
        };
        let direct_member_nodes: Vec<NodeId> = if j == 0 {
            (1..=3u32).map(NodeId).collect()
        } else {
            vec![NodeId((2 * j + 2) as u32), NodeId((2 * j + 3) as u32)]
        };
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(j as u32),
            z_2x: z_each,
            parent,
            direct_member_nodes,
        });
    }
    let cert = DualCertificate {
        node_duals_2x: vec![y_each; n_nodes],
        blossom_duals,
        primal_weight: total_weight,
        dual_objective_2x,
        pair_step_witnesses: None,
    };

    assert!((k as u32 * z_each) > 4096);
    verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &cert).unwrap();

    let mut bad_laminar = cert.clone();
    bad_laminar.blossom_duals[k / 2]
        .direct_member_nodes
        .push(NodeId(1));
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &bad_laminar),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_cycle = cert.clone();
    bad_cycle.blossom_duals[k - 1].parent = BlossomId(0);
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &bad_cycle),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_lca_slack = cert.clone();
    bad_lca_slack.blossom_duals[0].z_2x += 2;
    bad_lca_slack.node_duals_2x[2] -= 2;
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &bad_lca_slack),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_ew = ew.clone();
    bad_ew.horizontal[0] = w_cross - 1;
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&bad_ew), &sol, &cert),
        Err(WarpError::CertificateInvalid)
    );

    let m: usize = 30;
    let n2 = 4 * m + 4;
    let topo2 = Topology::PlanarGrid2D {
        width: n2 as u32,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let grid2 = ImplicitGrid::new(topo2).unwrap();
    let z_branch: u32 = 10;
    let z_root: u32 = 20;
    let w_branch_cross: u16 = (2 + m * (z_branch as usize)) as u16;
    let w_root_cross: u16 = (2 + (z_root as usize) / 2) as u16;
    let w_huge: u16 = w_branch_cross + 100;

    let mut horiz2 = vec![w_huge; n2 - 1];
    for j in 0..m {
        horiz2[2 * m - 2 - 2 * j] = 2;
        horiz2[2 * m + 2 + 2 * j] = 2;
    }
    horiz2[2 * m] = w_branch_cross;
    horiz2[4 * m + 2] = w_root_cross;
    let ew2 = GridEdgeWeights {
        horizontal: horiz2,
        vertical: Vec::new(),
    };
    let mode2 = WeightMode::SmallIntegerWeight {
        max_edge_weight: w_huge,
    };

    let defects2: Vec<NodeId> = (0..n2 as u32).map(NodeId).collect();
    let mut pairs2 = Vec::with_capacity(2 * m + 2);
    for j in 0..m {
        let lu = (2 * m - 2 - 2 * j) as u32;
        pairs2.push(MatchedPair {
            u: NodeId(lu),
            v: Some(NodeId(lu + 1)),
            weight: 2,
            torus_crossing: [false, false],
        });
        let ru = (2 * m + 2 + 2 * j) as u32;
        pairs2.push(MatchedPair {
            u: NodeId(ru),
            v: Some(NodeId(ru + 1)),
            weight: 2,
            torus_crossing: [false, false],
        });
    }
    pairs2.push(MatchedPair {
        u: NodeId((2 * m) as u32),
        v: Some(NodeId((2 * m + 1) as u32)),
        weight: u32::from(w_branch_cross),
        torus_crossing: [false, false],
    });
    pairs2.push(MatchedPair {
        u: NodeId((4 * m + 2) as u32),
        v: Some(NodeId((4 * m + 3) as u32)),
        weight: u32::from(w_root_cross),
        torus_crossing: [false, false],
    });
    let total2: u64 = pairs2.iter().map(|p| u64::from(p.weight)).sum();
    let dual2 = (total2 as i64) * 2;
    let sol2 = MatchingSolution {
        total_weight: total2,
        dual_objective_2x: dual2,
        pairs: pairs2,
        homology_winding: None,
        stats: SolveStats::default(),
    };

    let root_id = BlossomId((2 * m) as u32);
    let mut blossoms2 = Vec::with_capacity(2 * m + 1);
    for j in 0..m {
        let parent = if j + 1 < m {
            BlossomId((j + 1) as u32)
        } else {
            root_id
        };
        let direct_member_nodes = if j == 0 {
            ((2 * m - 2) as u32..=(2 * m) as u32)
                .map(NodeId)
                .collect()
        } else {
            vec![
                NodeId((2 * m - 2 - 2 * j) as u32),
                NodeId((2 * m - 1 - 2 * j) as u32),
            ]
        };
        blossoms2.push(BlossomDualEntry {
            blossom_id: BlossomId(j as u32),
            z_2x: z_branch,
            parent,
            direct_member_nodes,
        });
    }
    for j in 0..m {
        let parent = if j + 1 < m {
            BlossomId((m + j + 1) as u32)
        } else {
            root_id
        };
        let direct_member_nodes = if j == 0 {
            ((2 * m + 1) as u32..=(2 * m + 3) as u32)
                .map(NodeId)
                .collect()
        } else {
            vec![
                NodeId((2 * m + 2 + 2 * j) as u32),
                NodeId((2 * m + 3 + 2 * j) as u32),
            ]
        };
        blossoms2.push(BlossomDualEntry {
            blossom_id: BlossomId((m + j) as u32),
            z_2x: z_branch,
            parent,
            direct_member_nodes,
        });
    }
    blossoms2.push(BlossomDualEntry {
        blossom_id: root_id,
        z_2x: z_root,
        parent: BlossomId::NONE,
        direct_member_nodes: vec![NodeId((4 * m + 2) as u32)],
    });
    let cert2 = DualCertificate {
        node_duals_2x: vec![2; n2],
        blossom_duals: blossoms2,
        primal_weight: total2,
        dual_objective_2x: dual2,
        pair_step_witnesses: None,
    };

    verify_primal_dual_certificate(&grid2, mode2, &defects2, Some(&ew2), &sol2, &cert2).unwrap();

    let mut bad_branch_vs_root = cert2.clone();
    bad_branch_vs_root.blossom_duals[0].z_2x += 2;
    bad_branch_vs_root.blossom_duals[2 * m].z_2x -= 2;
    assert_eq!(
        verify_primal_dual_certificate(
            &grid2,
            mode2,
            &defects2,
            Some(&ew2),
            &sol2,
            &bad_branch_vs_root
        ),
        Err(WarpError::CertificateInvalid)
    );

    let m3: usize = 200;
    let n3 = 4 * m3 + 6;
    let topo3 = Topology::PlanarGrid2D {
        width: n3 as u32,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let grid3 = ImplicitGrid::new(topo3).unwrap();
    let mut horiz3 = vec![1000u16; n3 - 1];
    for j in 0..m3 {
        horiz3[2 * m3 - 2 - 2 * j] = 2;
        horiz3[2 * m3 + 2 + 2 * j] = 2;
    }
    horiz3[2 * m3] = 8;
    horiz3[4 * m3 + 2] = 14;
    horiz3[4 * m3 + 4] = 2;
    let ew3 = GridEdgeWeights {
        horizontal: horiz3,
        vertical: Vec::new(),
    };
    let mode3 = WeightMode::SmallIntegerWeight {
        max_edge_weight: 1000,
    };
    let defects3: Vec<NodeId> = (0..n3 as u32).map(NodeId).collect();
    let mut pairs3 = Vec::with_capacity(2 * m3 + 3);
    for j in 0..m3 {
        let lu = (2 * m3 - 2 - 2 * j) as u32;
        pairs3.push(MatchedPair {
            u: NodeId(lu),
            v: Some(NodeId(lu + 1)),
            weight: 2,
            torus_crossing: [false, false],
        });
        let ru = (2 * m3 + 2 + 2 * j) as u32;
        pairs3.push(MatchedPair {
            u: NodeId(ru),
            v: Some(NodeId(ru + 1)),
            weight: 2,
            torus_crossing: [false, false],
        });
    }
    pairs3.push(MatchedPair {
        u: NodeId((2 * m3) as u32),
        v: Some(NodeId((2 * m3 + 1) as u32)),
        weight: 8,
        torus_crossing: [false, false],
    });
    pairs3.push(MatchedPair {
        u: NodeId((4 * m3 + 2) as u32),
        v: Some(NodeId((4 * m3 + 3) as u32)),
        weight: 14,
        torus_crossing: [false, false],
    });
    pairs3.push(MatchedPair {
        u: NodeId((4 * m3 + 4) as u32),
        v: Some(NodeId((4 * m3 + 5) as u32)),
        weight: 2,
        torus_crossing: [false, false],
    });
    let total3: u64 = pairs3.iter().map(|p| u64::from(p.weight)).sum();
    let dual3 = (total3 as i64) * 2;
    let sol3 = MatchingSolution {
        total_weight: total3,
        dual_objective_2x: dual3,
        pairs: pairs3,
        homology_winding: None,
        stats: SolveStats::default(),
    };

    let root1_id = BlossomId((2 * m3) as u32);
    let root2_id = BlossomId((2 * m3 + 1) as u32);
    let mut blossoms3 = Vec::with_capacity(2 * m3 + 2);
    for j in 0..m3 {
        let parent = if j + 1 < m3 {
            BlossomId((j + 1) as u32)
        } else {
            root1_id
        };
        let direct_member_nodes = if j == 0 {
            ((2 * m3 - 2) as u32..=(2 * m3) as u32)
                .map(NodeId)
                .collect()
        } else {
            vec![
                NodeId((2 * m3 - 2 - 2 * j) as u32),
                NodeId((2 * m3 - 1 - 2 * j) as u32),
            ]
        };
        blossoms3.push(BlossomDualEntry {
            blossom_id: BlossomId(j as u32),
            z_2x: if j == 0 { 6 } else { 0 },
            parent,
            direct_member_nodes,
        });
    }
    for j in 0..m3 {
        let parent = if j + 1 < m3 {
            BlossomId((m3 + j + 1) as u32)
        } else {
            root1_id
        };
        let direct_member_nodes = if j == 0 {
            ((2 * m3 + 1) as u32..=(2 * m3 + 3) as u32)
                .map(NodeId)
                .collect()
        } else {
            vec![
                NodeId((2 * m3 + 2 + 2 * j) as u32),
                NodeId((2 * m3 + 3 + 2 * j) as u32),
            ]
        };
        blossoms3.push(BlossomDualEntry {
            blossom_id: BlossomId((m3 + j) as u32),
            z_2x: if j == 0 { 6 } else { 0 },
            parent,
            direct_member_nodes,
        });
    }
    blossoms3.push(BlossomDualEntry {
        blossom_id: root1_id,
        z_2x: 20,
        parent: BlossomId::NONE,
        direct_member_nodes: vec![NodeId((4 * m3 + 2) as u32)],
    });
    blossoms3.push(BlossomDualEntry {
        blossom_id: root2_id,
        z_2x: 4,
        parent: BlossomId::NONE,
        direct_member_nodes: ((4 * m3 + 3) as u32..=(4 * m3 + 5) as u32)
            .map(NodeId)
            .collect(),
    });
    let cert3 = DualCertificate {
        node_duals_2x: vec![2; n3],
        blossom_duals: blossoms3,
        primal_weight: total3,
        dual_objective_2x: dual3,
        pair_step_witnesses: None,
    };

    verify_primal_dual_certificate(&grid3, mode3, &defects3, Some(&ew3), &sol3, &cert3).unwrap();

    let mut bad_hld_inner = cert3.clone();
    bad_hld_inner.blossom_duals[m3 / 2].z_2x += 2;
    bad_hld_inner.blossom_duals[2 * m3].z_2x -= 2;
    assert_eq!(
        verify_primal_dual_certificate(&grid3, mode3, &defects3, Some(&ew3), &sol3, &bad_hld_inner),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_hld_disjoint = cert3.clone();
    bad_hld_disjoint.blossom_duals[2 * m3 + 1].z_2x += 2;
    bad_hld_disjoint.blossom_duals[0].z_2x -= 2;
    assert_eq!(
        verify_primal_dual_certificate(
            &grid3,
            mode3,
            &defects3,
            Some(&ew3),
            &sol3,
            &bad_hld_disjoint
        ),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn radix_heap_and_event_radix_heap_fuzz_parity_and_edge_cases() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x9AD1_C501_F00D);

    let mut rheap: RadixHeap<u32> = RadixHeap::new();
    let mut ref_rheap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for round in 0..8usize {
        rheap.clear();
        ref_rheap.clear();
        let mut all_got: Vec<(u32, u32)> = Vec::new();
        let mut all_exp: Vec<(u32, u32)> = Vec::new();
        let mut cur_min = 0u32;
        for step in 0..6000u32 {
            let push_count = rng.random_range(0..=4usize);
            for j in 0..push_count {
                let delta = match rng.random_range(0..5u8) {
                    0 => 0,
                    1 => rng.random_range(0..=63u32),
                    2 => rng.random_range(0..=4095u32),
                    3 => rng.random_range(0..=1_000_000u32),
                    _ => u32::MAX - cur_min,
                };
                let key = cur_min.saturating_add(delta);
                let val = (round as u32) * 1_000_000 + step * 8 + (j as u32);
                rheap.push(key, val);
                ref_rheap.push(Reverse((key, val)));
            }
            let pop_count = rng.random_range(0..=3usize);
            for _ in 0..pop_count {
                if let Some((rk, rv)) = rheap.pop_min() {
                    let Reverse((ek, ev)) = ref_rheap.pop().unwrap();
                    assert_eq!(rk, ek);
                    cur_min = rk;
                    assert_eq!(rheap.last_key(), cur_min);
                    all_got.push((rk, rv));
                    all_exp.push((ek, ev));
                } else {
                    assert!(ref_rheap.is_empty());
                }
            }
            assert_eq!(rheap.len(), ref_rheap.len());
        }
        while let Some((rk, rv)) = rheap.pop_min() {
            let Reverse((ek, ev)) = ref_rheap.pop().unwrap();
            assert_eq!(rk, ek);
            all_got.push((rk, rv));
            all_exp.push((ek, ev));
        }
        assert!(ref_rheap.is_empty());
        all_got.sort_unstable();
        all_exp.sort_unstable();
        assert_eq!(all_got, all_exp);
    }

    let mut eheap = EventRadixHeap::new();
    let mut ref_eheap: BinaryHeap<Reverse<(u64, u8, u64)>> = BinaryHeap::new();
    for round in 0..8usize {
        eheap.clear();
        ref_eheap.clear();
        let mut all_got: Vec<(u64, bool, u64)> = Vec::new();
        let mut all_exp: Vec<(u64, bool, u64)> = Vec::new();
        let mut cur_min = 0u64;
        for step in 0..6000u64 {
            let push_count = rng.random_range(0..=6usize);
            for j in 0..push_count {
                let delta = match rng.random_range(0..6u8) {
                    0 => 0,
                    1 | 2 => rng.random_range(1..=63u64),
                    3 => rng.random_range(64..=4096u64),
                    4 => rng.random_range(0..=(1u64 << 30)),
                    _ => u64::MAX - cur_min,
                };
                let key = cur_min.saturating_add(delta);
                let payload = ((round as u64) << 32) | (step << 4) | (j as u64);
                let is_shrink = rng.random_range(0..10u8) == 0;
                if is_shrink {
                    eheap.push_shrink(key, payload);
                    ref_eheap.push(Reverse((key, 0u8, payload)));
                } else {
                    eheap.push_edge(key, payload);
                    ref_eheap.push(Reverse((key, 1u8, payload)));
                }
            }
            let pop_count = rng.random_range(0..=4usize);
            for _ in 0..pop_count {
                if let Some((ek, es, ep)) = eheap.pop_min() {
                    let Reverse((rk, rs, rp)) = ref_eheap.pop().unwrap();
                    assert_eq!(ek, rk);
                    assert_eq!(es, rs == 0);
                    cur_min = ek;
                    all_got.push((ek, es, ep));
                    all_exp.push((rk, rs == 0, rp));
                } else {
                    assert!(ref_eheap.is_empty());
                }
            }
            assert_eq!(eheap.len(), ref_eheap.len());
        }
        while let Some((ek, es, ep)) = eheap.pop_min() {
            let Reverse((rk, rs, rp)) = ref_eheap.pop().unwrap();
            assert_eq!(ek, rk);
            assert_eq!(es, rs == 0);
            all_got.push((ek, es, ep));
            all_exp.push((rk, rs == 0, rp));
        }
        assert!(ref_eheap.is_empty());
        all_got.sort_unstable();
        all_exp.sort_unstable();
        assert_eq!(all_got, all_exp);
    }
}
