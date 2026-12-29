use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use warpblossom::grid::ImplicitGrid;
use warpblossom::parallel_blossom::{solve_parallel_with_executor, ParallelExecutor};
use warpblossom::spin_pool::SpinPool;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, NodeId, SolverConfig, Topology, WarpBlossomSolver, WeightMode,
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
fn spin_pool_hot_dispatch_latency_and_worker_execution() {
    let pool = SpinPool::new(4);
    let main_tid = thread::current().id();
    let mut remote_hits = 0usize;
    for _ in 0..64 {
        let (a, b) = pool.join(|| thread::current().id(), || thread::current().id());
        assert_eq!(a, main_tid);
        if b != main_tid {
            remote_hits += 1;
        }
    }
    assert!(remote_hits > 0);

    let before_dispatches = pool.dispatch_count();
    let iters = 2_000u64;
    let start = Instant::now();
    let mut acc = 0u64;
    for i in 0..iters {
        let (a, b) = pool.join(move || i.wrapping_mul(3), move || i.wrapping_mul(7));
        acc = acc.wrapping_add(a ^ b);
    }
    let elapsed_ns = start.elapsed().as_nanos() as u64;
    let dispatches = pool.dispatch_count() - before_dispatches;
    assert_eq!(dispatches, iters);
    assert!(acc > 0);
    let avg_ns = elapsed_ns / iters;
    println!(
        "spin_pool_hot_dispatch_avg_ns={} dispatches={}",
        avg_ns, dispatches
    );
    assert!(
        avg_ns < 50_000,
        "spin_pool hot dispatch unexpectedly slow: {} ns/join",
        avg_ns
    );
}

#[test]
fn spin_pool_idle_park_and_wakeup() {
    let pool = SpinPool::new(2);
    let (a, b) = pool.join(|| 11usize, || 31usize);
    assert_eq!(a + b, 42);

    let deadline = Instant::now() + Duration::from_millis(50);
    while pool.parked_worker_count() < 2 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(pool.parked_worker_count(), 2);

    let (c, d) = pool.join(
        || 100usize,
        || {
            thread::sleep(Duration::from_millis(1));
            200usize
        },
    );
    assert_eq!(c + d, 300);
}

#[test]
fn spin_pool_panic_safety_caller_worker_and_both() {
    let pool = SpinPool::new(2);
    let worker_finished = AtomicUsize::new(0);

    let res_caller_panic = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(
            || -> usize {
                panic!("caller panic");
            },
            || -> usize {
                thread::sleep(Duration::from_millis(2));
                worker_finished.fetch_add(1, Ordering::SeqCst);
                7
            },
        )
    }));
    assert!(res_caller_panic.is_err());
    assert_eq!(worker_finished.load(Ordering::SeqCst), 1);

    let res_worker_panic = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(
            || -> usize { 13 },
            || -> usize {
                panic!("worker panic");
            },
        )
    }));
    assert!(res_worker_panic.is_err());

    let res_both_panic = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.join(
            || -> usize {
                panic!("caller panic 2");
            },
            || -> usize {
                thread::sleep(Duration::from_millis(1));
                panic!("worker panic 2");
            },
        )
    }));
    assert!(res_both_panic.is_err());

    for i in 0..64usize {
        let (a, b) = pool.join(|| i + 1, || i + 2);
        assert_eq!(a + b, 2 * i + 3);
    }
}

fn recursive_sum(pool: &SpinPool, limit: usize, slice: &[u64]) -> u64 {
    if slice.len() <= 32 {
        return slice.iter().copied().sum();
    }
    let mid = slice.len() / 2;
    let (l, r) = slice.split_at(mid);
    let (sl, sr) = pool.join_with_limit(
        limit,
        || recursive_sum(pool, limit, l),
        || recursive_sum(pool, limit, r),
    );
    sl + sr
}

#[test]
fn spin_pool_concurrent_callers_nested_join_and_for_each_stress() {
    let pool = SpinPool::new(4);
    let data: Vec<u64> = (1..=4096u64).collect();
    let expected: u64 = data.iter().copied().sum();

    thread::scope(|s| {
        for t in 0..6usize {
            let pool_ref = &pool;
            let data_ref = &data;
            s.spawn(move || {
                for round in 0..20usize {
                    let limit = (t + round) % 4 + 1;
                    let sum = recursive_sum(pool_ref, limit, data_ref);
                    assert_eq!(sum, expected);

                    let mut buf = vec![0u64; 1024];
                    pool_ref.for_each_mut(limit, &mut buf, 64, |base, chunk| {
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            *slot = (base + i) as u64 * 3 + (round as u64);
                        }
                    });
                    for (idx, &val) in buf.iter().enumerate() {
                        assert_eq!(val, (idx as u64) * 3 + (round as u64));
                    }

                    let atomic_sum = AtomicUsize::new(0);
                    pool_ref.for_each_index(limit, 512, 32, |lo, hi| {
                        let partial: usize = (lo..hi).sum();
                        atomic_sum.fetch_add(partial, Ordering::Relaxed);
                    });
                    assert_eq!(atomic_sum.load(Ordering::Relaxed), (0..512usize).sum());
                }
            });
        }
    });
}

#[test]
fn shared_global_arena_spinpool_vs_rayon_and_serial_exact_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5B14_A7E4_0003);
    let cases = [
        (
            Topology::TorusGrid2D {
                width: 128,
                height: 128,
            },
            WeightMode::UnitWeight,
            0.03,
            true,
            Some((4, 4)),
        ),
        (
            Topology::TorusGrid2D {
                width: 128,
                height: 128,
            },
            WeightMode::UnitWeight,
            0.42,
            true,
            Some((4, 4)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 120,
                height: 96,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            0.35,
            true,
            Some((3, 3)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 128,
                height: 128,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            0.38,
            false,
            Some((4, 2)),
        ),
        (
            Topology::TorusGrid2D {
                width: 128,
                height: 128,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 30,
            },
            0.14,
            true,
            Some((4, 4)),
        ),
        (
            Topology::PlanarGrid2D {
                width: 96,
                height: 96,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 25,
            },
            0.22,
            false,
            Some((2, 4)),
        ),
    ];

    for (topo, wm, density, req_even, tile_grid) in cases {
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
            enable_dist1_prematch: true,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut serial_solver = WarpBlossomSolver::new(topo, wm, serial_cfg).expect("serial");
        let (serial_sol, _) = serial_solver
            .solve_with_certificate(&defects, ew.as_ref())
            .expect("serial solve");

        let grid = ImplicitGrid::new(topo).expect("grid");
        let par_cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid,
            enable_dist1_prematch: true,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };

        let (spin_sol, spin_cert_opt) = solve_parallel_with_executor(
            &grid,
            wm,
            &par_cfg,
            &defects,
            ew.as_ref(),
            true,
            ParallelExecutor::SpinPool,
            None,
        )
        .expect("spin solve");
        let spin_cert = spin_cert_opt.expect("spin cert");
        serial_solver
            .verify_certificate(&defects, ew.as_ref(), &spin_sol, &spin_cert)
            .expect("verify spin cert");
        assert_eq!(spin_sol.total_weight, serial_sol.total_weight);
        assert_eq!(
            spin_sol.dual_objective_2x,
            (spin_sol.total_weight as i64) * 2
        );

        let (rayon_sol, rayon_cert_opt) = solve_parallel_with_executor(
            &grid,
            wm,
            &par_cfg,
            &defects,
            ew.as_ref(),
            true,
            ParallelExecutor::Rayon,
            None,
        )
        .expect("rayon solve");
        let rayon_cert = rayon_cert_opt.expect("rayon cert");
        serial_solver
            .verify_certificate(&defects, ew.as_ref(), &rayon_sol, &rayon_cert)
            .expect("verify rayon cert");
        assert_eq!(rayon_sol.total_weight, serial_sol.total_weight);
    }
}

#[test]
fn shared_global_arena_empty_tile_merge_preserves_paused_trees() {
    let topo = Topology::PlanarGrid2D {
        width: 32,
        height: 32,
        boundary_mode: BoundaryMode::Free,
    };
    let defects = vec![
        NodeId(4 * 32 + 5),
        NodeId(4 * 32 + 27),
        NodeId(28 * 32 + 3),
        NodeId(28 * 32 + 29),
    ];
    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut serial = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).expect("s");
    let (serial_sol, _) = serial
        .solve_with_certificate(&defects, None)
        .expect("serial");

    let par_cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((4, 4)),
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut par = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, par_cfg).expect("p");
    let (par_sol, par_cert) = par.solve_with_certificate(&defects, None).expect("par");
    par.verify_certificate(&defects, None, &par_sol, &par_cert)
        .expect("par cert");
    assert_eq!(par_sol.total_weight, serial_sol.total_weight);
}

#[test]
fn shared_global_arena_l500_and_l1000_parity_and_sanity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5000_1000_0003);
    for (l, density) in [(500u32, 0.05f64), (1000u32, 0.02f64)] {
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let defects = gen_defects(&mut rng, (l * l) as usize, density, true);
        let grid = ImplicitGrid::new(topo).expect("grid");

        let serial_cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: true,
            verify_certificate_debug: false,
            ..SolverConfig::default()
        };
        let mut serial_solver =
            WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).expect("serial");
        let t_ser = Instant::now();
        let serial_sol = serial_solver.solve(&defects, None).expect("serial solve");
        let ser_ms = t_ser.elapsed().as_secs_f64() * 1e3;

        let par_cfg = SolverConfig {
            parallel_threads: 4,
            tile_grid: None,
            enable_dist1_prematch: true,
            verify_certificate_debug: false,
            ..SolverConfig::default()
        };

        let d_before = SpinPool::global().dispatch_count();
        let t_spin = Instant::now();
        let (spin_sol, spin_cert) = solve_parallel_with_executor(
            &grid,
            WeightMode::UnitWeight,
            &par_cfg,
            &defects,
            None,
            true,
            ParallelExecutor::SpinPool,
            None,
        )
        .expect("spin solve");
        let spin_ms = t_spin.elapsed().as_secs_f64() * 1e3;
        let d_used = SpinPool::global().dispatch_count() - d_before;
        assert!(d_used > 0);
        serial_solver
            .verify_certificate(&defects, None, &spin_sol, &spin_cert.expect("cert"))
            .expect("verify cert");

        let t_rayon = Instant::now();
        let (rayon_sol, _) = solve_parallel_with_executor(
            &grid,
            WeightMode::UnitWeight,
            &par_cfg,
            &defects,
            None,
            false,
            ParallelExecutor::Rayon,
            None,
        )
        .expect("rayon solve");
        let rayon_ms = t_rayon.elapsed().as_secs_f64() * 1e3;

        assert_eq!(spin_sol.total_weight, serial_sol.total_weight);
        assert_eq!(rayon_sol.total_weight, serial_sol.total_weight);
        assert_eq!(
            spin_sol.dual_objective_2x,
            (spin_sol.total_weight as i64) * 2
        );
        println!(
            "L={} p={:.2} defects={} weight={} serial_ms={:.3} spin4_ms={:.3} rayon4_ms={:.3} dispatches={}",
            l,
            density,
            defects.len(),
            spin_sol.total_weight,
            ser_ms,
            spin_ms,
            rayon_ms,
            d_used
        );
    }
}


