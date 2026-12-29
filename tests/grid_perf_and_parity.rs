use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::grid::{ImplicitGrid, MagicDiv};
use warpblossom::parallel_blossom::choose_tile_grid;
use warpblossom::{
    BoundaryMode, DualGridMetric, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig,
    Topology, WarpBlossomSolver, WeightMode,
};

fn gen_random_defects(
    rng: &mut ChaCha8Rng,
    n: usize,
    density: f64,
    require_even: bool,
) -> Vec<NodeId> {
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

fn gen_random_weights(
    rng: &mut ChaCha8Rng,
    topology: Topology,
    max_edge_weight: u16,
) -> GridEdgeWeights {
    let (w, h) = topology.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let (n_h, n_v) = if topology.is_torus() {
        (h_usize * w_usize, h_usize * w_usize)
    } else {
        (h_usize * w_usize.saturating_sub(1), h_usize.saturating_sub(1) * w_usize)
    };
    let horizontal = (0..n_h)
        .map(|_| rng.random_range(1..=max_edge_weight))
        .collect();
    let vertical = (0..n_v)
        .map(|_| rng.random_range(1..=max_edge_weight))
        .collect();
    GridEdgeWeights {
        horizontal,
        vertical,
    }
}

fn assert_parallel_parity_and_cert(
    topology: Topology,
    weight_mode: WeightMode,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    threads: usize,
    tile_grid: Option<(u32, u32)>,
) {
    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut serial = WarpBlossomSolver::new(topology, weight_mode, serial_cfg).expect("serial");
    let (serial_sol, serial_cert) = serial
        .solve_with_certificate(defects, edge_weights)
        .expect("serial solve");
    serial
        .verify_certificate(defects, edge_weights, &serial_sol, &serial_cert)
        .expect("serial cert");

    let par_cfg = SolverConfig {
        parallel_threads: threads,
        tile_grid,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut par = WarpBlossomSolver::new(topology, weight_mode, par_cfg).expect("parallel");
    let (par_sol, par_cert) = par
        .solve_with_certificate(defects, edge_weights)
        .expect("parallel solve");
    par.verify_certificate(defects, edge_weights, &par_sol, &par_cert)
        .expect("parallel cert");

    assert_eq!(
        par_sol.total_weight, serial_sol.total_weight,
        "weight mismatch on {:?} {:?} threads={} tile_grid={:?}",
        topology, weight_mode, threads, tile_grid
    );
    assert_eq!(par_sol.dual_objective_2x, (par_sol.total_weight as i64) * 2);
}

#[test]
fn magic_div_exact_identity_all_widths_1_to_20000() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5A17_D140_C0DE);
    for d in 1..=20_000u32 {
        let md = MagicDiv::new(d);
        assert_eq!(md.divisor(), d);
        let d_u64 = u64::from(d);
        let samples = [
            0u32,
            1,
            d.saturating_sub(1),
            d,
            d.saturating_add(1),
            d.saturating_mul(2).saturating_sub(1),
            d.saturating_mul(2),
            (d_u64.saturating_mul(d_u64).min(u64::from(u32::MAX))) as u32,
            (d_u64.saturating_mul(d_u64).saturating_sub(1).min(u64::from(u32::MAX))) as u32,
            u32::MAX / 4,
            u32::MAX - 1,
            u32::MAX,
            rng.random::<u32>(),
            rng.random::<u32>(),
        ];
        for u in samples {
            let (q, r) = md.divmod(u);
            assert_eq!(q, u / d, "div mismatch u={} d={}", u, d);
            assert_eq!(r, u % d, "mod mismatch u={} d={}", u, d);
        }
    }

    for w in [500u32, 1000, 3000, 10_000] {
        let grid = ImplicitGrid::new(Topology::TorusGrid2D {
            width: w,
            height: w,
        })
        .expect("valid grid");
        let n = grid.num_nodes();
        for step in 0..256u32 {
            let u = ((u64::from(step) * 999_983) % u64::from(n)) as u32;
            let (y, x) = grid.divmod_width(u);
            assert_eq!(y, u / w);
            assert_eq!(x, u % w);
            let c = grid.coord(NodeId(u));
            assert_eq!(c.x, x);
            assert_eq!(c.y, y);
        }
    }
}

#[test]
fn choose_tile_grid_respects_seam_perimeter_bounds() {
    let cfg8 = SolverConfig {
        parallel_threads: 8,
        tile_grid: None,
        ..SolverConfig::default()
    };
    let (tx512, ty512) = choose_tile_grid(512, 512, &cfg8);
    assert!(tx512 * ty512 <= 4);

    let (tx1024, ty1024) = choose_tile_grid(1024, 1024, &cfg8);
    assert!(tx1024 * ty1024 <= 8);

    let cfg4 = SolverConfig {
        parallel_threads: 4,
        tile_grid: None,
        ..SolverConfig::default()
    };
    assert_eq!(choose_tile_grid(1024, 1024, &cfg4), (2, 2));

    let cfg_explicit = SolverConfig {
        parallel_threads: 8,
        tile_grid: Some((4, 4)),
        ..SolverConfig::default()
    };
    assert_eq!(choose_tile_grid(1024, 1024, &cfg_explicit), (4, 4));
}

#[test]
fn small_integer_weight_multitile_256_and_512_exact_parity_and_certificates() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_5120_0001);
    let max_w = 40u16;
    let wm = WeightMode::SmallIntegerWeight {
        max_edge_weight: max_w,
    };

    for (topo, density, req_even) in [
        (
            Topology::TorusGrid2D {
                width: 256,
                height: 256,
            },
            0.12,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 256,
                height: 256,
                boundary_mode: BoundaryMode::Free,
            },
            0.12,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 256,
                height: 256,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            0.12,
            false,
        ),
    ] {
        let (w, h) = topo.dimensions();
        let defects = gen_random_defects(&mut rng, (w * h) as usize, density, req_even);
        let ew = gen_random_weights(&mut rng, topo, max_w);
        assert_parallel_parity_and_cert(topo, wm, &defects, Some(&ew), 4, None);
        assert_parallel_parity_and_cert(topo, wm, &defects, Some(&ew), 8, None);
        assert_parallel_parity_and_cert(topo, wm, &defects, Some(&ew), 4, Some((4, 4)));
    }

    for (topo, density, req_even) in [
        (
            Topology::TorusGrid2D {
                width: 512,
                height: 512,
            },
            0.05,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 512,
                height: 512,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            0.05,
            false,
        ),
    ] {
        let (w, h) = topo.dimensions();
        let defects = gen_random_defects(&mut rng, (w * h) as usize, density, req_even);
        let ew = gen_random_weights(&mut rng, topo, max_w);
        assert_parallel_parity_and_cert(topo, wm, &defects, Some(&ew), 4, None);
        assert_parallel_parity_and_cert(topo, wm, &defects, Some(&ew), 8, None);
    }
}

#[test]
fn unit_weight_multitile_torus_and_open_treepause_stress_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_7070_0002);
    for (topo, density, req_even) in [
        (
            Topology::TorusGrid2D {
                width: 256,
                height: 256,
            },
            0.35,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 256,
                height: 256,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            0.35,
            false,
        ),
        (
            Topology::TorusGrid2D {
                width: 127,
                height: 131,
            },
            0.40,
            true,
        ),
    ] {
        let (w, h) = topo.dimensions();
        let defects = gen_random_defects(&mut rng, (w * h) as usize, density, req_even);
        assert_parallel_parity_and_cert(
            topo,
            WeightMode::UnitWeight,
            &defects,
            None,
            4,
            Some((4, 4)),
        );
        assert_parallel_parity_and_cert(topo, WeightMode::UnitWeight, &defects, None, 8, None);
    }
}

#[test]
fn compact_parallel_warm_start_materialize_roundtrip() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x2026_9999_0003);
    let topo = Topology::PlanarGrid2D {
        width: 96,
        height: 96,
        boundary_mode: BoundaryMode::Free,
    };
    let defects_a = gen_random_defects(&mut rng, 96 * 96, 0.30, true);
    let defects_b = gen_random_defects(&mut rng, 96 * 96, 0.30, true);
    let cfg = SolverConfig {
        parallel_threads: 4,
        tile_grid: Some((2, 2)),
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("valid solver");
    let (sol_a, warm_a) = solver
        .solve_with_warm_state(&defects_a, None)
        .expect("warm state");
    assert_eq!(sol_a.dual_objective_2x, (sol_a.total_weight as i64) * 2);

    let shift = SeamShift {
        axis: SeamAxis::VerticalX,
        old_seam_index: 48,
        new_seam_index: 52,
        dirty_margin: 4,
        dirty_nodes: Vec::new(),
    };
    let (sol_b_warm, _warm_b, cert_b) = solver
        .re_solve_shifted_window_with_certificate(&warm_a, &shift, &defects_b, None)
        .expect("re_solve_shifted_window");
    solver
        .verify_certificate(&defects_b, None, &sol_b_warm, &cert_b)
        .expect("warm cert");

    let (sol_b_cold, _) = solver
        .solve_with_certificate(&defects_b, None)
        .expect("cold solve");
    assert_eq!(sol_b_warm.total_weight, sol_b_cold.total_weight);
}
