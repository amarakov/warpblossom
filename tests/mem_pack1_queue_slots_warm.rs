use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use warpblossom::bucket_queue::{CircularBucketQueue, RING_CHUNK_LEN};
use warpblossom::{
    BoundaryMode, GridEdgeWeights, NodeId, SeamAxis, SeamShift, SolverConfig, Topology,
    WarpBlossomSolver, WeightMode, WindowPlacement,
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

#[test]
fn issue_56_segmented_bucket_queue_large_burst_lifo_and_bounded_tail() {
    let mut q = CircularBucketQueue::<u32>::new(16);
    assert_eq!(q.max_bucket_capacity(), 0);
    let n = 200_000usize;
    for i in 0..n {
        q.push(3, i as u32);
    }
    let cap_full = q.max_bucket_capacity();
    assert!(cap_full >= n);
    assert!(cap_full - n <= RING_CHUNK_LEN);

    let first_pop_batch = 5 * RING_CHUNK_LEN;
    for expected in (n - first_pop_batch..n).rev() {
        assert_eq!(q.pop_at(3), Some(expected as u32));
    }
    let cap_mid = q.max_bucket_capacity();
    assert!(cap_mid < cap_full);
    assert!(cap_mid - q.len() <= RING_CHUNK_LEN);

    let mut expected = n - first_pop_batch;
    while let Some(v) = q.pop_at(3) {
        expected -= 1;
        assert_eq!(v, expected as u32);
    }
    assert_eq!(expected, 0);
    assert_eq!(q.max_bucket_capacity(), 0);
}

#[test]
fn issues_54_62_63_nested_blossom_pause_gc_parity_unit_and_weighted() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5462_6300_2027);
    let configs = [
        (
            Topology::PlanarGrid2D {
                width: 48,
                height: 48,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            None,
        ),
        (
            Topology::TorusGrid2D {
                width: 40,
                height: 40,
            },
            WeightMode::UnitWeight,
            None,
        ),
        (
            Topology::TorusGrid2D {
                width: 32,
                height: 32,
            },
            WeightMode::SmallIntegerWeight {
                max_edge_weight: 25,
            },
            Some(25u16),
        ),
    ];

    for (topo, wm, max_w) in configs {
        let (w, h) = topo.dimensions();
        let n = (w * h) as usize;
        let defs = gen_defects(&mut rng, n, 0.24, true);
        let ew = max_w.map(|mw| gen_weights(&mut rng, topo, mw));

        let mut serial = WarpBlossomSolver::new(
            topo,
            wm,
            SolverConfig {
                parallel_threads: 1,
                tile_grid: None,
                ..SolverConfig::default()
            },
        )
        .expect("serial");
        let (s_sol, s_cert) = serial
            .solve_with_certificate(&defs, ew.as_ref())
            .expect("serial solve");
        serial
            .verify_certificate(&defs, ew.as_ref(), &s_sol, &s_cert)
            .expect("serial cert");

        for (threads, tiles) in [(2, Some((2, 2))), (4, Some((4, 2)))] {
            let mut par = WarpBlossomSolver::new(
                topo,
                wm,
                SolverConfig {
                    parallel_threads: threads,
                    tile_grid: tiles,
                    ..SolverConfig::default()
                },
            )
            .expect("par");
            let (p_sol, p_cert) = par
                .solve_with_certificate(&defs, ew.as_ref())
                .expect("par solve");
            assert_eq!(p_sol.total_weight, s_sol.total_weight);
            assert_eq!(p_sol.dual_objective_2x, s_sol.dual_objective_2x);
            if topo.is_torus() {
                assert_eq!(p_sol.homology_winding, s_sol.homology_winding);
            }
            par.verify_certificate(&defs, ew.as_ref(), &p_sol, &p_cert)
                .expect("par cert");
        }
    }
}

#[test]
fn issues_71_20_warm_singleton_and_window_shift_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x7120_0000_2027);
    let w = 64u32;
    let h = 64u32;
    let n = (w * h) as usize;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let defs0 = gen_defects(&mut rng, n, 0.14, true);
    let mut defs1 = defs0.clone();
    for u in (0..n).step_by(97) {
        let id = NodeId(u as u32);
        if let Some(pos) = defs1.iter().position(|&d| d == id) {
            defs1.remove(pos);
        } else {
            defs1.push(id);
        }
    }
    if (defs1.len() & 1) != 0 {
        defs1.pop();
    }

    for (threads, tiles) in [(1, None), (4, Some((2, 2)))] {
        let mut solver = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                tile_grid: tiles,
                enable_dist1_prematch: true,
                ..SolverConfig::default()
            },
        )
        .expect("solver");
        let (s0, warm0) = solver.solve_with_warm_state(&defs0, None).expect("seed");
        let (s1_fresh, c1_fresh) = solver
            .solve_with_certificate(&defs1, None)
            .expect("fresh");
        solver
            .verify_certificate(&defs1, None, &s1_fresh, &c1_fresh)
            .expect("fresh cert");

        let (s1_warm, warm1, c1_warm) = solver
            .re_solve_incremental_with_certificate(&warm0, &defs1, None)
            .expect("warm inc");
        assert_eq!(s1_warm.total_weight, s1_fresh.total_weight);
        assert_eq!(s1_warm.dual_objective_2x, s1_fresh.dual_objective_2x);
        solver
            .verify_certificate(&defs1, None, &s1_warm, &c1_warm)
            .expect("warm inc cert");

        let shift = SeamShift {
            axis: SeamAxis::VerticalX,
            old_seam_index: 16,
            new_seam_index: 20,
            dirty_margin: 3,
            dirty_nodes: vec![NodeId(0), NodeId(513)],
        };
        let (s2, warm2, c2) = solver
            .re_solve_shifted_window_with_certificate(&warm1, &shift, &defs1, None)
            .expect("warm shift");
        assert_eq!(s2.total_weight, s1_fresh.total_weight);
        solver
            .verify_certificate(&defs1, None, &s2, &c2)
            .expect("warm shift cert");

        let p_new = WindowPlacement::try_new(w, h, 8, 12).expect("placement");
        let shifted_defs: Vec<NodeId> = defs0
            .iter()
            .map(|&d| {
                let x = (d.0 % w + w - 8) % w;
                let y = (d.0 / w + h - 12) % h;
                NodeId(y * w + x)
            })
            .collect();
        let (s3, _, c3) = solver
            .re_solve_window_with_certificate(&warm2, p_new, &shifted_defs, None)
            .expect("window shift");
        assert_eq!(s3.total_weight, s0.total_weight);
        solver
            .verify_certificate(&shifted_defs, None, &s3, &c3)
            .expect("window shift cert");
    }
}
