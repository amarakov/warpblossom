use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::arena::{SolverArena, NONE_U32};
use warpblossom::grid::ImplicitGrid;
use warpblossom::serial_blossom::solve_serial;
use warpblossom::{
    verify_csr_primal_dual_certificate, BoundaryMode, CsrBatchDecoder, CsrBoundaryInput,
    CsrEdgeInput, CsrGraph, CsrSolver, CsrSolverConfig, EdgeWeightTarget, EdgeWeightUpdate,
    GridEdgeWeights, MwpmBackend, NodeId, SerialWarpBlossomBackend, SolverConfig, Topology,
    WarpBlossomSolver, WarpError, WeightMode, WindowPlacement,
};

#[allow(clippy::too_many_arguments)]
fn build_grid_csr(
    nx: u32,
    ny: u32,
    nz: u32,
    with_boundary: bool,
    single_bit_obs: bool,
    rng: &mut ChaCha8Rng,
    min_w: u32,
    max_w: u32,
) -> CsrGraph {
    let n = nx * ny * nz;
    let idx = |x: u32, y: u32, z: u32| -> u32 { (z * ny + y) * nx + x };
    let mut edges = Vec::new();
    let mut boundaries = Vec::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                let obs = |r: &mut ChaCha8Rng| -> u64 {
                    if single_bit_obs {
                        u64::from(r.random_bool(0.35))
                    } else {
                        r.random::<u64>() & 0x0F
                    }
                };
                if x + 1 < nx {
                    edges.push(CsrEdgeInput {
                        u,
                        v: idx(x + 1, y, z),
                        weight: rng.random_range(min_w..=max_w),
                        obs_mask: obs(rng),
                    });
                }
                if y + 1 < ny {
                    edges.push(CsrEdgeInput {
                        u,
                        v: idx(x, y + 1, z),
                        weight: rng.random_range(min_w..=max_w),
                        obs_mask: obs(rng),
                    });
                }
                if z + 1 < nz {
                    edges.push(CsrEdgeInput {
                        u,
                        v: idx(x, y, z + 1),
                        weight: rng.random_range(min_w..=max_w),
                        obs_mask: obs(rng),
                    });
                }
                if x + 1 < nx && y + 1 < ny && rng.random_bool(0.25) {
                    edges.push(CsrEdgeInput {
                        u,
                        v: idx(x + 1, y + 1, z),
                        weight: rng.random_range(min_w..=max_w),
                        obs_mask: obs(rng),
                    });
                }
                if with_boundary && (x == 0 || x + 1 == nx) {
                    boundaries.push(CsrBoundaryInput {
                        u,
                        weight: rng.random_range(min_w..=max_w),
                        obs_mask: obs(rng),
                    });
                }
            }
        }
    }

    CsrGraph::build(n, &edges, &boundaries).expect("valid csr graph")
}

fn sample_defects(
    rng: &mut ChaCha8Rng,
    n: u32,
    density: f64,
    require_even: bool,
) -> Vec<NodeId> {
    let mut out = Vec::new();
    for u in 0..n {
        if rng.random::<f64>() < density {
            out.push(NodeId(u));
        }
    }
    if require_even && (out.len() & 1) != 0 {
        if out.len() == (n as usize) {
            out.pop();
        } else {
            let mut pick = rng.random_range(0..n);
            while out.contains(&NodeId(pick)) {
                pick = (pick + 1) % n;
            }
            out.push(NodeId(pick));
        }
    }
    out
}

fn pack_shots(n_nodes: usize, shots: &[Vec<NodeId>]) -> (Vec<u8>, usize) {
    let stride = n_nodes.div_ceil(8).max(1);
    let mut buf = vec![0u8; shots.len() * stride];
    for (s_idx, defs) in shots.iter().enumerate() {
        let row = &mut buf[s_idx * stride..(s_idx + 1) * stride];
        for &d in defs {
            let u = d.0 as usize;
            row[u >> 3] |= 1u8 << (u & 7);
        }
    }
    (buf, stride)
}

#[test]
fn lazy_serial_arena_not_allocated_until_non_empty_serial_solve() {
    let topo = Topology::TorusGrid2D {
        width: 48,
        height: 48,
    };
    let cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).expect("solver");
    assert!(!solver.has_serial_arena());

    let sol0 = solver.solve(&[], None).expect("zero defects");
    assert_eq!(sol0.total_weight, 0);
    assert!(!solver.has_serial_arena());

    let (sol0_c, cert0) = solver
        .solve_with_certificate(&[], None)
        .expect("zero cert");
    solver
        .verify_certificate(&[], None, &sol0_c, &cert0)
        .expect("verify zero");
    assert!(!solver.has_serial_arena());

    let (_, warm0) = solver
        .solve_with_warm_state(&[], None)
        .expect("zero warm");
    assert!(!solver.has_serial_arena());

    let defects = vec![NodeId(0), NodeId(7), NodeId(48 * 5 + 3), NodeId(48 * 5 + 11)];
    let (sol_warm, _, cert_warm) = solver
        .re_solve_incremental_with_certificate(&warm0, &defects, None)
        .expect("warm incremental");
    assert!(!solver.has_serial_arena());

    let placement = WindowPlacement::from_origin(48, 48, 2, 3);
    let (sol_win, _) = solver
        .re_solve_window(&warm0, placement, &defects, None)
        .expect("warm window");
    assert_eq!(sol_win.total_weight, sol_warm.total_weight);
    assert!(!solver.has_serial_arena());

    solver
        .verify_certificate(&defects, None, &sol_warm, &cert_warm)
        .expect("verify warm cert");
    assert!(!solver.has_serial_arena());

    let (sol_serial, cert_serial) = solver
        .solve_with_certificate(&defects, None)
        .expect("serial solve");
    assert!(solver.has_serial_arena());
    assert_eq!(sol_serial.total_weight, sol_warm.total_weight);
    solver
        .verify_certificate(&defects, None, &sol_serial, &cert_serial)
        .expect("verify serial cert");

    let mut backend = SerialWarpBlossomBackend::new(cfg);
    let b0 = backend
        .solve(topo, WeightMode::UnitWeight, &[], None)
        .expect("backend zero");
    assert_eq!(b0.total_weight, 0);
    let b1 = backend
        .solve(topo, WeightMode::UnitWeight, &defects, None)
        .expect("backend non-empty");
    assert_eq!(b1.total_weight, sol_serial.total_weight);
}

#[test]
fn certificate_verifier_zero_blossom_nested_blossom_and_tamper_rejection() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xC371_F1CA_0001);

    let cases = [
        (
            Topology::TorusGrid2D {
                width: 32,
                height: 32,
            },
            WeightMode::UnitWeight,
            0.05,
            true,
        ),
        (
            Topology::TorusGrid2D {
                width: 48,
                height: 48,
            },
            WeightMode::UnitWeight,
            0.44,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 40,
                height: 36,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 20 },
            0.35,
            true,
        ),
        (
            Topology::PlanarGrid2D {
                width: 40,
                height: 40,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::SmallIntegerWeight { max_edge_weight: 30 },
            0.40,
            false,
        ),
    ];

    let mut saw_zero_blossom = false;
    let mut saw_nested_blossom = false;

    for (topo, wm, density, require_even) in cases {
        let (w, h) = topo.dimensions();
        let n = w * h;
        let defs = sample_defects(&mut rng, n, density, require_even);
        let ew = match wm {
            WeightMode::UnitWeight => None,
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                let (nh, nv) = if topo.is_torus() {
                    ((w * h) as usize, (w * h) as usize)
                } else {
                    ((h * (w - 1)) as usize, ((h - 1) * w) as usize)
                };
                Some(GridEdgeWeights {
                    horizontal: (0..nh)
                        .map(|_| rng.random_range(1..=max_edge_weight))
                        .collect(),
                    vertical: (0..nv)
                        .map(|_| rng.random_range(1..=max_edge_weight))
                        .collect(),
                })
            }
        };
        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, wm, cfg).expect("solver");
        let (sol, cert) = solver
            .solve_with_certificate(&defs, ew.as_ref())
            .expect("solve cert");
        solver
            .verify_certificate(&defs, ew.as_ref(), &sol, &cert)
            .expect("valid cert");

        if cert.blossom_duals.is_empty() {
            saw_zero_blossom = true;
        }
        if cert.blossom_duals.iter().any(|b| !b.parent.is_none()) {
            saw_nested_blossom = true;
        }

        if let Some(&first_d) = defs.first() {
            let mut bad_dual = cert.clone();
            bad_dual.node_duals_2x[first_d.0 as usize] += 2;
            assert_eq!(
                solver.verify_certificate(&defs, ew.as_ref(), &sol, &bad_dual),
                Err(WarpError::CertificateInvalid)
            );
        }
        if let Some(non_def) = (0..n).find(|&u| !defs.contains(&NodeId(u))) {
            let mut bad_nondef = cert.clone();
            bad_nondef.node_duals_2x[non_def as usize] = 1;
            assert_eq!(
                solver.verify_certificate(&defs, ew.as_ref(), &sol, &bad_nondef),
                Err(WarpError::CertificateInvalid)
            );
        }
        if !cert.blossom_duals.is_empty() {
            let mut bad_blossom = cert.clone();
            bad_blossom.blossom_duals[0].z_2x += 2;
            bad_blossom.dual_objective_2x += 2;
            let mut bad_sol = sol.clone();
            bad_sol.dual_objective_2x += 2;
            assert_eq!(
                solver.verify_certificate(&defs, ew.as_ref(), &bad_sol, &bad_blossom),
                Err(WarpError::CertificateInvalid)
            );
        }
    }

    assert!(saw_zero_blossom || saw_nested_blossom);
    assert!(saw_nested_blossom);
}

#[test]
fn serial_arena_reserve_regions_prevents_2x_doubling_and_lca_wraparound_safe() {
    let w = 224u32;
    let h = 224u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let grid = ImplicitGrid::new(topo).expect("grid");
    let mut rng = ChaCha8Rng::seed_from_u64(0x5E71_A121);
    let defs = sample_defects(&mut rng, w * h, 0.36, true);
    let n_def = defs.len();
    assert!(n_def > 16_500);

    let cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: false,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut arena = SolverArena::new((w * h) as usize, cfg.bucket_queue_radix);
    let (sol, cert_opt) = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg,
        &mut arena,
        &defs,
        None,
        true,
    )
    .expect("serial solve");
    let cert = cert_opt.expect("cert");
    warpblossom::certificate::verify_primal_dual_certificate(
        &grid,
        WeightMode::UnitWeight,
        &defs,
        None,
        &sol,
        &cert,
    )
    .expect("valid cert");

    let expected_min_cap = n_def + n_def / 8;
    assert!(arena.state.capacity() >= expected_min_cap);
    assert!(arena.blossom_span.capacity() >= expected_min_cap);
    assert!(arena.lca_stamp.capacity() >= expected_min_cap);
    assert!(
        arena.state.capacity() < n_def * 2,
        "unexpected 2x doubling: state.cap={} n_def={}",
        arena.state.capacity(),
        n_def
    );

    let cfg_pre = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: true,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut arena_pre = SolverArena::new((w * h) as usize, cfg_pre.bucket_queue_radix);
    let (sol_pre, _) = solve_serial(
        &grid,
        WeightMode::UnitWeight,
        &cfg_pre,
        &mut arena_pre,
        &defs,
        None,
        false,
    )
    .expect("serial pre solve");
    assert_eq!(sol_pre.total_weight, sol.total_weight);
    assert!(arena_pre.state.capacity() >= expected_min_cap);
    assert!(arena_pre.state.capacity() < n_def * 2);

    let mut par_solver = WarpBlossomSolver::new(
        topo,
        WeightMode::UnitWeight,
        SolverConfig {
            parallel_threads: 2,
            tile_grid: Some((2, 2)),
            enable_dist1_prematch: false,
            verify_certificate_debug: true,
            ..SolverConfig::default()
        },
    )
    .expect("par solver");
    let par_sol = par_solver.solve(&defs, None).expect("par solve");
    assert_eq!(sol.total_weight, par_sol.total_weight);

    let mut wrap_arena = SolverArena::new(16, 64);
    wrap_arena.reserve_regions(8);
    assert!(wrap_arena.state.capacity() >= 8);
    assert!(wrap_arena.blossom_span.capacity() >= 8);
    for i in 0..4u32 {
        wrap_arena.push_region(i, 0, 0, i, NONE_U32);
    }
    wrap_arena.lca_stamp.fill(u32::MAX - 1);
    wrap_arena.lca_epoch = u32::MAX - 2;
    assert_eq!(wrap_arena.next_lca_epoch_pair(), (u32::MAX - 1, u32::MAX));
    assert_eq!(wrap_arena.next_lca_epoch_pair(), (1, 2));
    assert!(wrap_arena.lca_stamp.iter().all(|&x| x == 0));
    wrap_arena.lca_epoch = u32::MAX - 1;
    wrap_arena.lca_stamp.fill(7);
    assert_eq!(wrap_arena.next_lca_epoch_pair(), (1, 2));
    assert!(wrap_arena.lca_stamp.iter().all(|&x| x == 0));
}

#[test]
fn csr_region_cold_prereserve_and_high_churn_compaction_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xC570_3501);
    let mut bip_edges = Vec::new();
    let nx = 50u32;
    let ny = 50u32;
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            if x + 1 < nx {
                bip_edges.push(CsrEdgeInput {
                    u,
                    v: u + 1,
                    weight: 2,
                    obs_mask: u64::from(x & 1),
                });
            }
            if y + 1 < ny {
                bip_edges.push(CsrEdgeInput {
                    u,
                    v: u + nx,
                    weight: 2,
                    obs_mask: u64::from(y & 1),
                });
            }
        }
    }
    let bip_graph = CsrGraph::build(nx * ny, &bip_edges, &[]).expect("bip graph");
    let mut bip_defs = Vec::new();
    for y in (0..ny).step_by(2) {
        for x in (0..nx - 1).step_by(3) {
            bip_defs.push(NodeId(y * nx + x));
            bip_defs.push(NodeId(y * nx + x + 1));
        }
    }
    let n_def = bip_defs.len();
    assert!(n_def > 500);

    let mut solver_pre = CsrSolver::new(bip_graph.clone(), CsrSolverConfig::default());
    let (sol_pre, cert_pre) = solver_pre
        .solve_with_certificate(&bip_defs)
        .expect("bip csr pre solve");
    verify_csr_primal_dual_certificate(&bip_graph, &bip_defs, &sol_pre, &cert_pre).expect("cert");

    let expected_cap = n_def + n_def / 8;
    assert_eq!(sol_pre.stats.blossoms_created, 0);
    assert_eq!(solver_pre.arena_region_capacity(), expected_cap);
    assert_eq!(solver_pre.arena_regions_cold_capacity(), expected_cap);

    let huge_graph = build_grid_csr(110, 110, 4, true, true, &mut rng, 1, 8);
    let huge_defs = sample_defects(&mut rng, huge_graph.num_nodes(), 0.38, false);
    let huge_n_def = huge_defs.len();
    assert!(huge_n_def > 16_500);
    let mut solver_nopre = CsrSolver::new(
        huge_graph.clone(),
        CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: false,
        },
    );
    let (huge_w, _huge_obs) = solver_nopre
        .solve_weight_and_obs(&huge_defs)
        .expect("huge csr solve");
    assert!(huge_w > 0);
    let huge_expected_cap = huge_n_def + huge_n_def / 8;
    assert!(solver_nopre.arena_region_capacity() >= huge_expected_cap);
    assert!(
        solver_nopre.arena_regions_cold_capacity() < huge_n_def * 2,
        "unexpected 2x doubling on huge csr: cold_cap={} n_def={}",
        solver_nopre.arena_regions_cold_capacity(),
        huge_n_def
    );

    let graph = build_grid_csr(8, 8, 2, false, false, &mut rng, 2, 10);
    let defs = sample_defects(&mut rng, graph.num_nodes(), 0.55, true);
    let mut warm_solver = CsrSolver::new(
        graph.clone(),
        CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: true,
        },
    );
    warm_solver.solve(&defs).expect("init solve");

    for round in 0..24usize {
        let mut updates = Vec::new();
        for _ in 0..6 {
            let eid = rng.random_range(0..graph.num_edges());
            let new_w = if round % 2 == 0 {
                rng.random_range(1..=4)
            } else {
                rng.random_range(6..=20)
            };
            updates.push(EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(eid),
                new_weight: new_w,
            });
        }
        let (warm_sol, _wstats, cert) = warm_solver
            .reweight_and_repair_with_certificate(&defs, &updates)
            .expect("warm repair");
        verify_csr_primal_dual_certificate(warm_solver.graph(), &defs, &warm_sol, &cert)
            .expect("warm cert");

        let mut fresh = CsrSolver::new(warm_solver.graph().clone(), CsrSolverConfig::default());
        let fresh_sol = fresh.solve(&defs).expect("fresh solve");
        assert_eq!(warm_sol.total_weight, fresh_sol.total_weight);
        assert_eq!(warm_sol.dual_objective_2x, fresh_sol.dual_objective_2x);
    }
}

#[test]
fn csr_prematch_pass2_nodes_hot_parallel_edges_and_dirty_rows_exact_parity() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 4,
            obs_mask: 0b01,
        },
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 6,
            obs_mask: 0b10,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 2,
            obs_mask: 0b01,
        },
        CsrEdgeInput {
            u: 3,
            v: 4,
            weight: 2,
            obs_mask: 0b10,
        },
        CsrEdgeInput {
            u: 4,
            v: 5,
            weight: 2,
            obs_mask: 0b01,
        },
        CsrEdgeInput {
            u: 5,
            v: 2,
            weight: 2,
            obs_mask: 0b00,
        },
        CsrEdgeInput {
            u: 6,
            v: 7,
            weight: 10,
            obs_mask: 0b01,
        },
        CsrEdgeInput {
            u: 7,
            v: 8,
            weight: 2,
            obs_mask: 0b10,
        },
    ];
    let boundaries = vec![
        CsrBoundaryInput {
            u: 9,
            weight: 3,
            obs_mask: 0b11,
        },
        CsrBoundaryInput {
            u: 6,
            weight: 8,
            obs_mask: 0b01,
        },
    ];
    let g = CsrGraph::build(10, &edges, &boundaries).expect("graph");
    let defs = vec![
        NodeId(0),
        NodeId(1),
        NodeId(2),
        NodeId(3),
        NodeId(4),
        NodeId(5),
        NodeId(6),
        NodeId(7),
        NodeId(8),
        NodeId(9),
    ];

    let mut s_pre = CsrSolver::new(
        g.clone(),
        CsrSolverConfig {
            enable_min_edge_prematch: true,
            verify_certificate_debug: true,
        },
    );
    let mut s_nopre = CsrSolver::new(
        g.clone(),
        CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: true,
        },
    );
    let (sol_pre, cert_pre) = s_pre.solve_with_certificate(&defs).expect("pre");
    let (sol_nopre, cert_nopre) = s_nopre.solve_with_certificate(&defs).expect("nopre");
    assert_eq!(sol_pre.total_weight, sol_nopre.total_weight);
    assert!(sol_pre.stats.prematched_pairs >= 3);
    assert_eq!(sol_pre.stats.prematched_boundary, 1);
    verify_csr_primal_dual_certificate(&g, &defs, &sol_pre, &cert_pre).expect("cert pre");
    verify_csr_primal_dual_certificate(&g, &defs, &sol_nopre, &cert_nopre).expect("cert nopre");

    let dirty_updates = [
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(0),
            new_weight: 9,
        },
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(3),
            new_weight: 7,
        },
    ];
    s_pre
        .apply_scoped_weight_updates(&dirty_updates)
        .expect("dirty pre");
    s_nopre
        .apply_scoped_weight_updates(&dirty_updates)
        .expect("dirty nopre");
    assert!(s_pre.graph().dirty_row_count() > 0);
    let (sol_dirty_pre, cert_dirty_pre) =
        s_pre.solve_with_certificate(&defs).expect("dirty pre solve");
    let (sol_dirty_nopre, _) = s_nopre
        .solve_with_certificate(&defs)
        .expect("dirty nopre solve");
    assert_eq!(sol_dirty_pre.total_weight, sol_dirty_nopre.total_weight);
    verify_csr_primal_dual_certificate(s_pre.graph(), &defs, &sol_dirty_pre, &cert_dirty_pre)
        .expect("dirty cert");

    let mut rng = ChaCha8Rng::seed_from_u64(0xB3E0_3030);
    for case in 0..80usize {
        let with_bnd = case % 3 != 0;
        let gr = build_grid_csr(5, 5, 2, with_bnd, case % 2 == 0, &mut rng, 1, 15);
        let d = sample_defects(&mut rng, gr.num_nodes(), 0.45, !with_bnd);
        let mut sp = CsrSolver::new(
            gr.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: true,
                verify_certificate_debug: true,
            },
        );
        let mut sn = CsrSolver::new(
            gr.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: false,
                verify_certificate_debug: true,
            },
        );
        let (rp, cp) = sp.solve_with_certificate(&d).expect("rp");
        let (rn, _) = sn.solve_with_certificate(&d).expect("rn");
        assert_eq!(rp.total_weight, rn.total_weight);
        verify_csr_primal_dual_certificate(&gr, &d, &rp, &cp).expect("cp");
    }
}

#[test]
fn csr_batch_dynamic_microbatch_and_reusable_batch_decoder_parity_and_recovery() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xBA7C_0026);
    let graph = build_grid_csr(6, 6, 2, true, false, &mut rng, 1, 14);
    let n = graph.num_nodes();

    let mut shots = Vec::with_capacity(140);
    for i in 0..140usize {
        let defs = if i % 5 == 0 {
            Vec::new()
        } else if i % 5 == 1 {
            sample_defects(&mut rng, n, 0.55, false)
        } else {
            sample_defects(&mut rng, n, 0.25, false)
        };
        shots.push(defs);
    }

    let mut ref_solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
    let (packed_all, stride) = pack_shots(n as usize, &shots);
    let mut expected = Vec::with_capacity(shots.len());
    for s_idx in 0..shots.len() {
        let slice = &packed_all[s_idx * stride..(s_idx + 1) * stride];
        let ans = ref_solver
            .solve_weight_and_obs_bitpacked(slice)
            .expect("ref shot");
        expected.push(ans);
    }

    for &count in &[0usize, 1, 2, 3, 7, 16, 33, 64, 140] {
        let sub_packed = &packed_all[..count * stride];
        let sub_exp = &expected[..count];
        for &threads in &[0usize, 1, 2, 4, 8, 64] {
            let got = graph
                .decode_batch_bitpacked(sub_packed, stride, threads)
                .expect("graph batch decode");
            assert_eq!(got, sub_exp);
        }
    }

    let mut dec1 = CsrBatchDecoder::new(graph.clone(), 1).expect("dec1");
    assert_eq!(dec1.graph().num_nodes(), n);
    assert_eq!(dec1.num_threads(), 1);
    assert!(!dec1.has_thread_pool());
    assert_eq!(dec1.allocated_worker_arenas(), 0);
    assert_eq!(dec1.decode_batch_bitpacked(&[], stride).expect("empty"), vec![]);
    assert_eq!(dec1.allocated_worker_arenas(), 0);
    let out1 = dec1
        .decode_batch_bitpacked(&packed_all, stride)
        .expect("dec1 batch");
    assert_eq!(out1, expected);
    assert_eq!(dec1.allocated_worker_arenas(), 1);
    let out1_again = dec1
        .decode_batch_bitpacked(&packed_all[..10 * stride], stride)
        .expect("dec1 reuse");
    assert_eq!(out1_again, expected[..10]);
    assert_eq!(dec1.allocated_worker_arenas(), 1);

    let custom_threads = if rayon::current_num_threads() == 3 { 2 } else { 3 };
    let mut dec_par = CsrBatchDecoder::new(graph.clone(), custom_threads).expect("dec_par");
    assert_eq!(dec_par.num_threads(), custom_threads);
    assert!(dec_par.has_thread_pool());
    assert_eq!(dec_par.allocated_worker_arenas(), 0);

    let single = dec_par
        .decode_batch_bitpacked(&packed_all[..stride], stride)
        .expect("single shot");
    assert_eq!(single, expected[..1]);
    assert_eq!(dec_par.allocated_worker_arenas(), 1);

    let par_a = dec_par
        .decode_batch_bitpacked(&packed_all, stride)
        .expect("par batch a");
    assert_eq!(par_a, expected);
    let alloc_after_a = dec_par.allocated_worker_arenas();
    assert!(alloc_after_a >= 1 && alloc_after_a <= custom_threads);

    let par_b = dec_par
        .decode_batch_bitpacked(&packed_all, stride)
        .expect("par batch b");
    assert_eq!(par_b, expected);
    assert!(dec_par.allocated_worker_arenas() <= custom_threads);

    let mut dec_auto = CsrBatchDecoder::new(graph.clone(), 0).expect("dec_auto");
    assert!(!dec_auto.has_thread_pool());
    let auto_out = dec_auto
        .decode_batch_bitpacked(&packed_all, stride)
        .expect("auto batch");
    assert_eq!(auto_out, expected);

    assert_eq!(
        dec_par.decode_batch_bitpacked(&[0u8], 0),
        Err(WarpError::InvalidDimensions)
    );
    assert_eq!(
        dec_par.decode_batch_bitpacked(&packed_all[..stride + 1], stride),
        Err(WarpError::InvalidDimensions)
    );

    let bndless = build_grid_csr(4, 4, 1, false, true, &mut rng, 1, 8);
    let bn = bndless.num_nodes() as usize;
    let b_stride = bn.div_ceil(8);
    let mut bad_batch = vec![0u8; 40 * b_stride];
    bad_batch[17 * b_stride] = 1u8;
    let mut dec_err = CsrBatchDecoder::new(bndless.clone(), custom_threads).expect("dec_err");
    assert_eq!(
        dec_err.decode_batch_bitpacked(&bad_batch, b_stride),
        Err(WarpError::OddDefectCount)
    );
    assert_eq!(
        bndless.decode_batch_bitpacked(&bad_batch, b_stride, custom_threads),
        Err(WarpError::OddDefectCount)
    );

    let valid_shots = vec![vec![NodeId(0), NodeId(3)], vec![NodeId(1), NodeId(15)], vec![]];
    let (valid_packed, valid_stride) = pack_shots(bn, &valid_shots);
    let mut ref_b = CsrSolver::new(bndless.clone(), CsrSolverConfig::default());
    let exp_b: Vec<(u64, u64)> = valid_shots
        .iter()
        .map(|d| ref_b.solve_weight_and_obs(d).expect("ref_b"))
        .collect();
    let recovered = dec_err
        .decode_batch_bitpacked(&valid_packed, valid_stride)
        .expect("recovery after error");
    assert_eq!(recovered, exp_b);

    let mut oob_graph_edges = Vec::new();
    for u in 0..5u32 {
        oob_graph_edges.push(CsrEdgeInput {
            u,
            v: u + 1,
            weight: 2,
            obs_mask: 0,
        });
    }
    let oob_graph = CsrGraph::build(
        6,
        &oob_graph_edges,
        &[CsrBoundaryInput {
            u: 0,
            weight: 2,
            obs_mask: 0,
        }],
    )
    .expect("oob graph");
    let mut oob_batch = vec![0u8; 20];
    oob_batch[12] = 1u8 << 6;
    assert_eq!(
        oob_graph.decode_batch_bitpacked(&oob_batch, 1, 2),
        Err(WarpError::OutOfBoundsNode)
    );
}

#[test]
fn csr_batch_deterministic_smallest_shot_idx_error_reporting() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xE440_0007);
    let graph = build_grid_csr(9, 9, 1, false, true, &mut rng, 1, 10);
    let n = graph.num_nodes() as usize;
    assert_eq!(n, 81);
    let stride = n.div_ceil(8);
    assert_eq!(stride, 11);

    let num_shots = 32usize;
    let mut batch = vec![0u8; num_shots * stride];
    for s_idx in 0..7usize {
        let defs = sample_defects(&mut rng, n as u32, 0.50, true);
        let row = &mut batch[s_idx * stride..(s_idx + 1) * stride];
        for d in defs {
            let u = d.0 as usize;
            row[u >> 3] |= 1u8 << (u & 7);
        }
    }
    batch[7 * stride] = 1u8;
    for s_idx in 8..16usize {
        batch[s_idx * stride + (n >> 3)] = 1u8 << (n & 7);
    }

    let serial_err = graph.decode_batch_bitpacked(&batch, stride, 1);
    assert_eq!(serial_err, Err(WarpError::OddDefectCount));

    for &threads in &[2usize, 4, 8] {
        let mut decoder = CsrBatchDecoder::new(graph.clone(), threads).expect("decoder");
        for _ in 0..16 {
            assert_eq!(
                graph.decode_batch_bitpacked(&batch, stride, threads),
                Err(WarpError::OddDefectCount)
            );
            assert_eq!(
                decoder.decode_batch_bitpacked(&batch, stride),
                Err(WarpError::OddDefectCount)
            );
        }
    }
}

#[test]
fn csr_batch_decoder_and_arena_trim_memory_after_burst_shot() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB057_0004);
    let nx = 160u32;
    let ny = 160u32;
    let n = (nx * ny) as usize;
    let mut edges = Vec::new();
    let mut boundaries = Vec::new();
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            if x + 1 < nx {
                edges.push(CsrEdgeInput {
                    u,
                    v: u + 1,
                    weight: 2,
                    obs_mask: u64::from(x & 1),
                });
            }
            if y + 1 < ny {
                edges.push(CsrEdgeInput {
                    u,
                    v: u + nx,
                    weight: 2,
                    obs_mask: u64::from(y & 1),
                });
            }
            if x == 0 || x + 1 == nx {
                boundaries.push(CsrBoundaryInput {
                    u,
                    weight: 2,
                    obs_mask: 0,
                });
            }
        }
    }
    let graph = CsrGraph::build(n as u32, &edges, &boundaries).expect("graph");

    let mut burst_defs = Vec::new();
    for y in (0..ny).step_by(2) {
        for x in 0..nx {
            if rng.random_bool(0.95) {
                burst_defs.push(NodeId(y * nx + x));
            }
        }
    }
    for y in (1..ny).step_by(2) {
        for x in (0..nx).step_by(2) {
            burst_defs.push(NodeId(y * nx + x));
        }
    }
    assert!(burst_defs.len() >= 18_000);
    let small_defs = vec![NodeId(0), NodeId(1), NodeId(10), NodeId(11)];

    let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
    let (w_burst, _) = solver.solve_weight_and_obs(&burst_defs).expect("burst");
    assert!(w_burst > 0);
    assert!(solver.arena_region_capacity() >= 20_000);
    assert!(solver.arena_regions_cold_capacity() >= 20_000);

    let (w_small1, _) = solver.solve_weight_and_obs(&small_defs).expect("small1");
    assert!(w_small1 > 0);
    assert!(solver.arena_region_capacity() >= 20_000);

    let (w_small2, _) = solver.solve_weight_and_obs(&small_defs).expect("small2");
    assert_eq!(w_small2, w_small1);
    assert!(
        solver.arena_region_capacity() <= 8_192,
        "expected hysteresis shrink, got cap={}",
        solver.arena_region_capacity()
    );
    assert!(
        solver.arena_regions_cold_capacity() <= 8_192,
        "expected hysteresis cold shrink, got cap={}",
        solver.arena_regions_cold_capacity()
    );

    let (burst_packed, stride) = pack_shots(n, std::slice::from_ref(&burst_defs));
    let (small_packed, _) = pack_shots(n, std::slice::from_ref(&small_defs));
    let mut decoder = CsrBatchDecoder::new(graph, 1).expect("dec");
    let r_burst = decoder
        .decode_batch_bitpacked(&burst_packed, stride)
        .expect("dec burst");
    assert_eq!(r_burst.len(), 1);
    let (hot_b, cold_b, scr_b) = decoder.max_worker_capacities();
    assert!(hot_b >= 20_000);
    assert!(cold_b >= 20_000);
    assert!(scr_b >= 18_000);

    let r_s1 = decoder
        .decode_batch_bitpacked(&small_packed, stride)
        .expect("dec s1");
    let (_, _, scr_s1) = decoder.max_worker_capacities();
    assert!(
        scr_s1 <= 8_192,
        "expected scratch trim after burst, got {}",
        scr_s1
    );

    let r_s2 = decoder
        .decode_batch_bitpacked(&small_packed, stride)
        .expect("dec s2");
    assert_eq!(r_s2, r_s1);
    let (hot_s2, cold_s2, scr_s2) = decoder.max_worker_capacities();
    assert!(
        hot_s2 <= 8_192,
        "expected regions_hot hysteresis trim, got {}",
        hot_s2
    );
    assert!(
        cold_s2 <= 8_192,
        "expected regions_cold hysteresis trim, got {}",
        cold_s2
    );
    assert!(scr_s2 <= 8_192);
}
