use fusion_blossom::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
use fusion_blossom::dual_module_serial::DualModuleSerial;
use fusion_blossom::primal_module::PrimalModuleImpl;
use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;
use fusion_blossom::util::{SolverInitializer, SyndromePattern, VertexIndex};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;
use warpblossom::{
    verify_csr_primal_dual_certificate, CsrBoundaryInput, CsrDualCertificate, CsrEdgeInput,
    CsrGraph, CsrMatchedEdge, CsrMatchedPair, CsrMatchingSolution, CsrSolveStats, CsrSolver,
    CsrSolverConfig, EdgeWeightTarget, EdgeWeightUpdate, EventRadixHeap, NodeId, RadixHeap,
    WarpError, MAX_CSR_WEIGHT,
};

fn fusion_csr_oracle(
    num_nodes: u32,
    edges: &[CsrEdgeInput],
    boundaries: &[CsrBoundaryInput],
    defects: &[NodeId],
) -> u64 {
    if defects.is_empty() {
        return 0;
    }
    let mut weighted_edges: Vec<(VertexIndex, VertexIndex, i32)> =
        Vec::with_capacity(edges.len() + boundaries.len());
    for e in edges {
        weighted_edges.push((e.u as VertexIndex, e.v as VertexIndex, (e.weight as i32) * 2));
    }
    let (vertex_num, virtual_vertices) = if boundaries.is_empty() {
        (num_nodes as VertexIndex, Vec::new())
    } else {
        let b_vid = num_nodes as VertexIndex;
        for b in boundaries {
            weighted_edges.push((b.u as VertexIndex, b_vid, (b.weight as i32) * 2));
        }
        ((num_nodes + 1) as VertexIndex, vec![b_vid])
    };
    let labeled_defects: Vec<VertexIndex> = defects.iter().map(|d| d.0 as VertexIndex).collect();
    let initializer = SolverInitializer {
        vertex_num,
        weighted_edges,
        virtual_vertices,
    };
    let mut dual_module = DualModuleSerial::new_empty(&initializer);
    let mut primal_module = PrimalModuleSerialPtr::new_empty(&initializer);
    let interface_ptr = DualModuleInterfacePtr::new_empty();
    let syndrome = SyndromePattern::new_vertices(labeled_defects);
    primal_module.solve(&interface_ptr, &syndrome, &mut dual_module);
    let dual_sum = interface_ptr.sum_dual_variables();
    assert!(dual_sum >= 0 && dual_sum % 2 == 0);
    (dual_sum / 2) as u64
}

fn build_3d_spacetime_graph(
    rng: &mut ChaCha8Rng,
    nx: u32,
    ny: u32,
    nt: u32,
    min_w: u32,
    max_w: u32,
    with_boundary: bool,
) -> (u32, Vec<CsrEdgeInput>, Vec<CsrBoundaryInput>) {
    let n = nx * ny * nt;
    let idx = |x: u32, y: u32, t: u32| -> u32 { (t * ny + y) * nx + x };
    let mut edges = Vec::new();
    let mut boundaries = Vec::new();
    let mut seen: HashSet<(u32, u32)> = HashSet::new();

    let mut add_e = |u: u32, v: u32, rng: &mut ChaCha8Rng| {
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        if a != b && seen.insert((a, b)) {
            let w = rng.random_range(min_w..=max_w);
            let obs = if rng.random_bool(0.15) {
                1u64 << rng.random_range(0..4)
            } else {
                0
            };
            edges.push(CsrEdgeInput {
                u: a,
                v: b,
                weight: w,
                obs_mask: obs,
            });
        }
    };

    for t in 0..nt {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, t);
                if x + 1 < nx {
                    add_e(u, idx(x + 1, y, t), rng);
                }
                if y + 1 < ny {
                    add_e(u, idx(x, y + 1, t), rng);
                }
                if t + 1 < nt {
                    add_e(u, idx(x, y, t + 1), rng);
                    if x + 1 < nx {
                        add_e(u, idx(x + 1, y, t + 1), rng);
                    }
                    if y + 1 < ny {
                        add_e(u, idx(x, y + 1, t + 1), rng);
                    }
                    if x + 1 < nx && y + 1 < ny {
                        add_e(u, idx(x + 1, y + 1, t + 1), rng);
                    }
                }
                if with_boundary && (x == 0 || x + 1 == nx || y == 0 || y + 1 == ny) {
                    let bw = rng.random_range(min_w..=max_w);
                    let obs = if rng.random_bool(0.2) { 1u64 } else { 0 };
                    boundaries.push(CsrBoundaryInput {
                        u,
                        weight: bw,
                        obs_mask: obs,
                    });
                }
            }
        }
    }
    (n, edges, boundaries)
}

fn sample_defects(rng: &mut ChaCha8Rng, n: u32, p: f64, must_be_even: bool) -> Vec<NodeId> {
    let mut defs = Vec::new();
    for u in 0..n {
        if rng.random_bool(p) {
            defs.push(NodeId(u));
        }
    }
    if must_be_even && (defs.len() & 1) == 1 {
        if let Some(cand) = (0..n).find(|&u| !defs.contains(&NodeId(u))) {
            defs.push(NodeId(cand));
        } else {
            defs.pop();
        }
    }
    defs
}

fn verify_decoded_edges(
    graph: &CsrGraph,
    defects: &[NodeId],
    expected_weight: u64,
    matched_edges: &[CsrMatchedEdge],
) {
    let n = graph.num_nodes() as usize;
    let mut parity = vec![0u8; n];
    let mut sum_w = 0u64;
    for &me in matched_edges {
        match me {
            CsrMatchedEdge::Edge(eid) => {
                let (u, v) = graph.edge_endpoints(eid);
                parity[u as usize] ^= 1;
                parity[v as usize] ^= 1;
                sum_w += u64::from(graph.edge_weight(eid));
            }
            CsrMatchedEdge::Boundary(u) => {
                parity[u as usize] ^= 1;
                sum_w += u64::from(graph.boundary_weight(u).expect("boundary exists"));
            }
        }
    }
    let mut expected_parity = vec![0u8; n];
    for &d in defects {
        expected_parity[d.index()] ^= 1;
    }
    assert_eq!(parity, expected_parity);
    assert_eq!(sum_w, expected_weight);
}

#[test]
fn radix_heap_monotone_and_clear() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_1234);
    let mut heap: RadixHeap<u32> = RadixHeap::new();
    for _round in 0..5 {
        heap.clear();
        let mut cur = 0u32;
        let mut pushed = 0usize;
        for step in 0..500u32 {
            let k = cur + rng.random_range(0..=50_000u32);
            heap.push(k, step);
            pushed += 1;
            if step % 3 == 0 {
                let (pk, _) = heap.pop_min().expect("non-empty");
                assert!(pk >= cur);
                cur = pk;
                pushed -= 1;
            }
        }
        while let Some((pk, _)) = heap.pop_min() {
            assert!(pk >= cur);
            cur = pk;
            pushed -= 1;
        }
        assert_eq!(pushed, 0);
        assert!(heap.is_empty());
    }
}

#[test]
fn event_radix_heap_shrink_before_edge_and_reuse() {
    let mut heap = EventRadixHeap::new();
    heap.push_edge(100, 1);
    heap.push_shrink(100, 2);
    heap.push_edge(50, 3);
    heap.push_shrink(50, 4);
    heap.push_edge(100, 5);

    let (t1, s1, p1) = heap.pop_min().expect("item 1");
    assert_eq!((t1, s1, p1), (50, true, 4));
    heap.push_shrink(50, 99);
    let (t2, s2, p2) = heap.pop_min().expect("item 2");
    assert_eq!((t2, s2, p2), (50, true, 99));
    let (t3, s3, p3) = heap.pop_min().expect("item 3");
    assert_eq!((t3, s3, p3), (50, false, 3));
    let (t4, s4, p4) = heap.pop_min().expect("item 4");
    assert_eq!((t4, s4, p4), (100, true, 2));
    let (t5, s5, _) = heap.pop_min().expect("item 5");
    assert_eq!((t5, s5), (100, false));
    let (t6, s6, _) = heap.pop_min().expect("item 6");
    assert_eq!((t6, s6), (100, false));
    assert!(heap.pop_min().is_none());

    heap.clear();
    heap.push_edge(0, 7);
    assert_eq!(heap.pop_min(), Some((0, false, 7)));
}

#[test]
fn csr_weighted_3d_spacetime_oracle_and_certificates() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xC5A1_0001);
    for &(nx, ny, nt, with_bnd, min_w, max_w) in &[
        (4, 4, 4, true, 1000, 8000),
        (5, 5, 5, true, 500, 16000),
        (4, 4, 4, false, 100, 5000),
        (5, 4, 4, true, 1, 20),
    ] {
        let (n, edges, boundaries) =
            build_3d_spacetime_graph(&mut rng, nx, ny, nt, min_w, max_w, with_bnd);
        let graph = CsrGraph::build(n, &edges, &boundaries).expect("valid graph");
        let mut solver_pre = CsrSolver::new(
            graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: true,
                verify_certificate_debug: true,
            },
        );
        let mut solver_nopre = CsrSolver::new(
            graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: false,
                verify_certificate_debug: true,
            },
        );

        for &p in &[0.05, 0.15, 0.30] {
            for _shot in 0..12 {
                let defects = sample_defects(&mut rng, n, p, !with_bnd);
                let oracle_w = fusion_csr_oracle(n, &edges, &boundaries, &defects);

                let (sol_pre, cert_pre) = solver_pre
                    .solve_with_certificate(&defects)
                    .expect("prematch solve");
                assert_eq!(sol_pre.total_weight, oracle_w);
                assert_eq!(sol_pre.dual_objective_2x, (oracle_w * 2) as i64);
                verify_csr_primal_dual_certificate(&graph, &defects, &sol_pre, &cert_pre)
                    .expect("valid cert pre");

                let (sol_nopre, cert_nopre) = solver_nopre
                    .solve_with_certificate(&defects)
                    .expect("nopre solve");
                assert_eq!(sol_nopre.total_weight, oracle_w);
                verify_csr_primal_dual_certificate(&graph, &defects, &sol_nopre, &cert_nopre)
                    .expect("valid cert nopre");

                let (fast_w, fast_obs) = solver_pre
                    .solve_weight_and_obs(&defects)
                    .expect("fast solve");
                assert_eq!(fast_w, oracle_w);
                assert_eq!(fast_obs, sol_pre.obs_mask);

                let (sol_e, matched_edges) =
                    solver_pre.decode_to_edges(&defects).expect("decode edges");
                assert_eq!(sol_e.total_weight, oracle_w);
                verify_decoded_edges(&graph, &defects, oracle_w, &matched_edges);
                let mut edge_obs_xor = 0u64;
                for &me in &matched_edges {
                    match me {
                        CsrMatchedEdge::Edge(eid) => edge_obs_xor ^= graph.edge_obs_mask(eid),
                        CsrMatchedEdge::Boundary(u) => edge_obs_xor ^= graph.boundary_obs_mask(u),
                    }
                }
                assert_eq!(edge_obs_xor, sol_e.obs_mask);
            }
        }
    }
}

#[test]
fn csr_zero_weight_edges_and_nested_blossoms_oracle() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB105_5002);
    for case in 0..25 {
        let with_bnd = case % 2 == 0;
        let (n, edges, boundaries) =
            build_3d_spacetime_graph(&mut rng, 4, 4, 3, 0, 12, with_bnd);
        let graph = CsrGraph::build(n, &edges, &boundaries).expect("valid graph");
        let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
        for _shot in 0..8 {
            let defects = sample_defects(&mut rng, n, 0.45, !with_bnd);
            let oracle_w = fusion_csr_oracle(n, &edges, &boundaries, &defects);
            let (sol, cert) = solver
                .solve_with_certificate(&defects)
                .expect("zero-weight solve");
            assert_eq!(sol.total_weight, oracle_w);
            verify_csr_primal_dual_certificate(&graph, &defects, &sol, &cert).expect("valid cert");
            let (sol_e, matched_edges) = solver.decode_to_edges(&defects).expect("edges");
            verify_decoded_edges(&graph, &defects, oracle_w, &matched_edges);
            let mut edge_obs_xor = 0u64;
            for &me in &matched_edges {
                match me {
                    CsrMatchedEdge::Edge(eid) => edge_obs_xor ^= graph.edge_obs_mask(eid),
                    CsrMatchedEdge::Boundary(u) => edge_obs_xor ^= graph.boundary_obs_mask(u),
                }
            }
            assert_eq!(edge_obs_xor, sol_e.obs_mask);
        }
    }
}

#[test]
fn csr_incremental_edge_weight_warm_start_exact_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x9A8B_7C6D);
    for &(nx, ny, nt, with_bnd) in &[(4, 4, 4, true), (5, 5, 4, true), (4, 4, 4, false)] {
        let (n, base_edges, base_boundaries) =
            build_3d_spacetime_graph(&mut rng, nx, ny, nt, 2000, 9000, with_bnd);
        let base_graph = CsrGraph::build(n, &base_edges, &base_boundaries).expect("base graph");
        let mut warm_solver = CsrSolver::new(base_graph.clone(), CsrSolverConfig::default());

        let m = base_edges.len();
        let nb = base_boundaries.len();

        for shot in 0..30 {
            let p = if shot % 3 == 0 {
                0.08
            } else if shot % 3 == 1 {
                0.18
            } else {
                0.35
            };
            let defects = sample_defects(&mut rng, n, p, !with_bnd);
            let base_sol = warm_solver.solve(&defects).expect("base solve");
            let base_oracle = fusion_csr_oracle(n, &base_edges, &base_boundaries, &defects);
            assert_eq!(base_sol.total_weight, base_oracle);

            let mut cur_edges = base_edges.clone();
            let mut cur_boundaries = base_boundaries.clone();

            for round in 0..3 {
                let mut updates = Vec::new();
                let n_edge_upd = rng.random_range(1..=16).min(m);
                for _ in 0..n_edge_upd {
                    let eid = rng.random_range(0..m);
                    let new_w = match (shot + round) % 4 {
                        0 => rng.random_range(0..=cur_edges[eid].weight.max(1)),
                        1 => rng.random_range(cur_edges[eid].weight..=12000),
                        2 => rng.random_range(0..=12000),
                        _ => cur_edges[eid].weight / 3,
                    };
                    cur_edges[eid].weight = new_w;
                    updates.push(EdgeWeightUpdate {
                        target: EdgeWeightTarget::Edge(eid as u32),
                        new_weight: new_w,
                    });
                }
                if with_bnd && nb > 0 && round % 2 == 0 {
                    let bi = rng.random_range(0..nb);
                    let new_bw = rng.random_range(0..=11000);
                    cur_boundaries[bi].weight = new_bw;
                    updates.push(EdgeWeightUpdate {
                        target: EdgeWeightTarget::Boundary(cur_boundaries[bi].u),
                        new_weight: new_bw,
                    });
                }

                let (warm_sol, wstats, cert) = warm_solver
                    .reweight_and_repair_with_certificate(&defects, &updates)
                    .expect("warm repair");

                let fresh_graph =
                    CsrGraph::build(n, &cur_edges, &cur_boundaries).expect("fresh graph");
                let mut fresh_solver = CsrSolver::new(fresh_graph.clone(), CsrSolverConfig::default());
                let fresh_sol = fresh_solver.solve(&defects).expect("fresh solve");
                let oracle_w = fusion_csr_oracle(n, &cur_edges, &cur_boundaries, &defects);

                assert_eq!(
                    warm_sol.total_weight, fresh_sol.total_weight,
                    "warm vs fresh mismatch at shot={} round={}",
                    shot, round
                );
                assert_eq!(
                    warm_sol.total_weight, oracle_w,
                    "warm vs oracle mismatch at shot={} round={}",
                    shot, round
                );
                assert_eq!(warm_sol.dual_objective_2x, (oracle_w * 2) as i64);
                verify_csr_primal_dual_certificate(&fresh_graph, &defects, &warm_sol, &cert)
                    .expect("warm cert valid");

                let warm_edges = warm_solver
                    .extract_current_matched_edges()
                    .expect("warm edges");
                verify_decoded_edges(&fresh_graph, &defects, oracle_w, &warm_edges);
                assert!(wstats.retained_defect_fraction() >= 0.0);
            }

            warm_solver.revert_weights();
            for (eid, e) in base_edges.iter().enumerate() {
                assert_eq!(warm_solver.graph().edge_weight(eid as u32), e.weight);
            }
            for b in &base_boundaries {
                assert_eq!(warm_solver.graph().boundary_weight(b.u), Some(b.weight));
            }
        }
    }
}

#[test]
fn csr_warm_start_dense_blossoms_and_obs_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xD3A5_B105);
    let (n, base_edges, base_boundaries) =
        build_3d_spacetime_graph(&mut rng, 4, 4, 3, 1, 30, true);
    let base_graph = CsrGraph::build(n, &base_edges, &base_boundaries).expect("base graph");
    let mut warm_solver = CsrSolver::new(base_graph, CsrSolverConfig::default());
    let m = base_edges.len();
    let mut total_blossoms = 0u32;

    for shot in 0..40 {
        let defects = sample_defects(&mut rng, n, 0.50, false);
        let base_sol = warm_solver.solve(&defects).expect("base solve");
        total_blossoms += base_sol.stats.blossoms_created;

        let mut cur_edges = base_edges.clone();
        let mut updates = Vec::new();
        for _ in 0..10 {
            let eid = rng.random_range(0..m);
            let new_w = if shot % 2 == 0 {
                rng.random_range(0..=cur_edges[eid].weight.max(1))
            } else {
                rng.random_range(0..=40)
            };
            cur_edges[eid].weight = new_w;
            updates.push(EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(eid as u32),
                new_weight: new_w,
            });
        }

        let (w_obs, obs_mask, _ws) = warm_solver
            .reweight_and_repair_obs_in_place(&updates)
            .expect("warm obs repair");
        let fresh_graph = CsrGraph::build(n, &cur_edges, &base_boundaries).expect("fresh graph");
        let mut fresh_solver = CsrSolver::new(fresh_graph.clone(), CsrSolverConfig::default());
        let fresh_sol = fresh_solver.solve(&defects).expect("fresh solve");
        let oracle_w = fusion_csr_oracle(n, &cur_edges, &base_boundaries, &defects);
        assert_eq!(w_obs, fresh_sol.total_weight);
        assert_eq!(w_obs, oracle_w);

        let warm_edges = warm_solver
            .extract_current_matched_edges()
            .expect("warm edges");
        verify_decoded_edges(&fresh_graph, &defects, oracle_w, &warm_edges);

        let mut edge_obs_xor = 0u64;
        for &me in &warm_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => edge_obs_xor ^= fresh_graph.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => edge_obs_xor ^= fresh_graph.boundary_obs_mask(u),
            }
        }
        assert_eq!(obs_mask, edge_obs_xor);

        warm_solver.revert_weights();
    }
    assert!(total_blossoms > 0);
}

#[test]
fn csr_bug1_prematch_released_leaves_does_not_steal_blossom_lca() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 0,
            obs_mask: 0b0001,
        },
        CsrEdgeInput {
            u: 0,
            v: 2,
            weight: 0,
            obs_mask: 0b0010,
        },
        CsrEdgeInput {
            u: 1,
            v: 2,
            weight: 0,
            obs_mask: 0b0100,
        },
        CsrEdgeInput {
            u: 0,
            v: 3,
            weight: 0,
            obs_mask: 0b1000,
        },
        CsrEdgeInput {
            u: 4,
            v: 5,
            weight: 0,
            obs_mask: 0b0011,
        },
        CsrEdgeInput {
            u: 2,
            v: 4,
            weight: 5,
            obs_mask: 0b0101,
        },
        CsrEdgeInput {
            u: 3,
            v: 5,
            weight: 10,
            obs_mask: 0b1010,
        },
    ];
    let defects = vec![
        NodeId(0),
        NodeId(1),
        NodeId(4),
        NodeId(5),
        NodeId(3),
        NodeId(2),
    ];

    let base_graph = CsrGraph::build(6, &edges, &[]).expect("valid graph");
    let mut solver = CsrSolver::new(
        base_graph,
        CsrSolverConfig {
            enable_min_edge_prematch: true,
            verify_certificate_debug: true,
        },
    );
    let (base_sol, base_cert) = solver.solve_with_certificate(&defects).expect("base solve");
    let base_oracle = fusion_csr_oracle(6, &edges, &[], &defects);
    assert_eq!(base_sol.total_weight, base_oracle);
    assert!(base_sol.stats.blossoms_created >= 1);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &base_sol, &base_cert)
        .expect("base cert");

    let updates = vec![
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(5),
            new_weight: 0,
        },
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(4),
            new_weight: 5,
        },
    ];
    let mut updated_edges = edges.clone();
    updated_edges[5].weight = 0;
    updated_edges[4].weight = 5;

    let (warm_sol, _wstats, warm_cert) = solver
        .reweight_and_repair_with_certificate(&defects, &updates)
        .expect("warm repair");
    let oracle_after = fusion_csr_oracle(6, &updated_edges, &[], &defects);
    assert_eq!(warm_sol.total_weight, oracle_after);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &warm_sol, &warm_cert)
        .expect("warm cert");

    let warm_edges = solver.extract_current_matched_edges().expect("warm edges");
    verify_decoded_edges(solver.graph(), &defects, oracle_after, &warm_edges);
    let mut edge_obs_xor = 0u64;
    for &me in &warm_edges {
        match me {
            CsrMatchedEdge::Edge(eid) => edge_obs_xor ^= solver.graph().edge_obs_mask(eid),
            CsrMatchedEdge::Boundary(u) => edge_obs_xor ^= solver.graph().boundary_obs_mask(u),
        }
    }
    assert_eq!(edge_obs_xor, warm_sol.obs_mask);
}

#[test]
fn csr_bug2_forged_certificate_primal_infeasibility_rejected() {
    let disc_graph = CsrGraph::build(2, &[], &[]).expect("disconnected graph");
    let defects = vec![NodeId(0), NodeId(1)];
    let forged_sol = CsrMatchingSolution {
        total_weight: 5,
        dual_objective_2x: 10,
        obs_mask: 0,
        pairs: vec![CsrMatchedPair {
            u: NodeId(0),
            v: Some(NodeId(1)),
            weight: 5,
            obs_mask: 0,
        }],
        stats: CsrSolveStats::default(),
    };
    let forged_cert = CsrDualCertificate {
        node_duals_2x: vec![5, 5],
        blossom_duals: Vec::new(),
        primal_weight: 5,
        dual_objective_2x: 10,
        pair_edge_witnesses: None,
    };
    assert_eq!(
        verify_csr_primal_dual_certificate(&disc_graph, &defects, &forged_sol, &forged_cert),
        Err(WarpError::CertificateInvalid)
    );

    let heavy_graph = CsrGraph::build(
        2,
        &[CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 20,
            obs_mask: 0,
        }],
        &[],
    )
    .expect("heavy graph");
    assert_eq!(
        verify_csr_primal_dual_certificate(&heavy_graph, &defects, &forged_sol, &forged_cert),
        Err(WarpError::CertificateInvalid)
    );

    let far_bnd_graph = CsrGraph::build(
        2,
        &[CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 20,
            obs_mask: 0,
        }],
        &[CsrBoundaryInput {
            u: 1,
            weight: 10,
            obs_mask: 0,
        }],
    )
    .expect("far boundary graph");
    let single_defect = vec![NodeId(0)];
    let forged_bnd_sol = CsrMatchingSolution {
        total_weight: 5,
        dual_objective_2x: 10,
        obs_mask: 0,
        pairs: vec![CsrMatchedPair {
            u: NodeId(0),
            v: None,
            weight: 5,
            obs_mask: 0,
        }],
        stats: CsrSolveStats::default(),
    };
    let forged_bnd_cert = CsrDualCertificate {
        node_duals_2x: vec![10, 0],
        blossom_duals: Vec::new(),
        primal_weight: 5,
        dual_objective_2x: 10,
        pair_edge_witnesses: None,
    };
    assert_eq!(
        verify_csr_primal_dual_certificate(
            &far_bnd_graph,
            &single_defect,
            &forged_bnd_sol,
            &forged_bnd_cert,
        ),
        Err(WarpError::CertificateInvalid)
    );

    let disc_bnd_graph = CsrGraph::build(
        2,
        &[],
        &[CsrBoundaryInput {
            u: 1,
            weight: 5,
            obs_mask: 0,
        }],
    )
    .expect("disconnected boundary graph");
    assert_eq!(
        verify_csr_primal_dual_certificate(
            &disc_bnd_graph,
            &single_defect,
            &forged_bnd_sol,
            &forged_bnd_cert,
        ),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn csr_bug3_min_inc_revert_graph_mut_boundary_addition_and_unowned_increase() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 2,
            obs_mask: 1,
        },
        CsrEdgeInput {
            u: 1,
            v: 2,
            weight: 2,
            obs_mask: 2,
        },
        CsrEdgeInput {
            u: 0,
            v: 2,
            weight: 10,
            obs_mask: 4,
        },
    ];
    let graph = CsrGraph::build(3, &edges, &[]).expect("triangle");
    let mut solver = CsrSolver::new(graph, CsrSolverConfig::default());
    let defects = vec![NodeId(0), NodeId(2)];

    let sol0 = solver.solve(&defects).expect("base solve");
    assert_eq!(sol0.total_weight, 4);

    let inc_updates = vec![
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(0),
            new_weight: 12,
        },
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(1),
            new_weight: 12,
        },
    ];
    let (rep_sol, _ws, rep_cert) = solver
        .reweight_and_repair_with_certificate(&defects, &inc_updates)
        .expect("repair increase");
    assert_eq!(rep_sol.total_weight, 10);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &rep_sol, &rep_cert)
        .expect("rep cert");

    let mid_sol = solver.solve(&defects).expect("fresh solve while modified");
    assert_eq!(mid_sol.total_weight, 10);

    solver.revert_weights();
    let (rev_sol, rev_cert) = solver
        .solve_with_certificate(&defects)
        .expect("solve after revert");
    assert_eq!(rev_sol.total_weight, 4);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &rev_sol, &rev_cert)
        .expect("rev cert");

    solver
        .reweight_and_repair_in_place(&[EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(0),
            new_weight: 12,
        }])
        .expect("repair edge 0");
    solver
        .graph_mut()
        .set_edge_weight(1, 12)
        .expect("graph_mut edge 1");
    let (gm_sol, gm_cert) = solver
        .solve_with_certificate(&defects)
        .expect("solve after graph_mut");
    assert_eq!(gm_sol.total_weight, 10);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &gm_sol, &gm_cert)
        .expect("gm cert");

    let bndless_graph = CsrGraph::build(
        2,
        &[CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 20,
            obs_mask: 1,
        }],
        &[],
    )
    .expect("boundaryless");
    let mut bsolver = CsrSolver::new(bndless_graph, CsrSolverConfig::default());
    assert!(!bsolver.graph().has_any_boundary());
    assert_eq!(bsolver.solve(&[NodeId(0)]), Err(WarpError::OddDefectCount));

    let pair_defs = vec![NodeId(0), NodeId(1)];
    let base_b = bsolver.solve(&pair_defs).expect("base pair");
    assert_eq!(base_b.total_weight, 20);

    let bnd_adds = vec![
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Boundary(0),
            new_weight: 3,
        },
        EdgeWeightUpdate {
            target: EdgeWeightTarget::Boundary(1),
            new_weight: 4,
        },
    ];
    let (b_sol, _bws, b_cert) = bsolver
        .reweight_and_repair_with_certificate(&pair_defs, &bnd_adds)
        .expect("boundary add repair");
    assert!(bsolver.graph().has_any_boundary());
    assert_eq!(b_sol.total_weight, 7);
    verify_csr_primal_dual_certificate(bsolver.graph(), &pair_defs, &b_sol, &b_cert)
        .expect("boundary add cert");

    let odd_sol = bsolver.solve(&[NodeId(0)]).expect("odd defect with bnd");
    assert_eq!(odd_sol.total_weight, 3);

    bsolver.revert_weights();
    assert!(!bsolver.graph().has_any_boundary());
    assert_eq!(bsolver.graph().boundary_weight(0), None);
    assert_eq!(bsolver.solve(&[NodeId(0)]), Err(WarpError::OddDefectCount));
    let (back_sol, back_cert) = bsolver
        .solve_with_certificate(&pair_defs)
        .expect("back to base");
    assert_eq!(back_sol.total_weight, 20);
    verify_csr_primal_dual_certificate(bsolver.graph(), &pair_defs, &back_sol, &back_cert)
        .expect("back cert");

    let unowned_graph = CsrGraph::build(
        4,
        &[
            CsrEdgeInput {
                u: 0,
                v: 1,
                weight: 10,
                obs_mask: 1,
            },
            CsrEdgeInput {
                u: 0,
                v: 2,
                weight: 5,
                obs_mask: 2,
            },
            CsrEdgeInput {
                u: 1,
                v: 3,
                weight: 15,
                obs_mask: 4,
            },
            CsrEdgeInput {
                u: 2,
                v: 3,
                weight: 5,
                obs_mask: 8,
            },
        ],
        &[],
    )
    .expect("unowned graph");
    let mut usolver = CsrSolver::new(unowned_graph, CsrSolverConfig::default());
    let udefs = vec![NodeId(0), NodeId(1)];
    let us0 = usolver.solve(&udefs).expect("base unowned");
    assert_eq!(us0.total_weight, 10);
    let (us1, _uws, uc1) = usolver
        .reweight_and_repair_with_certificate(
            &udefs,
            &[
                EdgeWeightUpdate {
                    target: EdgeWeightTarget::Edge(1),
                    new_weight: 2,
                },
                EdgeWeightUpdate {
                    target: EdgeWeightTarget::Edge(2),
                    new_weight: 25,
                },
            ],
        )
        .expect("unowned repair 1");
    assert_eq!(us1.total_weight, 10);
    verify_csr_primal_dual_certificate(usolver.graph(), &udefs, &us1, &uc1).expect("uc1");
    let (us2, _uws2, uc2) = usolver
        .reweight_and_repair_with_certificate(
            &udefs,
            &[EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(1),
                new_weight: 9,
            }],
        )
        .expect("unowned increase repair");
    assert_eq!(us2.total_weight, 10);
    verify_csr_primal_dual_certificate(usolver.graph(), &udefs, &us2, &uc2).expect("uc2");
}

#[test]
fn csr_bug4_extreme_weights_no_overflow() {
    assert_eq!(
        CsrGraph::build(
            2,
            &[CsrEdgeInput {
                u: 0,
                v: 1,
                weight: MAX_CSR_WEIGHT + 1,
                obs_mask: 0,
            }],
            &[],
        )
        .err(),
        Some(WarpError::WeightOverflow)
    );
    assert_eq!(
        CsrGraph::build(
            2,
            &[],
            &[CsrBoundaryInput {
                u: 0,
                weight: u32::MAX,
                obs_mask: 0,
            }],
        )
        .err(),
        Some(WarpError::WeightOverflow)
    );

    let mut chain_ok_edges = Vec::new();
    for i in 0..10u32 {
        chain_ok_edges.push(CsrEdgeInput {
            u: i,
            v: i + 1,
            weight: 200_000_000,
            obs_mask: 1u64 << (i % 4),
        });
    }
    let chain_ok = CsrGraph::build(11, &chain_ok_edges, &[]).expect("valid large chain");
    let mut solver_ok = CsrSolver::new(chain_ok.clone(), CsrSolverConfig::default());
    let defs_ok = vec![NodeId(0), NodeId(10)];
    let (sol_ok, cert_ok) = solver_ok
        .solve_with_certificate(&defs_ok)
        .expect("large chain solves without i32 time overflow");
    assert_eq!(sol_ok.total_weight, 2_000_000_000);
    verify_csr_primal_dual_certificate(&chain_ok, &defs_ok, &sol_ok, &cert_ok)
        .expect("large chain cert valid");

    assert_eq!(
        solver_ok.apply_scoped_weight_updates(&[EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(0),
            new_weight: MAX_CSR_WEIGHT + 1,
        }]),
        Err(WarpError::WeightOverflow)
    );
    assert_eq!(
        solver_ok.graph_mut().set_edge_weight(0, MAX_CSR_WEIGHT + 1),
        Err(WarpError::WeightOverflow)
    );
    assert_eq!(
        solver_ok
            .graph_mut()
            .set_boundary_weight(0, MAX_CSR_WEIGHT + 1),
        Err(WarpError::WeightOverflow)
    );

    let mut chain_huge_edges = Vec::new();
    for i in 0..14u32 {
        chain_huge_edges.push(CsrEdgeInput {
            u: i,
            v: i + 1,
            weight: 200_000_000,
            obs_mask: 0,
        });
    }
    let chain_huge = CsrGraph::build(15, &chain_huge_edges, &[]).expect("huge chain");
    let mut solver_huge = CsrSolver::new(chain_huge, CsrSolverConfig::default());
    assert_eq!(
        solver_huge.solve(&[NodeId(0), NodeId(14)]),
        Err(WarpError::WeightOverflow)
    );
}

#[test]
fn csr_bug5_equal_weight_diamond_obs_mask_exact() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 5,
            obs_mask: 0b0001,
        },
        CsrEdgeInput {
            u: 1,
            v: 3,
            weight: 5,
            obs_mask: 0b0010,
        },
        CsrEdgeInput {
            u: 0,
            v: 2,
            weight: 5,
            obs_mask: 0b0100,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 5,
            obs_mask: 0b1000,
        },
    ];
    let boundaries = vec![
        CsrBoundaryInput {
            u: 1,
            weight: 5,
            obs_mask: 0b10000,
        },
        CsrBoundaryInput {
            u: 2,
            weight: 5,
            obs_mask: 0b100000,
        },
    ];
    let graph = CsrGraph::build(4, &edges, &boundaries).expect("diamond");
    let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());

    for defects in [vec![NodeId(0), NodeId(3)], vec![NodeId(0)], vec![NodeId(3)]] {
        let (sol, matched_edges) = solver.decode_to_edges(&defects).expect("decode diamond");
        verify_decoded_edges(&graph, &defects, sol.total_weight, &matched_edges);
        let mut edge_obs_xor = 0u64;
        for &me in &matched_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => edge_obs_xor ^= graph.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => edge_obs_xor ^= graph.boundary_obs_mask(u),
            }
        }
        assert_eq!(edge_obs_xor, sol.obs_mask);

        let cur_edges = solver.extract_current_matched_edges().expect("cur edges");
        let mut cur_xor = 0u64;
        for &me in &cur_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => cur_xor ^= graph.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => cur_xor ^= graph.boundary_obs_mask(u),
            }
        }
        assert_eq!(cur_xor, sol.obs_mask);
    }
}

#[test]
fn csr_benchmark_entrypoints_dense_bitpacked_and_scoped_updates() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xBE4C_0006);
    for &(nx, ny, nt) in &[(5, 5, 3), (3, 3, 7)] {
        let (n, base_edges, base_boundaries) =
            build_3d_spacetime_graph(&mut rng, nx, ny, nt, 500, 8000, true);
        let base_graph = CsrGraph::build(n, &base_edges, &base_boundaries).expect("graph");
        let mut solver = CsrSolver::new(base_graph.clone(), CsrSolverConfig::default());
        let n_usize = n as usize;
        let packed_len = n_usize.div_ceil(8);

        for shot in 0..25 {
            let defects = if shot == 0 {
                Vec::new()
            } else if shot == 1 {
                vec![NodeId(0), NodeId(n - 1)]
            } else {
                sample_defects(&mut rng, n, 0.22, false)
            };

            let mut dense = vec![0u8; n_usize];
            let mut packed = vec![0u8; packed_len];
            for (k, &d) in defects.iter().enumerate() {
                let idx = d.index();
                dense[idx] = if k % 3 == 0 {
                    1
                } else if k % 3 == 1 {
                    7
                } else {
                    255
                };
                packed[idx >> 3] |= 1u8 << (idx & 7);
            }

            let expected = solver.solve_weight_and_obs(&defects).expect("slice solve");
            let from_dense = solver
                .solve_weight_and_obs_dense_u8(&dense)
                .expect("dense solve");
            let from_packed = solver
                .solve_weight_and_obs_bitpacked(&packed)
                .expect("bitpacked solve");
            assert_eq!(from_dense, expected);
            assert_eq!(from_packed, expected);

            let m = base_edges.len();
            let mut cur_edges = base_edges.clone();
            let mut updates = Vec::new();
            for _ in 0..8 {
                let eid = rng.random_range(0..m);
                let new_w = rng.random_range(0..=10000);
                cur_edges[eid].weight = new_w;
                updates.push(EdgeWeightUpdate {
                    target: EdgeWeightTarget::Edge(eid as u32),
                    new_weight: new_w,
                });
            }

            solver
                .apply_scoped_weight_updates(&updates)
                .expect("scoped apply");
            let (scoped_w, scoped_obs) = solver
                .solve_weight_and_obs_bitpacked(&packed)
                .expect("scoped bitpacked solve");
            let oracle_w = fusion_csr_oracle(n, &cur_edges, &base_boundaries, &defects);
            assert_eq!(scoped_w, oracle_w);

            let fresh_graph =
                CsrGraph::build(n, &cur_edges, &base_boundaries).expect("fresh graph");
            let mut fresh_solver = CsrSolver::new(fresh_graph, CsrSolverConfig::default());
            let (fresh_w, _fresh_obs) = fresh_solver
                .solve_weight_and_obs(&defects)
                .expect("fresh solve");
            assert_eq!(scoped_w, fresh_w);
            let _ = scoped_obs;

            solver.revert_weights();
            for (eid, e) in base_edges.iter().enumerate() {
                assert_eq!(solver.graph().edge_weight(eid as u32), e.weight);
            }
            let after_revert = solver
                .solve_weight_and_obs_dense_u8(&dense)
                .expect("after revert solve");
            assert_eq!(after_revert, expected);
        }

        let bad_dense = vec![0u8; n_usize + 1];
        assert_eq!(
            solver.solve_weight_and_obs_dense_u8(&bad_dense),
            Err(WarpError::OutOfBoundsNode)
        );
        let mut bad_packed = vec![0u8; packed_len + 1];
        bad_packed[packed_len] = 1;
        assert_eq!(
            solver.solve_weight_and_obs_bitpacked(&bad_packed),
            Err(WarpError::OutOfBoundsNode)
        );
    }
}

#[test]
fn event_radix_heap_wheel_and_large_keys_fuzz() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xF00D_7711);
    let mut heap = EventRadixHeap::new();
    for round in 0..8u64 {
        heap.clear();
        let mut cur = if round % 2 == 0 { 0u64 } else { 1u64 << 42 };
        let mut pushed = 0usize;
        for step in 0..800u64 {
            let delta = match step % 5 {
                0 => 0,
                1 => rng.random_range(1..=63u64),
                2 => rng.random_range(64..=4096u64),
                3 => rng.random_range(4097..=1_000_000u64),
                _ => rng.random_range(0..=128u64),
            };
            let k = cur + delta;
            let is_shrink = rng.random_bool(0.35);
            if is_shrink {
                heap.push_shrink(k, step);
            } else {
                heap.push_edge(k, step);
            }
            pushed += 1;
            if step % 3 == 0 {
                let (pk, _, _) = heap.pop_min().expect("non-empty");
                assert!(pk >= cur);
                cur = pk;
                pushed -= 1;
            }
        }
        let mut prev_k = 0u64;
        let mut prev_was_edge_at_prev_k = false;
        while let Some((pk, is_shrink, _)) = heap.pop_min() {
            assert!(pk >= cur);
            if pk == prev_k && prev_was_edge_at_prev_k {
                assert!(!is_shrink);
            }
            if pk != prev_k {
                prev_k = pk;
                prev_was_edge_at_prev_k = !is_shrink;
            } else if !is_shrink {
                prev_was_edge_at_prev_k = true;
            }
            cur = pk;
            pushed -= 1;
        }
        assert_eq!(pushed, 0);
        assert!(heap.is_empty());
    }
}

#[test]
fn csr_neon_dense_u8_and_batch_bitpacked_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4E04_BA7C);
    for &(nx, ny, nt, single_bit_obs) in &[
        (3, 5, 1, true),
        (4, 4, 1, true),
        (5, 3, 2, false),
        (4, 4, 2, true),
        (5, 5, 3, true),
    ] {
        let (n, mut edges, mut boundaries) =
            build_3d_spacetime_graph(&mut rng, nx, ny, nt, 100, 4000, true);
        if single_bit_obs {
            for e in &mut edges {
                e.obs_mask &= 1;
            }
            for b in &mut boundaries {
                b.obs_mask &= 1;
            }
        }
        let graph = CsrGraph::build(n, &edges, &boundaries).expect("graph");
        let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
        let n_usize = n as usize;
        let stride = n_usize.div_ceil(8);
        let num_shots = 48usize;
        let mut batch_buf = vec![0u8; num_shots * stride];
        let mut expected = Vec::with_capacity(num_shots);

        for shot in 0..num_shots {
            let defects = match shot {
                0 => Vec::new(),
                1 => vec![NodeId(0)],
                2 => vec![NodeId(n - 1)],
                3 => {
                    let mut v = Vec::new();
                    for &cand in &[0u32, 7, 8, 15, 16, 17, n - 1] {
                        if cand < n && !v.contains(&NodeId(cand)) {
                            v.push(NodeId(cand));
                        }
                    }
                    v
                }
                _ => sample_defects(&mut rng, n, 0.25, false),
            };

            let mut dense = vec![0u8; n_usize];
            let shot_slice = &mut batch_buf[shot * stride..(shot + 1) * stride];
            for (k, &d) in defects.iter().enumerate() {
                let idx = d.index();
                dense[idx] = match k % 4 {
                    0 => 1,
                    1 => 2,
                    2 => 128,
                    _ => 255,
                };
                shot_slice[idx >> 3] |= 1u8 << (idx & 7);
            }

            let exp = solver.solve_weight_and_obs(&defects).expect("slice solve");
            let from_dense = solver
                .solve_weight_and_obs_dense_u8(&dense)
                .expect("dense solve");
            let from_packed = solver
                .solve_weight_and_obs_bitpacked(shot_slice)
                .expect("packed solve");
            assert_eq!(from_dense, exp);
            assert_eq!(from_packed, exp);
            expected.push(exp);
        }

        for threads in [0usize, 1, 2, 4] {
            let batch_res = graph
                .decode_batch_bitpacked(&batch_buf, stride, threads)
                .expect("batch decode");
            assert_eq!(batch_res, expected);
        }

        assert_eq!(
            graph.decode_batch_bitpacked(&[], 0, 2).expect("empty"),
            Vec::<(u64, u64)>::new()
        );
        assert_eq!(
            graph.decode_batch_bitpacked(&[0u8], 0, 2),
            Err(WarpError::InvalidDimensions)
        );
        if stride > 1 {
            assert_eq!(
                graph.decode_batch_bitpacked(&vec![0u8; stride + 1], stride, 2),
                Err(WarpError::InvalidDimensions)
            );
        }
    }
}

#[test]
fn csr_fuzz_500_weighted_3d_graphs_oracle_and_warm_start() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xF022_0500);
    let mut total_blossoms = 0u64;
    let mut total_expanded = 0u64;

    for graph_idx in 0..500usize {
        let nx = rng.random_range(3..=4u32);
        let ny = rng.random_range(3..=4u32);
        let nt = rng.random_range(2..=3u32);
        let with_bnd = graph_idx % 4 != 0;
        let single_bit_obs = graph_idx % 2 == 0;
        let (min_w, max_w) = match graph_idx % 4 {
            0 => (0u32, 6u32),
            1 => (1u32, 25u32),
            2 => (500u32, 12_000u32),
            _ => (0u32, 40_000u32),
        };

        let (n, mut edges, mut boundaries) =
            build_3d_spacetime_graph(&mut rng, nx, ny, nt, min_w, max_w, with_bnd);
        if single_bit_obs {
            for e in &mut edges {
                e.obs_mask &= 1;
            }
            for b in &mut boundaries {
                b.obs_mask &= 1;
            }
        }
        let graph = CsrGraph::build(n, &edges, &boundaries).expect("valid fuzz graph");
        let p = match graph_idx % 3 {
            0 => 0.12,
            1 => 0.28,
            _ => 0.42,
        };
        let defects = sample_defects(&mut rng, n, p, !with_bnd);
        let oracle_w = fusion_csr_oracle(n, &edges, &boundaries, &defects);

        let mut solver_pre = CsrSolver::new(
            graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: true,
                verify_certificate_debug: true,
            },
        );
        let (sol_pre, cert_pre) = solver_pre
            .solve_with_certificate(&defects)
            .expect("prematch fuzz solve");
        assert_eq!(
            sol_pre.total_weight, oracle_w,
            "prematch mismatch at graph {}",
            graph_idx
        );
        verify_csr_primal_dual_certificate(&graph, &defects, &sol_pre, &cert_pre)
            .expect("prematch fuzz cert");
        total_blossoms += u64::from(sol_pre.stats.blossoms_created);
        total_expanded += u64::from(sol_pre.stats.blossoms_expanded);

        let mut solver_nopre = CsrSolver::new(
            graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: false,
                verify_certificate_debug: true,
            },
        );
        let (sol_nopre, cert_nopre) = solver_nopre
            .solve_with_certificate(&defects)
            .expect("nopre fuzz solve");
        assert_eq!(
            sol_nopre.total_weight, oracle_w,
            "nopre mismatch at graph {}",
            graph_idx
        );
        verify_csr_primal_dual_certificate(&graph, &defects, &sol_nopre, &cert_nopre)
            .expect("nopre fuzz cert");

        let (fast_w, fast_obs) = solver_pre
            .solve_weight_and_obs(&defects)
            .expect("fast fuzz solve");
        assert_eq!(fast_w, oracle_w);
        assert_eq!(fast_obs, sol_pre.obs_mask);

        let m = edges.len();
        let nb = boundaries.len();
        let mut cur_edges = edges.clone();
        let mut cur_boundaries = boundaries.clone();
        let mut updates = Vec::new();
        let n_upd = rng.random_range(1..=10).min(m);
        for _ in 0..n_upd {
            let eid = rng.random_range(0..m);
            let new_w = rng.random_range(0..=max_w.max(1));
            cur_edges[eid].weight = new_w;
            updates.push(EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(eid as u32),
                new_weight: new_w,
            });
        }
        if with_bnd && nb > 0 && graph_idx % 2 == 0 {
            let bi = rng.random_range(0..nb);
            let new_bw = rng.random_range(0..=max_w.max(1));
            cur_boundaries[bi].weight = new_bw;
            updates.push(EdgeWeightUpdate {
                target: EdgeWeightTarget::Boundary(cur_boundaries[bi].u),
                new_weight: new_bw,
            });
        }

        let (warm_sol, _wstats, warm_cert) = solver_pre
            .reweight_and_repair_with_certificate(&defects, &updates)
            .expect("warm fuzz repair");
        let warm_oracle_w = fusion_csr_oracle(n, &cur_edges, &cur_boundaries, &defects);
        assert_eq!(
            warm_sol.total_weight, warm_oracle_w,
            "warm mismatch at graph {}",
            graph_idx
        );
        verify_csr_primal_dual_certificate(solver_pre.graph(), &defects, &warm_sol, &warm_cert)
            .expect("warm fuzz cert");

        solver_pre.revert_weights();
        let (reverted_w, reverted_obs) = solver_pre
            .solve_weight_and_obs(&defects)
            .expect("reverted fuzz solve");
        assert_eq!(reverted_w, oracle_w);
        assert_eq!(reverted_obs, sol_pre.obs_mask);
    }

    assert!(total_blossoms > 0);
    assert!(total_expanded > 0);
}

#[test]
fn csr_issue28_repeated_warm_repairs_compact_dead_blossoms_and_pools() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xC04A_C728);
    let (n, base_edges, base_boundaries) =
        build_3d_spacetime_graph(&mut rng, 4, 4, 3, 1, 20, true);
    let m = base_edges.len();
    let nb = base_boundaries.len();
    let base_graph = CsrGraph::build(n, &base_edges, &base_boundaries).expect("base graph");
    let defects = sample_defects(&mut rng, n, 0.55, false);
    assert!(defects.len() >= 16);

    for enable_prematch in [false, true] {
        let mut solver = CsrSolver::new(
            base_graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: enable_prematch,
                verify_certificate_debug: true,
            },
        );
        let mut cur_edges = base_edges.clone();
        let mut cur_boundaries = base_boundaries.clone();

        let (sol0, cert0) = solver
            .solve_with_certificate(&defects)
            .expect("initial solve");
        let oracle0 = fusion_csr_oracle(n, &cur_edges, &cur_boundaries, &defects);
        assert_eq!(sol0.total_weight, oracle0);
        verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol0, &cert0)
            .expect("initial cert");

        let mut cumulative_blossoms = u64::from(sol0.stats.blossoms_created);
        let mut max_region_len = solver.arena_region_len();
        let mut max_pool_len = solver.arena_blossom_pool_len();
        let mut prev_region_len = solver.arena_region_len();
        let mut compactions_observed = 0u32;

        for round in 0..180usize {
            let mut updates = Vec::new();
            let n_upd = rng.random_range(4..=14).min(m);
            for _ in 0..n_upd {
                let eid = rng.random_range(0..m);
                let new_w = rng.random_range(0..=25);
                cur_edges[eid].weight = new_w;
                updates.push(EdgeWeightUpdate {
                    target: EdgeWeightTarget::Edge(eid as u32),
                    new_weight: new_w,
                });
            }
            if nb > 0 && round % 3 == 0 {
                let bi = rng.random_range(0..nb);
                let new_bw = rng.random_range(1..=25);
                cur_boundaries[bi].weight = new_bw;
                updates.push(EdgeWeightUpdate {
                    target: EdgeWeightTarget::Boundary(cur_boundaries[bi].u),
                    new_weight: new_bw,
                });
            }

            let oracle_w = fusion_csr_oracle(n, &cur_edges, &cur_boundaries, &defects);

            if round % 2 == 0 {
                let (wsol, wstats, wcert) = solver
                    .reweight_and_repair_with_certificate(&defects, &updates)
                    .expect("repair with cert");
                assert_eq!(wsol.total_weight, oracle_w);
                verify_csr_primal_dual_certificate(solver.graph(), &defects, &wsol, &wcert)
                    .expect("repair cert valid");
                cumulative_blossoms += u64::from(wstats.repair_blossoms_created);
                if round % 10 == 0 {
                    let edges_out = solver
                        .extract_current_matched_edges()
                        .expect("matched edges");
                    verify_decoded_edges(solver.graph(), &defects, oracle_w, &edges_out);
                    let mut edge_obs_xor = 0u64;
                    for &me in &edges_out {
                        match me {
                            CsrMatchedEdge::Edge(eid) => {
                                edge_obs_xor ^= solver.graph().edge_obs_mask(eid)
                            }
                            CsrMatchedEdge::Boundary(u) => {
                                edge_obs_xor ^= solver.graph().boundary_obs_mask(u)
                            }
                        }
                    }
                    assert_eq!(edge_obs_xor, wsol.obs_mask);
                }
            } else {
                let (w_obs, obs_mask, wstats) = solver
                    .reweight_and_repair_obs_in_place(&updates)
                    .expect("repair obs");
                assert_eq!(w_obs, oracle_w);
                cumulative_blossoms += u64::from(wstats.repair_blossoms_created);
                if round % 9 == 0 {
                    let edges_out = solver
                        .extract_current_matched_edges()
                        .expect("matched edges obs");
                    verify_decoded_edges(solver.graph(), &defects, oracle_w, &edges_out);
                    let mut edge_obs_xor = 0u64;
                    for &me in &edges_out {
                        match me {
                            CsrMatchedEdge::Edge(eid) => {
                                edge_obs_xor ^= solver.graph().edge_obs_mask(eid)
                            }
                            CsrMatchedEdge::Boundary(u) => {
                                edge_obs_xor ^= solver.graph().boundary_obs_mask(u)
                            }
                        }
                    }
                    assert_eq!(edge_obs_xor, obs_mask);
                }
            }

            if round % 25 == 24 {
                solver.commit_weights();
                assert_eq!(solver.weight_undo_len(), 0);
                assert_eq!(solver.graph().dirty_row_count(), 0);
            }

            let cur_region_len = solver.arena_region_len();
            if cur_region_len < prev_region_len {
                compactions_observed += 1;
            }
            prev_region_len = cur_region_len;
            max_region_len = max_region_len.max(cur_region_len);
            max_pool_len = max_pool_len.max(solver.arena_blossom_pool_len());
            assert!(solver.arena_dead_blossoms() < 128 + defects.len() as u32);
        }

        assert!(
            cumulative_blossoms >= 200,
            "expected >= 200 blossoms, got {}",
            cumulative_blossoms
        );
        assert!(
            compactions_observed >= 2,
            "expected multiple compactions, observed {}",
            compactions_observed
        );
        assert!(
            max_region_len < defects.len() + (cumulative_blossoms as usize) / 2,
            "region vec not bounded: max={} cumulative={}",
            max_region_len,
            cumulative_blossoms
        );
        assert!(
            max_pool_len < (cumulative_blossoms as usize) * 2,
            "blossom pool not bounded: max={} cumulative={}",
            max_pool_len,
            cumulative_blossoms
        );
    }
}

#[test]
fn csr_issue29_lazy_dijkstra_scratch_and_large_weight_decode() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 3,
            obs_mask: 0b01,
        },
        CsrEdgeInput {
            u: 1,
            v: 2,
            weight: 4,
            obs_mask: 0b10,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 5,
            obs_mask: 0b01,
        },
    ];
    let graph = CsrGraph::build(4, &edges, &[]).expect("chain");
    let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
    assert!(!solver.has_dijkstra_scratch());

    let pair_direct = vec![NodeId(0), NodeId(1)];
    let (sol_direct, edges_direct) = solver
        .decode_to_edges(&pair_direct)
        .expect("direct decode");
    assert_eq!(sol_direct.total_weight, 3);
    assert_eq!(edges_direct, vec![CsrMatchedEdge::Edge(0)]);
    assert!(!solver.has_dijkstra_scratch());

    let pair_far = vec![NodeId(0), NodeId(3)];
    let sol_far = solver.solve(&pair_far).expect("far solve");
    assert_eq!(sol_far.total_weight, 12);
    assert!(!solver.has_dijkstra_scratch());

    let (w_obs, obs_mask) = solver.solve_weight_and_obs(&pair_far).expect("fast");
    assert_eq!((w_obs, obs_mask), (12, 0b10));
    assert!(!solver.has_dijkstra_scratch());

    let dense = vec![1u8, 0, 0, 1];
    assert_eq!(
        solver.solve_weight_and_obs_dense_u8(&dense).expect("dense"),
        (12, 0b10)
    );
    assert!(!solver.has_dijkstra_scratch());

    let packed = vec![0b0000_1001u8];
    assert_eq!(
        solver
            .solve_weight_and_obs_bitpacked(&packed)
            .expect("packed"),
        (12, 0b10)
    );
    assert!(!solver.has_dijkstra_scratch());

    let batch = graph
        .decode_batch_bitpacked(&packed, 1, 1)
        .expect("batch decode");
    assert_eq!(batch, vec![(12, 0b10)]);

    solver
        .reweight_and_repair_obs_in_place(&[EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(1),
            new_weight: 6,
        }])
        .expect("repair");
    assert!(!solver.has_dijkstra_scratch());

    let far_edges = solver
        .extract_current_matched_edges()
        .expect("multi-hop extract");
    assert!(solver.has_dijkstra_scratch());
    verify_decoded_edges(solver.graph(), &pair_far, 14, &far_edges);

    let mut big_edges = Vec::new();
    for i in 0..10u32 {
        big_edges.push(CsrEdgeInput {
            u: i,
            v: i + 1,
            weight: 200_000_000,
            obs_mask: 1u64 << (i % 3),
        });
    }
    let big_graph = CsrGraph::build(11, &big_edges, &[]).expect("big chain");
    let mut big_solver = CsrSolver::new(big_graph.clone(), CsrSolverConfig::default());
    let big_defs = vec![NodeId(0), NodeId(10)];
    let (big_sol, big_out) = big_solver
        .decode_to_edges(&big_defs)
        .expect("big chain decode");
    assert_eq!(big_sol.total_weight, 2_000_000_000);
    assert_eq!(big_out.len(), 10);
    verify_decoded_edges(&big_graph, &big_defs, 2_000_000_000, &big_out);
}

#[test]
fn csr_issue31_noop_updates_sorted_set_edge_weight_and_commit_weights() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3131_C0AA);
    let (n, mut cur_edges, base_boundaries) =
        build_3d_spacetime_graph(&mut rng, 4, 4, 3, 100, 5000, true);
    let m = cur_edges.len();
    let mut graph = CsrGraph::build(n, &cur_edges, &base_boundaries).expect("graph");
    assert_eq!(graph.dirty_row_count(), 0);

    for (eid, edge) in cur_edges.iter().enumerate().take(m) {
        let w = edge.weight;
        assert_eq!(graph.set_edge_weight(eid as u32, w).expect("noop"), w);
    }
    for b in &base_boundaries {
        assert_eq!(
            graph.set_boundary_weight(b.u, b.weight).expect("noop bnd"),
            Some(b.weight)
        );
    }
    assert_eq!(graph.dirty_row_count(), 0);

    for _ in 0..120 {
        let eid = rng.random_range(0..m);
        let new_w = rng.random_range(0..=8000);
        let prev = graph
            .set_edge_weight(eid as u32, new_w)
            .expect("set edge weight");
        assert_eq!(prev, cur_edges[eid].weight);
        cur_edges[eid].weight = new_w;
        assert_eq!(graph.dirty_row_count(), 0);
    }

    let defects = sample_defects(&mut rng, n, 0.28, false);
    let fresh_graph = CsrGraph::build(n, &cur_edges, &base_boundaries).expect("fresh");
    let mut solver = CsrSolver::new(graph, CsrSolverConfig::default());
    let mut fresh_solver = CsrSolver::new(fresh_graph, CsrSolverConfig::default());

    let (sol1, cert1) = solver
        .solve_with_certificate(&defects)
        .expect("mutated graph solve");
    let sol_fresh = fresh_solver.solve(&defects).expect("fresh solve");
    assert_eq!(sol1.total_weight, sol_fresh.total_weight);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol1, &cert1).expect("cert1");

    let noop_updates: Vec<EdgeWeightUpdate> = (0..10.min(m))
        .map(|eid| EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(eid as u32),
            new_weight: cur_edges[eid].weight,
        })
        .collect();
    let (sol_noop, wstats_noop) = solver
        .reweight_and_repair_in_place(&noop_updates)
        .expect("noop repair");
    assert_eq!(sol_noop.total_weight, sol1.total_weight);
    assert_eq!(wstats_noop.violated_updates, 0);
    assert_eq!(solver.graph().dirty_row_count(), 0);
    assert_eq!(solver.weight_undo_len(), 0);

    let mut round1_updates = Vec::new();
    for (eid, edge) in cur_edges.iter_mut().enumerate().take(8.min(m)) {
        let new_w = (edge.weight + 333) % 7000;
        edge.weight = new_w;
        round1_updates.push(EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(eid as u32),
            new_weight: new_w,
        });
    }
    let (sol_r1, _ws1, cert_r1) = solver
        .reweight_and_repair_with_certificate(&defects, &round1_updates)
        .expect("round1");
    let oracle_r1 = fusion_csr_oracle(n, &cur_edges, &base_boundaries, &defects);
    assert_eq!(sol_r1.total_weight, oracle_r1);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol_r1, &cert_r1).expect("r1");
    assert!(solver.weight_undo_len() > 0);

    solver.commit_weights();
    assert_eq!(solver.weight_undo_len(), 0);
    assert_eq!(solver.graph().dirty_row_count(), 0);

    let committed_edges = cur_edges.clone();
    let edges_after_commit = solver
        .extract_current_matched_edges()
        .expect("live solution preserved across commit");
    verify_decoded_edges(solver.graph(), &defects, oracle_r1, &edges_after_commit);

    let mut round2_updates = Vec::new();
    for (eid, edge) in cur_edges.iter_mut().enumerate().take(6.min(m)) {
        let new_w = (edge.weight + 777) % 6000;
        edge.weight = new_w;
        round2_updates.push(EdgeWeightUpdate {
            target: EdgeWeightTarget::Edge(eid as u32),
            new_weight: new_w,
        });
    }
    let (sol_r2, _ws2, cert_r2) = solver
        .reweight_and_repair_with_certificate(&defects, &round2_updates)
        .expect("round2 after commit");
    let oracle_r2 = fusion_csr_oracle(n, &cur_edges, &base_boundaries, &defects);
    assert_eq!(sol_r2.total_weight, oracle_r2);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol_r2, &cert_r2).expect("r2");

    solver.revert_weights();
    assert_eq!(solver.weight_undo_len(), 0);
    assert_eq!(solver.graph().dirty_row_count(), 0);
    for (eid, e) in committed_edges.iter().enumerate() {
        assert_eq!(solver.graph().edge_weight(eid as u32), e.weight);
    }
    let (sol_rev, cert_rev) = solver
        .solve_with_certificate(&defects)
        .expect("solve at committed baseline");
    assert_eq!(sol_rev.total_weight, oracle_r1);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol_rev, &cert_rev)
        .expect("rev cert");
}

#[test]
fn csr_issue36_zero_weight_cycle_simple_path_and_obs_parity() {
    let edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 0,
            obs_mask: 0b001,
        },
        CsrEdgeInput {
            u: 1,
            v: 2,
            weight: 0,
            obs_mask: 0b000,
        },
        CsrEdgeInput {
            u: 2,
            v: 0,
            weight: 0,
            obs_mask: 0b000,
        },
        CsrEdgeInput {
            u: 0,
            v: 6,
            weight: 5,
            obs_mask: 0b000,
        },
        CsrEdgeInput {
            u: 0,
            v: 3,
            weight: 1,
            obs_mask: 0b001,
        },
        CsrEdgeInput {
            u: 3,
            v: 4,
            weight: 1,
            obs_mask: 0b000,
        },
        CsrEdgeInput {
            u: 4,
            v: 5,
            weight: 1,
            obs_mask: 0b000,
        },
        CsrEdgeInput {
            u: 5,
            v: 6,
            weight: 2,
            obs_mask: 0b000,
        },
    ];
    let boundaries = vec![
        CsrBoundaryInput {
            u: 6,
            weight: 3,
            obs_mask: 0b010,
        },
        CsrBoundaryInput {
            u: 2,
            weight: 8,
            obs_mask: 0b100,
        },
    ];
    let graph = CsrGraph::build(7, &edges, &boundaries).expect("zero-cycle graph");
    let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());

    for defects in [vec![NodeId(0), NodeId(6)], vec![NodeId(0)], vec![NodeId(1), NodeId(6)]] {
        let oracle_w = fusion_csr_oracle(7, &edges, &boundaries, &defects);
        let (sol, matched_edges) = solver
            .decode_to_edges(&defects)
            .expect("decode with zero-weight cycle");
        assert_eq!(sol.total_weight, oracle_w);
        verify_decoded_edges(&graph, &defects, oracle_w, &matched_edges);

        let mut used_edges = HashSet::new();
        let mut deg = vec![0u32; 7];
        let mut obs_xor = 0u64;
        for &me in &matched_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => {
                    assert!(
                        used_edges.insert(eid),
                        "duplicate canceling edge {} emitted",
                        eid
                    );
                    let (eu, ev) = graph.edge_endpoints(eid);
                    deg[eu as usize] += 1;
                    deg[ev as usize] += 1;
                    obs_xor ^= graph.edge_obs_mask(eid);
                }
                CsrMatchedEdge::Boundary(u) => {
                    deg[u as usize] += 1;
                    obs_xor ^= graph.boundary_obs_mask(u);
                }
            }
        }
        assert_eq!(obs_xor, sol.obs_mask);
        for d in deg {
            assert!(d <= 2, "non-simple walk vertex degree {}", d);
        }
    }

    let mut rng = ChaCha8Rng::seed_from_u64(0x3636_0000);
    let (n, z_edges, z_bnd) = build_3d_spacetime_graph(&mut rng, 4, 4, 2, 0, 2, true);
    let z_graph = CsrGraph::build(n, &z_edges, &z_bnd).expect("zero 3d");
    let mut z_solver = CsrSolver::new(z_graph.clone(), CsrSolverConfig::default());
    for _ in 0..30 {
        let defs = sample_defects(&mut rng, n, 0.35, false);
        let oracle_w = fusion_csr_oracle(n, &z_edges, &z_bnd, &defs);
        let (sol, out_edges) = z_solver.decode_to_edges(&defs).expect("zero 3d decode");
        assert_eq!(sol.total_weight, oracle_w);
        verify_decoded_edges(&z_graph, &defs, oracle_w, &out_edges);
        let mut obs_xor = 0u64;
        for &me in &out_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => obs_xor ^= z_graph.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => obs_xor ^= z_graph.boundary_obs_mask(u),
            }
        }
        assert_eq!(obs_xor, sol.obs_mask);
    }
}

#[test]
fn csr_issue27_and_issue37_deep_nested_blossoms_and_multi_tree_augment() {
    let mut edges = Vec::new();
    let levels = 8u32;
    let total_nodes = 1 + 2 * levels + 1;
    edges.push(CsrEdgeInput {
        u: 0,
        v: 1,
        weight: 2,
        obs_mask: 1,
    });
    edges.push(CsrEdgeInput {
        u: 1,
        v: 2,
        weight: 2,
        obs_mask: 2,
    });
    edges.push(CsrEdgeInput {
        u: 0,
        v: 2,
        weight: 2,
        obs_mask: 4,
    });
    for lvl in 1..levels {
        let prev_a = 2 * lvl - 1;
        let prev_b = 2 * lvl;
        let cur_a = 2 * lvl + 1;
        let cur_b = 2 * lvl + 2;
        let w = 2 + lvl * 2;
        edges.push(CsrEdgeInput {
            u: prev_a,
            v: cur_a,
            weight: w,
            obs_mask: 1u64 << (lvl % 4),
        });
        edges.push(CsrEdgeInput {
            u: prev_b,
            v: cur_b,
            weight: w,
            obs_mask: 1u64 << ((lvl + 1) % 4),
        });
        edges.push(CsrEdgeInput {
            u: cur_a,
            v: cur_b,
            weight: 2,
            obs_mask: 1u64 << ((lvl + 2) % 4),
        });
    }
    let exit_node = total_nodes - 1;
    edges.push(CsrEdgeInput {
        u: 2 * levels,
        v: exit_node,
        weight: 40,
        obs_mask: 8,
    });

    let graph = CsrGraph::build(total_nodes, &edges, &[]).expect("nested blossom graph");
    let defects: Vec<NodeId> = (0..total_nodes).map(NodeId).collect();
    let oracle_w = fusion_csr_oracle(total_nodes, &edges, &[], &defects);

    for enable_prematch in [false, true] {
        let mut solver = CsrSolver::new(
            graph.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: enable_prematch,
                verify_certificate_debug: true,
            },
        );
        let (sol, cert) = solver
            .solve_with_certificate(&defects)
            .expect("nested blossom solve");
        assert_eq!(sol.total_weight, oracle_w);
        if !enable_prematch {
            assert!(cert.blossom_duals.len() >= 4);
        }
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &cert).expect("nested cert");

        let (sol_e, matched_edges) = solver.decode_to_edges(&defects).expect("nested edges");
        assert_eq!(sol_e.total_weight, oracle_w);
        verify_decoded_edges(&graph, &defects, oracle_w, &matched_edges);
    }
}

#[test]
fn csr_issue36_zero_radius_leaf_shrink_cut_vertex_counterexamples() {
    let edges_8 = vec![
        CsrEdgeInput {
            u: 6,
            v: 0,
            weight: 2,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 0,
            v: 3,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 3,
            v: 7,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 3,
            v: 7,
            weight: 0,
            obs_mask: 1,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 4,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 2,
            v: 4,
            weight: 10,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 5,
            v: 2,
            weight: 11,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 1,
            v: 3,
            weight: 15,
            obs_mask: 0,
        },
    ];
    let boundaries_8 = vec![
        CsrBoundaryInput {
            u: 4,
            weight: 9,
            obs_mask: 0,
        },
        CsrBoundaryInput {
            u: 7,
            weight: 2,
            obs_mask: 0,
        },
    ];
    let defects_8 = vec![
        NodeId(1),
        NodeId(2),
        NodeId(4),
        NodeId(5),
        NodeId(6),
        NodeId(7),
    ];
    let g8 = CsrGraph::build(8, &edges_8, &boundaries_8).expect("g8");
    let edges_8_simple: Vec<CsrEdgeInput> = edges_8
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != 3)
        .map(|(_, &e)| e)
        .collect();
    let oracle_8 = fusion_csr_oracle(8, &edges_8_simple, &boundaries_8, &defects_8);

    let mut saw_obs1_pair = false;
    for enable_prematch in [false, true] {
        let mut solver = CsrSolver::new(
            g8.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: enable_prematch,
                verify_certificate_debug: true,
            },
        );
        let (sol, cert) = solver
            .solve_with_certificate(&defects_8)
            .expect("solve g8");
        assert_eq!(sol.total_weight, oracle_8);
        if sol.obs_mask == 1 {
            saw_obs1_pair = true;
        }
        verify_csr_primal_dual_certificate(&g8, &defects_8, &sol, &cert).expect("cert g8");

        let cur_edges = solver
            .extract_current_matched_edges()
            .expect("extract current g8");
        verify_decoded_edges(&g8, &defects_8, oracle_8, &cur_edges);
        let mut cur_obs = 0u64;
        for &me in &cur_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => cur_obs ^= g8.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => cur_obs ^= g8.boundary_obs_mask(u),
            }
        }
        assert_eq!(cur_obs, sol.obs_mask);

        let (sol_d, dec_edges) = solver.decode_to_edges(&defects_8).expect("decode g8");
        assert_eq!(sol_d.total_weight, oracle_8);
        verify_decoded_edges(&g8, &defects_8, oracle_8, &dec_edges);
        let mut dec_obs = 0u64;
        for &me in &dec_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => dec_obs ^= g8.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => dec_obs ^= g8.boundary_obs_mask(u),
            }
        }
        assert_eq!(dec_obs, sol_d.obs_mask);
    }
    assert!(saw_obs1_pair);

    let edges_12 = vec![
        CsrEdgeInput {
            u: 6,
            v: 0,
            weight: 2,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 0,
            v: 3,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 3,
            v: 7,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 7,
            v: 8,
            weight: 0,
            obs_mask: 1,
        },
        CsrEdgeInput {
            u: 8,
            v: 3,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 4,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 2,
            v: 4,
            weight: 10,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 5,
            v: 2,
            weight: 11,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 1,
            v: 3,
            weight: 15,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 9,
            v: 10,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 10,
            v: 11,
            weight: 0,
            obs_mask: 1,
        },
        CsrEdgeInput {
            u: 11,
            v: 9,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 9,
            v: 3,
            weight: 0,
            obs_mask: 0,
        },
    ];
    let boundaries_12 = vec![
        CsrBoundaryInput {
            u: 4,
            weight: 9,
            obs_mask: 0,
        },
        CsrBoundaryInput {
            u: 7,
            weight: 2,
            obs_mask: 0,
        },
    ];
    let g12 = CsrGraph::build(12, &edges_12, &boundaries_12).expect("g12");
    let oracle_12 = fusion_csr_oracle(12, &edges_12, &boundaries_12, &defects_8);
    for enable_prematch in [false, true] {
        let mut solver = CsrSolver::new(
            g12.clone(),
            CsrSolverConfig {
                enable_min_edge_prematch: enable_prematch,
                verify_certificate_debug: true,
            },
        );
        let (sol, cert) = solver
            .solve_with_certificate(&defects_8)
            .expect("solve g12");
        assert_eq!(sol.total_weight, oracle_12);
        verify_csr_primal_dual_certificate(&g12, &defects_8, &sol, &cert).expect("cert g12");

        let (sol_d, dec_edges) = solver.decode_to_edges(&defects_8).expect("decode g12");
        assert_eq!(sol_d.total_weight, oracle_12);
        verify_decoded_edges(&g12, &defects_8, oracle_12, &dec_edges);
        let mut dec_obs = 0u64;
        for &me in &dec_edges {
            match me {
                CsrMatchedEdge::Edge(eid) => dec_obs ^= g12.edge_obs_mask(eid),
                CsrMatchedEdge::Boundary(u) => dec_obs ^= g12.boundary_obs_mask(u),
            }
        }
        assert_eq!(dec_obs, sol_d.obs_mask);
    }
}

#[test]
fn csr_issue28_large_d_small_live_blossoms_keeps_dfs_stack_small() {
    let n_far_pairs = 1000u32;
    let gadget_base = n_far_pairs * 2;
    let total_nodes = gadget_base + 8;
    let mut edges = Vec::new();
    let mut defects = Vec::new();
    for p in 0..n_far_pairs {
        let u = p * 2;
        let v = u + 1;
        edges.push(CsrEdgeInput {
            u,
            v,
            weight: 4,
            obs_mask: u64::from(p & 1),
        });
        defects.push(NodeId(u));
        defects.push(NodeId(v));
    }

    let g0 = gadget_base;
    let gadget_edges = [
        (g0, g0 + 1, 2u32, 1u64),
        (g0 + 1, g0 + 2, 2, 0),
        (g0 + 2, g0, 2, 0),
        (g0 + 2, g0 + 3, 20, 1),
        (g0 + 3, g0 + 4, 2, 0),
        (g0 + 4, g0 + 5, 2, 1),
        (g0 + 5, g0 + 3, 2, 0),
        (g0 + 5, g0 + 6, 10, 0),
        (g0 + 6, g0 + 7, 2, 1),
        (g0 + 7, g0, 14, 0),
    ];
    let gadget_edge_start = edges.len();
    for &(u, v, w, obs) in &gadget_edges {
        edges.push(CsrEdgeInput {
            u,
            v,
            weight: w,
            obs_mask: obs,
        });
    }
    for k in 0..8u32 {
        defects.push(NodeId(g0 + k));
    }

    let graph = CsrGraph::build(total_nodes, &edges, &[]).expect("large-D graph");
    let mut solver = CsrSolver::new(
        graph,
        CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: true,
        },
    );
    let mut cur_edges = edges;
    let sol0 = solver.solve(&defects).expect("base large-D solve");
    let mut total_blossoms = u64::from(sol0.stats.blossoms_created);
    let mut compactions = 0u32;
    let mut prev_regions = solver.arena_region_len();

    for round in 0..140usize {
        let e_bridge = gadget_edge_start + 3;
        let e_exit = gadget_edge_start + 7;
        let e_tri = gadget_edge_start + (round % 3);
        let w_bridge = if round % 2 == 0 { 1 } else { 20 };
        let w_exit = if round % 3 == 0 { 1 } else { 12 };
        let w_tri = if round % 4 == 0 { 8 } else { 2 };
        cur_edges[e_bridge].weight = w_bridge;
        cur_edges[e_exit].weight = w_exit;
        cur_edges[e_tri].weight = w_tri;

        let updates = vec![
            EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(e_bridge as u32),
                new_weight: w_bridge,
            },
            EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(e_exit as u32),
                new_weight: w_exit,
            },
            EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(e_tri as u32),
                new_weight: w_tri,
            },
        ];

        let (w_obs, _obs, wstats) = solver
            .reweight_and_repair_obs_in_place(&updates)
            .expect("large-D repair");
        total_blossoms += u64::from(wstats.repair_blossoms_created);
        let cur_regions = solver.arena_region_len();
        if cur_regions < prev_regions {
            compactions += 1;
        }
        prev_regions = cur_regions;

        if round % 35 == 34 {
            let (sol_c, _ws_c, cert_c) = solver
                .reweight_and_repair_with_certificate(&defects, &[])
                .expect("cert check");
            assert_eq!(sol_c.total_weight, w_obs);
            let oracle_w = fusion_csr_oracle(total_nodes, &cur_edges, &[], &defects);
            assert_eq!(w_obs, oracle_w);
            verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol_c, &cert_c)
                .expect("large-D cert valid");
            solver.commit_weights();
        }
    }

    assert!(total_blossoms >= 100);
    assert!(compactions >= 1);
    assert!(
        solver.arena_dfs_stack_capacity() < 512,
        "dfs_stack bloated to {} for D={}",
        solver.arena_dfs_stack_capacity(),
        defects.len()
    );
    assert!(solver.arena_region_len() < defects.len() + 100);
}

#[test]
fn csr_issue28_large_cycle_pool_compaction_and_capacity_bound() {
    let cycle_len = 51u32;
    let exit_node = cycle_len;
    let total_nodes = cycle_len + 1;
    let mut edges = Vec::new();
    for i in 0..cycle_len {
        let j = (i + 1) % cycle_len;
        edges.push(CsrEdgeInput {
            u: i,
            v: j,
            weight: 2,
            obs_mask: u64::from(i == 0),
        });
    }
    let exit_eid = edges.len() as u32;
    edges.push(CsrEdgeInput {
        u: 0,
        v: exit_node,
        weight: 60,
        obs_mask: 1,
    });

    let defects: Vec<NodeId> = (0..total_nodes).map(NodeId).collect();
    let graph = CsrGraph::build(total_nodes, &edges, &[]).expect("large cycle");
    let mut solver = CsrSolver::new(
        graph,
        CsrSolverConfig {
            enable_min_edge_prematch: false,
            verify_certificate_debug: true,
        },
    );
    let mut cur_edges = edges;
    let (sol0, cert0) = solver
        .solve_with_certificate(&defects)
        .expect("initial cycle solve");
    let oracle0 = fusion_csr_oracle(total_nodes, &cur_edges, &[], &defects);
    assert_eq!(sol0.total_weight, oracle0);
    verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol0, &cert0).expect("cert0");

    let mut total_blossoms = u64::from(sol0.stats.blossoms_created);
    let mut max_pool_len = solver.arena_blossom_pool_len();
    let mut pool_compactions = 0u32;
    let mut prev_pool_len = max_pool_len;

    for round in 0..30usize {
        let w_exit = if round % 2 == 0 { 1 } else { 60 };
        let w_mid = if round % 2 == 0 { 2 } else { 4 };
        cur_edges[exit_eid as usize].weight = w_exit;
        cur_edges[25].weight = w_mid;

        let updates = vec![
            EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(exit_eid),
                new_weight: w_exit,
            },
            EdgeWeightUpdate {
                target: EdgeWeightTarget::Edge(25),
                new_weight: w_mid,
            },
        ];

        let (sol, wstats, cert) = solver
            .reweight_and_repair_with_certificate(&defects, &updates)
            .expect("cycle repair");
        let oracle_w = fusion_csr_oracle(total_nodes, &cur_edges, &[], &defects);
        assert_eq!(sol.total_weight, oracle_w);
        verify_csr_primal_dual_certificate(solver.graph(), &defects, &sol, &cert)
            .expect("cycle cert");
        total_blossoms += u64::from(wstats.repair_blossoms_created);

        let cur_pool = solver.arena_blossom_pool_len();
        if cur_pool < prev_pool_len {
            pool_compactions += 1;
        }
        prev_pool_len = cur_pool;
        max_pool_len = max_pool_len.max(cur_pool);
    }

    assert!(total_blossoms >= 12);
    assert!(
        pool_compactions >= 1,
        "expected dead_pool_entries compaction on large cycles"
    );
    assert!(max_pool_len < 1024);
    assert!(solver.arena_blossom_pool_capacity() <= 8192);
}
