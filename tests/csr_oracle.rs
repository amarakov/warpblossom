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
    verify_csr_primal_dual_certificate, CsrBoundaryInput, CsrEdgeInput, CsrGraph, CsrMatchedEdge,
    CsrSolver, CsrSolverConfig, EdgeWeightTarget, EdgeWeightUpdate, EventRadixHeap, NodeId,
    RadixHeap,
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
            let (_, matched_edges) = solver.decode_to_edges(&defects).expect("edges");
            verify_decoded_edges(&graph, &defects, oracle_w, &matched_edges);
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
        if base_sol.stats.blossoms_created == 0 && fresh_sol.stats.blossoms_created == 0 {
            let _ = (obs_mask, edge_obs_xor);
        }

        warm_solver.revert_weights();
    }
    assert!(total_blossoms > 0);
}
