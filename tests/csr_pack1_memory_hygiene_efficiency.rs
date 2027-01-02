use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use warpblossom::{
    CsrBatchDecoder, CsrBoundaryInput, CsrEdgeInput, CsrGraph, CsrMatchedEdge, CsrSolver,
    CsrSolverConfig, EdgeWeightTarget, EdgeWeightUpdate, NodeId, WarpError,
};

fn build_grid_csr(nx: u32, ny: u32, obs_bits: u64) -> (CsrGraph, Vec<CsrEdgeInput>, Vec<CsrBoundaryInput>) {
    let mut edges = Vec::new();
    let mut boundaries = Vec::new();
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            if x + 1 < nx {
                let obs = if obs_bits == 1 {
                    u64::from(x & 1)
                } else {
                    1u64 << ((x + y) % 5)
                };
                edges.push(CsrEdgeInput {
                    u,
                    v: u + 1,
                    weight: 2 + ((x + y) % 3),
                    obs_mask: obs,
                });
            }
            if y + 1 < ny {
                let obs = if obs_bits == 1 {
                    u64::from(y & 1)
                } else {
                    (1u64 << ((x + 2 * y) % 5)) | 1
                };
                edges.push(CsrEdgeInput {
                    u,
                    v: u + nx,
                    weight: 2 + ((x * 2 + y) % 3),
                    obs_mask: obs,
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
    let g = CsrGraph::build(nx * ny, &edges, &boundaries).expect("grid csr");
    (g, edges, boundaries)
}

fn pack_shots(n: usize, shots: &[Vec<NodeId>]) -> (Vec<u8>, usize) {
    let stride = n.div_ceil(8);
    let mut buf = vec![0u8; shots.len() * stride];
    for (si, defs) in shots.iter().enumerate() {
        let base = si * stride;
        for &d in defs {
            let idx = d.index();
            buf[base + (idx >> 3)] |= 1u8 << (idx & 7);
        }
    }
    (buf, stride)
}

#[test]
fn issue69_one_bit_obs_uses_packed_bitset_and_multibit_uses_vec_u64() {
    let (g1, edges1, _) = build_grid_csr(12, 12, 1);
    let (obs_cap1, bits_cap1, inline1) = g1.debug_edge_obs_capacities();
    assert!(inline1);
    assert_eq!(obs_cap1, 0);
    assert!(bits_cap1 >= edges1.len().div_ceil(64));
    for (eid, e) in edges1.iter().enumerate() {
        assert_eq!(g1.edge_obs_mask(eid as u32), e.obs_mask);
    }

    let (gm, edgesm, _) = build_grid_csr(12, 12, 5);
    let (obs_capm, bits_capm, inlinem) = gm.debug_edge_obs_capacities();
    assert!(!inlinem);
    assert_eq!(bits_capm, 0);
    assert!(obs_capm >= edgesm.len());
    for (eid, e) in edgesm.iter().enumerate() {
        assert_eq!(gm.edge_obs_mask(eid as u32), e.obs_mask);
    }

    let defs = vec![NodeId(1), NodeId(5), NodeId(17), NodeId(29), NodeId(61), NodeId(88)];
    let mut s1 = CsrSolver::new(g1, CsrSolverConfig::default());
    let (sol1, edges_out1) = s1.decode_to_edges(&defs).expect("decode 1bit");
    let mut xor1 = 0u64;
    for me in &edges_out1 {
        match *me {
            CsrMatchedEdge::Edge(eid) => xor1 ^= s1.graph().edge_obs_mask(eid),
            CsrMatchedEdge::Boundary(u) => xor1 ^= s1.graph().boundary_obs_mask(u),
        }
    }
    assert_eq!(xor1, sol1.obs_mask);

    let mut sm = CsrSolver::new(gm, CsrSolverConfig::default());
    let (solm, edges_outm) = sm.decode_to_edges(&defs).expect("decode multibit");
    let mut xorm = 0u64;
    for me in &edges_outm {
        match *me {
            CsrMatchedEdge::Edge(eid) => xorm ^= sm.graph().edge_obs_mask(eid),
            CsrMatchedEdge::Boundary(u) => xorm ^= sm.graph().boundary_obs_mask(u),
        }
    }
    assert_eq!(xorm, solm.obs_mask);
}

#[test]
fn issue72_batch_decoder_eviction_lazy_reinit_shrink_and_budget() {
    let (graph, _, _) = build_grid_csr(32, 32, 1);
    let n = graph.num_nodes() as usize;
    let shots: Vec<Vec<NodeId>> = (0..128)
        .map(|s| {
            let b = (s * 7) % 800;
            vec![
                NodeId(b),
                NodeId(b + 3),
                NodeId(b + 37),
                NodeId(b + 71),
                NodeId(b + 111),
                NodeId(b + 150),
            ]
        })
        .collect();
    let (packed, stride) = pack_shots(n, &shots);

    let mut dec = CsrBatchDecoder::new(graph.clone(), 4).expect("dec");
    let ref_out = dec.decode_batch_bitpacked(&packed, stride).expect("batch 1");
    let alloc_1 = dec.allocated_worker_arenas();
    assert!(alloc_1 >= 2, "expected multiple workers allocated, got {}", alloc_1);
    let bytes_multi = dec.retained_worker_bytes();
    assert!(bytes_multi > 0);

    dec.release_idle_workers(1);
    assert_eq!(dec.allocated_worker_arenas(), 1);
    assert!(dec.retained_worker_bytes() < bytes_multi);

    let after_reinit = dec.decode_batch_bitpacked(&packed, stride).expect("batch 2");
    assert_eq!(after_reinit, ref_out);
    assert!(dec.allocated_worker_arenas() >= 2);

    dec.set_max_retained_workers(Some(1));
    assert_eq!(dec.allocated_worker_arenas(), 1);
    let after_capped = dec.decode_batch_bitpacked(&packed, stride).expect("batch 3");
    assert_eq!(after_capped, ref_out);
    assert_eq!(dec.allocated_worker_arenas(), 1);

    let mut dec_budget = CsrBatchDecoder::new(graph, 4)
        .expect("dec budget")
        .with_memory_budget_bytes(Some(1));
    let out_budget = dec_budget
        .decode_batch_bitpacked(&packed, stride)
        .expect("batch budget");
    assert_eq!(out_budget, ref_out);
    assert_eq!(dec_budget.allocated_worker_arenas(), 1);
    dec_budget.shrink_to_fit();
    assert_eq!(dec_budget.allocated_worker_arenas(), 1);
    assert_eq!(dec_budget.max_worker_capacities(), (0, 0, 0));
    let out_after_shrink = dec_budget
        .decode_batch_bitpacked(&packed, stride)
        .expect("batch after shrink");
    assert_eq!(out_after_shrink, ref_out);
}

#[test]
fn issue70_defect_scratch_trims_on_ok_and_err_paths() {
    let n = 20_000usize;
    let mut edges = Vec::with_capacity(n - 1);
    for u in 0..(n as u32 - 1) {
        edges.push(CsrEdgeInput {
            u,
            v: u + 1,
            weight: 1,
            obs_mask: u64::from(u & 1),
        });
    }
    let graph = CsrGraph::build(n as u32, &edges, &[]).expect("chain");
    let mut solver = CsrSolver::new(graph, CsrSolverConfig::default());

    let mut dense_ok = vec![0u8; n];
    for slot in dense_ok.iter_mut().take(18_000) {
        *slot = 1;
    }
    let _ = solver
        .solve_weight_and_obs_dense_u8(&dense_ok)
        .expect("dense ok");
    assert!(solver.debug_defect_scratch_capacity() >= 18_000);

    let mut dense_odd_small = vec![0u8; n];
    dense_odd_small[0] = 1;
    dense_odd_small[1] = 1;
    dense_odd_small[2] = 1;
    assert_eq!(
        solver.solve_weight_and_obs_dense_u8(&dense_odd_small),
        Err(WarpError::OddDefectCount)
    );
    assert!(
        solver.debug_defect_scratch_capacity() <= 4_096,
        "expected defect_scratch shrink on small Err, got {}",
        solver.debug_defect_scratch_capacity()
    );

    let _ = solver
        .solve_weight_and_obs_dense_u8(&dense_ok)
        .expect("dense burst 2");
    assert!(solver.debug_defect_scratch_capacity() >= 18_000);
    let oversized = vec![0u8; n + 1];
    assert_eq!(
        solver.solve_weight_and_obs_dense_u8(&oversized),
        Err(WarpError::OutOfBoundsNode)
    );
    assert!(
        solver.debug_defect_scratch_capacity() <= 4_096,
        "expected defect_scratch shrink on oversized Err, got {}",
        solver.debug_defect_scratch_capacity()
    );

    let _ = solver
        .solve_weight_and_obs_dense_u8(&dense_ok)
        .expect("dense burst 3");
    assert!(solver.debug_defect_scratch_capacity() >= 18_000);
    let mut packed_odd_small = vec![0u8; n.div_ceil(8)];
    packed_odd_small[0] = 0b111;
    assert_eq!(
        solver.solve_weight_and_obs_bitpacked(&packed_odd_small),
        Err(WarpError::OddDefectCount)
    );
    assert!(
        solver.debug_defect_scratch_capacity() <= 4_096,
        "expected defect_scratch shrink on bitpacked Err, got {}",
        solver.debug_defect_scratch_capacity()
    );

    let mut packed_oob = vec![0u8; n.div_ceil(8) + 1];
    packed_oob[n.div_ceil(8)] = 1;
    assert_eq!(
        solver.solve_weight_and_obs_bitpacked(&packed_oob),
        Err(WarpError::OutOfBoundsNode)
    );
    assert!(solver.debug_defect_scratch_capacity() <= 4_096);

    let mut packed_small = vec![0u8; n.div_ceil(8)];
    packed_small[0] = 0b11;
    let (w, _) = solver
        .solve_weight_and_obs_bitpacked(&packed_small)
        .expect("packed small");
    assert_eq!(w, 1);
}

#[test]
fn issue77_repair_out_of_order_defects_and_prematch_high_degree_and_gf2_obs() {
    let mut edges = Vec::new();
    let hub = 0u32;
    for k in 1..=20u32 {
        edges.push(CsrEdgeInput {
            u: hub,
            v: k,
            weight: 10,
            obs_mask: u64::from(k & 1),
        });
    }
    for k in 1..=19u32 {
        edges.push(CsrEdgeInput {
            u: k,
            v: k + 1,
            weight: 2,
            obs_mask: 0,
        });
    }
    edges.push(CsrEdgeInput {
        u: 20,
        v: 1,
        weight: 2,
        obs_mask: 0b10,
    });
    edges.push(CsrEdgeInput {
        u: 5,
        v: 6,
        weight: 2,
        obs_mask: 0b100,
    });

    let g = CsrGraph::build(21, &edges, &[]).expect("hub graph");
    let mut solver = CsrSolver::new(g.clone(), CsrSolverConfig::default());
    let defs: Vec<NodeId> = (0..20u32).map(NodeId).collect();
    let (sol, cert) = solver.solve_with_certificate(&defs).expect("solve cert");
    assert_eq!(sol.dual_objective_2x as u64, sol.total_weight * 2);
    assert!(!cert.node_duals_2x.is_empty());

    let mut rng = ChaCha8Rng::seed_from_u64(0x77_00_01);
    let mut reversed_defs = defs.clone();
    reversed_defs.reverse();
    let updates = [EdgeWeightUpdate {
        target: EdgeWeightTarget::Edge(0),
        new_weight: 1 + rng.random_range(0..4),
    }];
    let (rsol, _, rcert) = solver
        .reweight_and_repair_with_certificate(&reversed_defs, &updates)
        .expect("repair with reversed defects");
    assert_eq!(rsol.dual_objective_2x as u64, rsol.total_weight * 2);
    assert_eq!(rcert.node_duals_2x.len(), 21);

    let mut dup_defs = reversed_defs;
    dup_defs[1] = dup_defs[0];
    assert_eq!(
        solver.reweight_and_repair_with_certificate(&dup_defs, &updates),
        Err(WarpError::DuplicateDefect)
    );

    let (_, extracted) = solver.decode_to_edges(&defs).expect("decode edges");
    let mut xor_obs = 0u64;
    for me in extracted {
        if let CsrMatchedEdge::Edge(eid) = me {
            xor_obs ^= g.edge_obs_mask(eid);
        }
    }
    let (sol_check, _) = solver.solve_with_certificate(&defs).expect("solve check");
    assert_eq!(xor_obs, sol_check.obs_mask);
}
