use warpblossom::certificate::verify_primal_dual_certificate;
use warpblossom::csr::{
    verify_csr_primal_dual_certificate, CsrBoundaryInput, CsrDualCertificate, CsrEdgeInput,
    CsrGraph, CsrMatchedEdge, CsrMatchedPair, CsrMatchingSolution, CsrSolveStats, CsrSolver,
    CsrSolverConfig,
};
use warpblossom::grid::{ImplicitGrid, DIR_BOUNDARY, DIR_LEFT, DIR_RIGHT};
use warpblossom::types::{
    BlossomDualEntry, BlossomId, BoundaryMode, GridEdgeWeights, MatchedPair, MatchingSolution,
    NodeId, SolveStats, SolverConfig, Topology, WarpError, WeightMode,
};
use warpblossom::WarpBlossomSolver;

fn build_deep_planar_chain(
    k: usize,
) -> (
    ImplicitGrid,
    WeightMode,
    GridEdgeWeights,
    Vec<NodeId>,
    MatchingSolution,
    warpblossom::types::DualCertificate,
) {
    let n_nodes = 2 * k + 2;
    let w = n_nodes as u32;
    let topo = Topology::PlanarGrid2D {
        width: w,
        height: 1,
        boundary_mode: BoundaryMode::Free,
    };
    let grid = ImplicitGrid::new(topo).expect("grid");
    let z_each = 2u32;
    let y_each = 2i32;
    let w_cross = (k as u16) + 2;
    let w_sep = w_cross + 100;
    let mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: w_sep,
    };
    let mut horizontal = vec![w_sep; n_nodes - 1];
    horizontal[0] = w_cross;
    horizontal[1] = 2;
    for j in 0..k {
        horizontal[2 * j + 2] = 2;
    }
    let ew = GridEdgeWeights {
        horizontal,
        vertical: Vec::new(),
    };

    let defects: Vec<NodeId> = (0..n_nodes as u32).map(NodeId).collect();
    let mut pairs = Vec::with_capacity(k + 1);
    pairs.push(MatchedPair {
        u: NodeId(0),
        v: Some(NodeId(1)),
        weight: (k as u32) + 2,
        torus_crossing: [false, false],
    });
    for i in 1..=k {
        pairs.push(MatchedPair {
            u: NodeId((2 * i) as u32),
            v: Some(NodeId((2 * i + 1) as u32)),
            weight: 2,
            torus_crossing: [false, false],
        });
    }
    let total_weight = pairs.iter().map(|p| u64::from(p.weight)).sum::<u64>();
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
        let direct_member_nodes = if j == 0 {
            vec![NodeId(1), NodeId(2), NodeId(3)]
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
    let cert = warpblossom::types::DualCertificate {
        node_duals_2x: vec![y_each; n_nodes],
        blossom_duals,
        primal_weight: total_weight,
        dual_objective_2x,
        pair_step_witnesses: None,
    };
    (grid, mode, ew, defects, sol, cert)
}

#[test]
fn depth_5000_laminar_chain_is_linear_memory_and_catches_all_tampers() {
    let k = 5000usize;
    let (grid, mode, ew, defects, sol, cert) = build_deep_planar_chain(k);

    let total_direct_members: usize = cert
        .blossom_duals
        .iter()
        .map(|b| b.direct_member_nodes.len())
        .sum();
    assert_eq!(total_direct_members, 2 * k + 1);
    assert!(total_direct_members <= defects.len());

    verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &cert)
        .expect("depth 5000 chain verifies");

    let mut dup_same = cert.clone();
    dup_same.blossom_duals[0].direct_member_nodes.push(NodeId(1));
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &dup_same),
        Err(WarpError::CertificateInvalid)
    );

    let mut dup_cross = cert.clone();
    dup_cross.blossom_duals[k / 2]
        .direct_member_nodes
        .push(NodeId(1));
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &dup_cross),
        Err(WarpError::CertificateInvalid)
    );

    let mut oob_member = cert.clone();
    oob_member.blossom_duals[0].direct_member_nodes[0] = NodeId((2 * k + 10) as u32);
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &oob_member),
        Err(WarpError::CertificateInvalid)
    );

    let mut even_blossom = cert.clone();
    even_blossom.blossom_duals[0].direct_member_nodes.pop();
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &even_blossom),
        Err(WarpError::CertificateInvalid)
    );

    let mut size1_blossom = cert.clone();
    size1_blossom.blossom_duals[0].direct_member_nodes.pop();
    size1_blossom.blossom_duals[0].direct_member_nodes.pop();
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &size1_blossom),
        Err(WarpError::CertificateInvalid)
    );

    let mut cyclic = cert.clone();
    cyclic.blossom_duals[k - 1].parent = BlossomId(0);
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &cyclic),
        Err(WarpError::CertificateInvalid)
    );

    let mut self_parent = cert.clone();
    self_parent.blossom_duals[3].parent = BlossomId(3);
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &self_parent),
        Err(WarpError::CertificateInvalid)
    );

    let mut dangling_parent = cert.clone();
    dangling_parent.blossom_duals[k - 1].parent = BlossomId(99_999);
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &dangling_parent),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_obj = cert.clone();
    bad_obj.dual_objective_2x += 2;
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &bad_obj),
        Err(WarpError::CertificateInvalid)
    );

    let mut untight = cert.clone();
    untight.node_duals_2x[0] += 2;
    untight.node_duals_2x[2] -= 2;
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &untight),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_moat = cert.clone();
    bad_moat.node_duals_2x[2] = 4;
    bad_moat.node_duals_2x[3] = 0;
    assert_eq!(
        verify_primal_dual_certificate(&grid, mode, &defects, Some(&ew), &sol, &bad_moat),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_non_defect = cert.clone();
    let defects_gap: Vec<NodeId> = (0..(2 * k + 1) as u32).map(NodeId).collect();
    let topo_odd = Topology::PlanarGrid2D {
        width: (2 * k + 2) as u32,
        height: 1,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let grid_odd = ImplicitGrid::new(topo_odd).expect("grid odd");
    bad_non_defect.blossom_duals[0].direct_member_nodes[0] = NodeId((2 * k + 1) as u32);
    assert_eq!(
        verify_primal_dual_certificate(
            &grid_odd,
            mode,
            &defects_gap,
            Some(&ew),
            &sol,
            &bad_non_defect
        ),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn csr_deep_laminar_chain_and_i32_z_guard() {
    let k = 400usize;
    let n_nodes = 2 * k + 2;
    let w_cross = (k as u32) + 2;
    let w_sep = w_cross + 100;
    let mut edges = Vec::with_capacity(n_nodes - 1);
    edges.push(CsrEdgeInput {
        u: 0,
        v: 1,
        weight: w_cross,
        obs_mask: 0,
    });
    edges.push(CsrEdgeInput {
        u: 1,
        v: 2,
        weight: 2,
        obs_mask: 0,
    });
    for j in 0..k {
        edges.push(CsrEdgeInput {
            u: (2 * j + 2) as u32,
            v: (2 * j + 3) as u32,
            weight: 2,
            obs_mask: 0,
        });
        if j + 1 < k {
            edges.push(CsrEdgeInput {
                u: (2 * j + 3) as u32,
                v: (2 * j + 4) as u32,
                weight: w_sep,
                obs_mask: 0,
            });
        }
    }
    let graph = CsrGraph::build(n_nodes as u32, &edges, &[]).expect("csr graph");
    let defects: Vec<NodeId> = (0..n_nodes as u32).map(NodeId).collect();
    let mut pairs = Vec::with_capacity(k + 1);
    pairs.push(CsrMatchedPair {
        u: NodeId(0),
        v: Some(NodeId(1)),
        weight: (k as u32) + 2,
        obs_mask: 0,
    });
    for i in 1..=k {
        pairs.push(CsrMatchedPair {
            u: NodeId((2 * i) as u32),
            v: Some(NodeId((2 * i + 1) as u32)),
            weight: 2,
            obs_mask: 0,
        });
    }
    let total_weight = pairs.iter().map(|p| u64::from(p.weight)).sum::<u64>();
    let dual_objective_2x = (total_weight as i64) * 2;
    let sol = CsrMatchingSolution {
        total_weight,
        dual_objective_2x,
        obs_mask: 0,
        pairs,
        stats: CsrSolveStats::default(),
    };
    let mut blossom_duals = Vec::with_capacity(k);
    for j in 0..k {
        let parent = if j + 1 < k {
            BlossomId((j + 1) as u32)
        } else {
            BlossomId::NONE
        };
        let direct_member_nodes = if j == 0 {
            vec![NodeId(1), NodeId(2), NodeId(3)]
        } else {
            vec![NodeId((2 * j + 2) as u32), NodeId((2 * j + 3) as u32)]
        };
        blossom_duals.push(BlossomDualEntry {
            blossom_id: BlossomId(j as u32),
            z_2x: 2,
            parent,
            direct_member_nodes,
        });
    }
    let cert = CsrDualCertificate {
        node_duals_2x: vec![2i32; n_nodes],
        blossom_duals,
        primal_weight: total_weight,
        dual_objective_2x,
        pair_edge_witnesses: None,
    };
    let total_direct: usize = cert
        .blossom_duals
        .iter()
        .map(|b| b.direct_member_nodes.len())
        .sum();
    assert_eq!(total_direct, 2 * k + 1);
    verify_csr_primal_dual_certificate(&graph, &defects, &sol, &cert)
        .expect("csr deep laminar chain verifies");

    let mut bad_i32 = cert.clone();
    bad_i32.blossom_duals[0].z_2x = (i32::MAX as u32) + 1;
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &bad_i32),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn csr_explicit_edge_witnesses_verify_and_catch_all_tampers() {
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
            u: 1,
            v: 2,
            weight: 4,
            obs_mask: 0b100,
        },
        CsrEdgeInput {
            u: 3,
            v: 4,
            weight: 2,
            obs_mask: 0b001,
        },
        CsrEdgeInput {
            u: 0,
            v: 3,
            weight: 50,
            obs_mask: 0,
        },
    ];
    let boundaries = vec![CsrBoundaryInput {
        u: 4,
        weight: 5,
        obs_mask: 0b1000,
    }];
    let graph = CsrGraph::build(5, &edges, &boundaries).expect("graph");
    let defects = vec![NodeId(0), NodeId(2), NodeId(3)];
    let mut solver = CsrSolver::new(graph.clone(), CsrSolverConfig::default());
    let (sol, mut cert) = solver.solve_with_certificate(&defects).expect("solve");
    assert!(cert.pair_edge_witnesses.is_none());
    verify_csr_primal_dual_certificate(&graph, &defects, &sol, &cert)
        .expect("unwitnessed verifies");

    solver
        .populate_certificate_witnesses(&sol, &mut cert)
        .expect("populate witnesses");
    assert!(cert.pair_edge_witnesses.is_some());
    verify_csr_primal_dual_certificate(&graph, &defects, &sol, &cert)
        .expect("witnessed verifies");

    let pair_idx = sol.pairs.iter().position(|p| p.v.is_some()).expect("pair");
    let bnd_idx = sol.pairs.iter().position(|p| p.v.is_none()).expect("bnd");

    let mut wrong_len = cert.clone();
    wrong_len.pair_edge_witnesses.as_mut().unwrap().pop();
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &wrong_len),
        Err(WarpError::CertificateInvalid)
    );

    let mut oob_eid = cert.clone();
    oob_eid.pair_edge_witnesses.as_mut().unwrap()[pair_idx][0] = CsrMatchedEdge::Edge(99);
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &oob_eid),
        Err(WarpError::CertificateInvalid)
    );

    let mut disconnected = cert.clone();
    disconnected.pair_edge_witnesses.as_mut().unwrap()[pair_idx].reverse();
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &disconnected),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_interior_bnd = cert.clone();
    bad_interior_bnd.pair_edge_witnesses.as_mut().unwrap()[pair_idx]
        .push(CsrMatchedEdge::Boundary(2));
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &bad_interior_bnd),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_obs = cert.clone();
    let pw = &mut bad_obs.pair_edge_witnesses.as_mut().unwrap()[pair_idx];
    let mut swapped = false;
    for e in pw.iter_mut() {
        if *e == CsrMatchedEdge::Edge(1) {
            *e = CsrMatchedEdge::Edge(2);
            swapped = true;
        } else if *e == CsrMatchedEdge::Edge(2) {
            *e = CsrMatchedEdge::Edge(1);
            swapped = true;
        }
    }
    assert!(swapped);
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &bad_obs),
        Err(WarpError::CertificateInvalid)
    );

    let mut wrong_weight = cert.clone();
    wrong_weight.pair_edge_witnesses.as_mut().unwrap()[pair_idx] = vec![CsrMatchedEdge::Edge(0)];
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &wrong_weight),
        Err(WarpError::CertificateInvalid)
    );

    let mut missing_bnd = cert.clone();
    missing_bnd.pair_edge_witnesses.as_mut().unwrap()[bnd_idx].pop();
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &missing_bnd),
        Err(WarpError::CertificateInvalid)
    );

    let mut wrong_bnd_node = cert.clone();
    let bw = &mut wrong_bnd_node.pair_edge_witnesses.as_mut().unwrap()[bnd_idx];
    *bw.last_mut().unwrap() = CsrMatchedEdge::Boundary(0);
    assert_eq!(
        verify_csr_primal_dual_certificate(&graph, &defects, &sol, &wrong_bnd_node),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn grid_step_witnesses_cover_2x2_torus_and_open_boundary_tampers() {
    let torus_topo = Topology::TorusGrid2D {
        width: 2,
        height: 2,
    };
    let mode = WeightMode::SmallIntegerWeight {
        max_edge_weight: 50,
    };
    let ew = GridEdgeWeights {
        horizontal: vec![3, 17, 5, 19],
        vertical: vec![7, 11, 23, 29],
    };
    let mut solver = WarpBlossomSolver::new(torus_topo, mode, SolverConfig::default()).unwrap();
    let defects = vec![NodeId(0), NodeId(1)];
    let (sol, mut cert) = solver
        .solve_with_certificate(&defects, Some(&ew))
        .expect("solve torus");
    assert_eq!(sol.pairs.len(), 1);
    assert_eq!(sol.pairs[0].weight, 3);
    assert_eq!(sol.pairs[0].torus_crossing, [false, false]);

    solver
        .populate_certificate_witnesses(Some(&ew), &sol, &mut cert)
        .expect("populate torus witnesses");
    assert_eq!(cert.pair_step_witnesses, Some(vec![vec![DIR_RIGHT]]));
    solver
        .verify_certificate(&defects, Some(&ew), &sol, &cert)
        .expect("torus witness verifies");

    let mut flip_wrap = cert.clone();
    flip_wrap.pair_step_witnesses = Some(vec![vec![DIR_LEFT]]);
    assert_eq!(
        solver.verify_certificate(&defects, Some(&ew), &sol, &flip_wrap),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_dir = cert.clone();
    bad_dir.pair_step_witnesses = Some(vec![vec![DIR_BOUNDARY]]);
    assert_eq!(
        solver.verify_certificate(&defects, Some(&ew), &sol, &bad_dir),
        Err(WarpError::CertificateInvalid)
    );

    let open_topo = Topology::PlanarGrid2D {
        width: 4,
        height: 3,
        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
    };
    let mut open_solver =
        WarpBlossomSolver::new(open_topo, WeightMode::UnitWeight, SolverConfig::default()).unwrap();
    let open_defects = vec![NodeId(5), NodeId(0), NodeId(1)];
    let (open_sol, mut open_cert) = open_solver
        .solve_with_certificate(&open_defects, None)
        .expect("open solve");
    open_solver
        .populate_certificate_witnesses(None, &open_sol, &mut open_cert)
        .expect("open witnesses");
    open_solver
        .verify_certificate(&open_defects, None, &open_sol, &open_cert)
        .expect("open witness verifies");

    let bnd_idx = open_sol
        .pairs
        .iter()
        .position(|p| p.v.is_none())
        .expect("boundary pair");
    let pair_idx = open_sol
        .pairs
        .iter()
        .position(|p| p.v.is_some())
        .expect("pair");

    let mut missing_bnd = open_cert.clone();
    missing_bnd.pair_step_witnesses.as_mut().unwrap()[bnd_idx].pop();
    assert_eq!(
        open_solver.verify_certificate(&open_defects, None, &open_sol, &missing_bnd),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_pair_bnd = open_cert.clone();
    bad_pair_bnd.pair_step_witnesses.as_mut().unwrap()[pair_idx].push(DIR_BOUNDARY);
    assert_eq!(
        open_solver.verify_certificate(&open_defects, None, &open_sol, &bad_pair_bnd),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_oob = open_cert.clone();
    bad_oob.pair_step_witnesses.as_mut().unwrap()[pair_idx] = vec![DIR_LEFT, DIR_LEFT, DIR_LEFT, DIR_LEFT];
    assert_eq!(
        open_solver.verify_certificate(&open_defects, None, &open_sol, &bad_oob),
        Err(WarpError::CertificateInvalid)
    );

    let mut bad_len = open_cert.clone();
    bad_len.pair_step_witnesses.as_mut().unwrap().clear();
    assert_eq!(
        open_solver.verify_certificate(&open_defects, None, &open_sol, &bad_len),
        Err(WarpError::CertificateInvalid)
    );
}

#[test]
fn solver_produced_certificates_are_laminar_disjoint_and_witness_verifiable() {
    use std::collections::HashSet;
    let w = 24u32;
    let h = 24u32;
    let topo = Topology::TorusGrid2D {
        width: w,
        height: h,
    };
    let mut defects = Vec::new();
    let mut seed = 0x51A7_C3E1_u64;
    let mut seen = HashSet::new();
    while defects.len() < 120 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let n = ((seed >> 33) as u32) % (w * h);
        if seen.insert(n) {
            defects.push(NodeId(n));
        }
    }

    let check_laminar = |cert: &warpblossom::types::DualCertificate| {
        let mut owner = HashSet::new();
        let mut total = 0usize;
        for b in &cert.blossom_duals {
            for &m in &b.direct_member_nodes {
                assert!(owner.insert(m));
                total += 1;
            }
        }
        assert!(total <= defects.len());
    };

    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: Some((1, 1)),
        ..SolverConfig::default()
    };
    let mut serial = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, serial_cfg).unwrap();
    let (s_sol, mut s_cert) = serial.solve_with_certificate(&defects, None).unwrap();
    check_laminar(&s_cert);
    serial
        .populate_certificate_witnesses(None, &s_sol, &mut s_cert)
        .unwrap();
    serial
        .verify_certificate(&defects, None, &s_sol, &s_cert)
        .unwrap();

    let par_cfg = SolverConfig {
        parallel_threads: 2,
        tile_grid: Some((2, 2)),
        ..SolverConfig::default()
    };
    let mut par = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, par_cfg).unwrap();
    let (p_sol, mut p_cert) = par.solve_with_certificate(&defects, None).unwrap();
    assert_eq!(p_sol.total_weight, s_sol.total_weight);
    check_laminar(&p_cert);
    par.populate_certificate_witnesses(None, &p_sol, &mut p_cert)
        .unwrap();
    par.verify_certificate(&defects, None, &p_sol, &p_cert)
        .unwrap();

    let (_, warm) = par.solve_with_warm_state(&defects, None).unwrap();
    let mut seen_warm = HashSet::new();
    for b in warm.blossom_duals() {
        for &m in &b.direct_member_nodes {
            assert!(seen_warm.insert(m));
        }
    }
    assert!(seen_warm.len() <= defects.len());
}

#[test]
fn csr_witness_zero_weight_bridge_and_22_diamond_xor_cancel() {
    let bridge_edges = vec![
        CsrEdgeInput {
            u: 0,
            v: 1,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 1,
            v: 2,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 2,
            v: 3,
            weight: 0,
            obs_mask: 0,
        },
        CsrEdgeInput {
            u: 3,
            v: 1,
            weight: 0,
            obs_mask: 1,
        },
        CsrEdgeInput {
            u: 0,
            v: 4,
            weight: 0,
            obs_mask: 0,
        },
    ];
    let bridge_graph = CsrGraph::build(5, &bridge_edges, &[]).expect("bridge graph");
    let bridge_defects = vec![NodeId(0), NodeId(4)];
    let mut bridge_solver = CsrSolver::new(bridge_graph.clone(), CsrSolverConfig::default());
    let (bridge_sol, mut bridge_cert) = bridge_solver
        .solve_with_certificate(&bridge_defects)
        .expect("bridge solve");
    bridge_solver
        .populate_certificate_witnesses(&bridge_sol, &mut bridge_cert)
        .expect("bridge populate");
    verify_csr_primal_dual_certificate(&bridge_graph, &bridge_defects, &bridge_sol, &bridge_cert)
        .expect("bridge witnessed verifies");

    let diamonds = 22u32;
    let mut d_edges = Vec::new();
    for i in 0..diamonds {
        let start = i * 3;
        let top = start + 1;
        let bot = start + 2;
        let end = start + 3;
        d_edges.push(CsrEdgeInput {
            u: start,
            v: top,
            weight: 0,
            obs_mask: 0,
        });
        d_edges.push(CsrEdgeInput {
            u: top,
            v: end,
            weight: 0,
            obs_mask: 0,
        });
        d_edges.push(CsrEdgeInput {
            u: start,
            v: bot,
            weight: 0,
            obs_mask: 0,
        });
        d_edges.push(CsrEdgeInput {
            u: bot,
            v: end,
            weight: 0,
            obs_mask: 0,
        });
    }
    let v = diamonds * 3;
    let a = v + 1;
    let b = v + 2;
    d_edges.push(CsrEdgeInput {
        u: v,
        v: a,
        weight: 0,
        obs_mask: 0,
    });
    d_edges.push(CsrEdgeInput {
        u: a,
        v: b,
        weight: 0,
        obs_mask: 1,
    });
    d_edges.push(CsrEdgeInput {
        u: b,
        v,
        weight: 0,
        obs_mask: 0,
    });
    let d_graph = CsrGraph::build(v + 3, &d_edges, &[]).expect("22-diamond graph");
    let d_defects = vec![NodeId(0), NodeId(v)];
    let mut d_solver = CsrSolver::new(d_graph.clone(), CsrSolverConfig::default());
    let d_sol = CsrMatchingSolution {
        total_weight: 0,
        dual_objective_2x: 0,
        obs_mask: 1,
        pairs: vec![CsrMatchedPair {
            u: NodeId(0),
            v: Some(NodeId(v)),
            weight: 0,
            obs_mask: 1,
        }],
        stats: CsrSolveStats::default(),
    };
    let mut d_cert = CsrDualCertificate {
        node_duals_2x: vec![0; (v + 3) as usize],
        blossom_duals: Vec::new(),
        primal_weight: 0,
        dual_objective_2x: 0,
        pair_edge_witnesses: None,
    };
    d_solver
        .populate_certificate_witnesses(&d_sol, &mut d_cert)
        .expect("22-diamond xor-cancel witness populates");
    verify_csr_primal_dual_certificate(&d_graph, &d_defects, &d_sol, &d_cert)
        .expect("22-diamond xor-cancel ordered walk verifies");

    let mut obs = 0u64;
    let mut total_w = 0u64;
    for &me in &d_cert.pair_edge_witnesses.as_ref().unwrap()[0] {
        let CsrMatchedEdge::Edge(eid) = me else {
            panic!("expected edge");
        };
        obs ^= d_graph.edge_obs_mask(eid);
        total_w += u64::from(d_graph.edge_weight(eid));
    }
    assert_eq!(obs, 1);
    assert_eq!(total_w, 0);
}

#[test]
fn populate_witnesses_validates_dual_len_and_pair_bounds() {
    let edges = vec![CsrEdgeInput {
        u: 0,
        v: 1,
        weight: 2,
        obs_mask: 0,
    }];
    let graph = CsrGraph::build(2, &edges, &[]).expect("csr graph");
    let mut csr_solver = CsrSolver::new(graph, CsrSolverConfig::default());
    let valid_csr_sol = CsrMatchingSolution {
        total_weight: 2,
        dual_objective_2x: 4,
        obs_mask: 0,
        pairs: vec![CsrMatchedPair {
            u: NodeId(0),
            v: Some(NodeId(1)),
            weight: 2,
            obs_mask: 0,
        }],
        stats: CsrSolveStats::default(),
    };
    let mut short_csr_cert = CsrDualCertificate {
        node_duals_2x: vec![0],
        blossom_duals: Vec::new(),
        primal_weight: 2,
        dual_objective_2x: 4,
        pair_edge_witnesses: None,
    };
    assert_eq!(
        csr_solver.populate_certificate_witnesses(&valid_csr_sol, &mut short_csr_cert),
        Err(WarpError::CertificateInvalid)
    );
    let oob_csr_sol = CsrMatchingSolution {
        total_weight: 2,
        dual_objective_2x: 4,
        obs_mask: 0,
        pairs: vec![CsrMatchedPair {
            u: NodeId(99),
            v: Some(NodeId(1)),
            weight: 2,
            obs_mask: 0,
        }],
        stats: CsrSolveStats::default(),
    };
    let mut valid_csr_cert = CsrDualCertificate {
        node_duals_2x: vec![2, 2],
        blossom_duals: Vec::new(),
        primal_weight: 2,
        dual_objective_2x: 4,
        pair_edge_witnesses: None,
    };
    assert_eq!(
        csr_solver.populate_certificate_witnesses(&oob_csr_sol, &mut valid_csr_cert),
        Err(WarpError::OutOfBoundsNode)
    );

    let topo = Topology::PlanarGrid2D {
        width: 2,
        height: 2,
        boundary_mode: BoundaryMode::Free,
    };
    let grid_solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, SolverConfig::default())
        .expect("grid solver");
    let valid_grid_sol = MatchingSolution {
        total_weight: 1,
        dual_objective_2x: 2,
        pairs: vec![MatchedPair {
            u: NodeId(0),
            v: Some(NodeId(1)),
            weight: 1,
            torus_crossing: [false, false],
        }],
        homology_winding: None,
        stats: SolveStats::default(),
    };
    let mut short_grid_cert = warpblossom::types::DualCertificate {
        node_duals_2x: vec![0; 2],
        blossom_duals: Vec::new(),
        primal_weight: 1,
        dual_objective_2x: 2,
        pair_step_witnesses: None,
    };
    assert_eq!(
        grid_solver.populate_certificate_witnesses(None, &valid_grid_sol, &mut short_grid_cert),
        Err(WarpError::CertificateInvalid)
    );
    let oob_grid_sol = MatchingSolution {
        total_weight: 1,
        dual_objective_2x: 2,
        pairs: vec![MatchedPair {
            u: NodeId(0),
            v: Some(NodeId(12)),
            weight: 1,
            torus_crossing: [false, false],
        }],
        homology_winding: None,
        stats: SolveStats::default(),
    };
    let mut valid_grid_cert = warpblossom::types::DualCertificate {
        node_duals_2x: vec![1, 1, 0, 0],
        blossom_duals: Vec::new(),
        primal_weight: 1,
        dual_objective_2x: 2,
        pair_step_witnesses: None,
    };
    assert_eq!(
        grid_solver.populate_certificate_witnesses(None, &oob_grid_sol, &mut valid_grid_cert),
        Err(WarpError::OutOfBoundsNode)
    );
}
