use fusion_blossom::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
use fusion_blossom::dual_module_serial::DualModuleSerial;
use fusion_blossom::primal_module::PrimalModuleImpl;
use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;
use fusion_blossom::util::{SolverInitializer, SyndromePattern, VertexIndex};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, MwpmBackend, NodeId, ParallelWarpBlossomBackend,
    SerialWarpBlossomBackend, SolverConfig, Topology, WarpBlossomSolver, WarpError, WeightMode,
};

fn fusion_blossom_oracle(
    topology: Topology,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
) -> u64 {
    if defects.is_empty() {
        return 0;
    }
    let (w, h) = topology.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let n = w_usize * h_usize;
    let is_torus = topology.is_torus();
    let open_boundary = topology.has_open_boundary();

    let mut weighted_edges: Vec<(VertexIndex, VertexIndex, i32)> = Vec::new();
    for y in 0..h_usize {
        for x in 0..w_usize {
            let u = (y * w_usize + x) as VertexIndex;
            if x + 1 < w_usize {
                let v = (y * w_usize + x + 1) as VertexIndex;
                let wt = match edge_weights {
                    Some(ew) => {
                        let idx = if is_torus {
                            y * w_usize + x
                        } else {
                            y * (w_usize - 1) + x
                        };
                        i32::from(ew.horizontal[idx]) * 2
                    }
                    None => 2,
                };
                weighted_edges.push((u, v, wt));
            } else if is_torus && w_usize > 2 {
                let v = (y * w_usize) as VertexIndex;
                let wt = match edge_weights {
                    Some(ew) => i32::from(ew.horizontal[y * w_usize + x]) * 2,
                    None => 2,
                };
                weighted_edges.push((u, v, wt));
            }

            if y + 1 < h_usize {
                let v = ((y + 1) * w_usize + x) as VertexIndex;
                let wt = match edge_weights {
                    Some(ew) => i32::from(ew.vertical[y * w_usize + x]) * 2,
                    None => 2,
                };
                weighted_edges.push((u, v, wt));
            } else if is_torus && h_usize > 2 {
                let v = x as VertexIndex;
                let wt = match edge_weights {
                    Some(ew) => i32::from(ew.vertical[y * w_usize + x]) * 2,
                    None => 2,
                };
                weighted_edges.push((u, v, wt));
            }
        }
    }

    let (vertex_num, virtual_vertices) = if open_boundary {
        let b_vid = n as VertexIndex;
        for y in 0..h_usize {
            for x in 0..w_usize {
                if x == 0 || x + 1 == w_usize || y == 0 || y + 1 == h_usize {
                    let u = (y * w_usize + x) as VertexIndex;
                    weighted_edges.push((u, b_vid, 2));
                }
            }
        }
        ((n + 1) as VertexIndex, vec![b_vid])
    } else {
        (n as VertexIndex, Vec::new())
    };

    let labeled_defects: Vec<VertexIndex> = defects.iter().map(|d| d.0 as VertexIndex).collect();

    let run = move || -> u64 {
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
    };

    if n >= 10_000 {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(run)
            .expect("spawn oracle thread")
            .join()
            .expect("oracle thread join")
    } else {
        run()
    }
}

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

fn gen_pm1_spin_glass_torus_defects(rng: &mut ChaCha8Rng, w: usize, h: usize) -> Vec<NodeId> {
    let n = w * h;
    let mut odd = vec![false; n];
    for y in 0..h {
        let ny = (y + 1) % h;
        let uy = (y + h - 1) % h;
        for x in 0..w {
            let nx = (x + 1) % w;
            let lx = (x + w - 1) % w;
            let u = y * w + x;
            let _ = (ny, nx);
            if rng.random::<bool>() {
                odd[u] ^= true;
                odd[uy * w + x] ^= true;
            }
            if rng.random::<bool>() {
                odd[u] ^= true;
                odd[y * w + lx] ^= true;
            }
        }
    }
    odd.into_iter()
        .enumerate()
        .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
        .collect()
}

fn check_instance(
    topology: Topology,
    weights: WeightMode,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    prematch: bool,
    verify_oracle: bool,
) {
    let cfg = SolverConfig {
        enable_dist1_prematch: prematch,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topology, weights, cfg).expect("valid solver");
    let (sol, cert) = solver
        .solve_with_certificate(defects, edge_weights)
        .expect("solve_with_certificate");
    solver
        .verify_certificate(defects, edge_weights, &sol, &cert)
        .expect("certificate valid");

    if verify_oracle {
        let oracle_w = fusion_blossom_oracle(topology, defects, edge_weights);
        assert_eq!(
            sol.total_weight, oracle_w,
            "weight mismatch on {:?} (prematch={}, defects={})",
            topology,
            prematch,
            defects.len()
        );
    }
}

#[test]
fn adversarial_edge_cases_and_oracle_parity() {
    check_instance(
        Topology::PlanarGrid2D {
            width: 1,
            height: 1,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
        WeightMode::UnitWeight,
        &[NodeId(0)],
        None,
        true,
        true,
    );

    check_instance(
        Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: BoundaryMode::Free,
        },
        WeightMode::UnitWeight,
        &[],
        None,
        true,
        true,
    );

    check_instance(
        Topology::TorusGrid2D {
            width: 8,
            height: 8,
        },
        WeightMode::UnitWeight,
        &[],
        None,
        true,
        true,
    );

    check_instance(
        Topology::TorusGrid2D {
            width: 10,
            height: 10,
        },
        WeightMode::UnitWeight,
        &[NodeId(0), NodeId(9)],
        None,
        false,
        true,
    );

    check_instance(
        Topology::TorusGrid2D {
            width: 10,
            height: 10,
        },
        WeightMode::UnitWeight,
        &[NodeId(0), NodeId(55)],
        None,
        true,
        true,
    );

    let mut all_even = Vec::new();
    for u in 0..64u32 {
        all_even.push(NodeId(u));
    }
    check_instance(
        Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: BoundaryMode::Free,
        },
        WeightMode::UnitWeight,
        &all_even,
        None,
        true,
        true,
    );
    check_instance(
        Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: BoundaryMode::Free,
        },
        WeightMode::UnitWeight,
        &all_even,
        None,
        false,
        true,
    );

    let mut checker = Vec::new();
    for y in 0..8u32 {
        for x in 0..8u32 {
            if (x + y) % 2 == 0 {
                checker.push(NodeId(y * 8 + x));
            }
        }
    }
    check_instance(
        Topology::TorusGrid2D {
            width: 8,
            height: 8,
        },
        WeightMode::UnitWeight,
        &checker,
        None,
        true,
        true,
    );
    check_instance(
        Topology::PlanarGrid2D {
            width: 8,
            height: 8,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
        WeightMode::UnitWeight,
        &checker,
        None,
        true,
        true,
    );

    let mut rng = ChaCha8Rng::seed_from_u64(0xA11C_E001);
    for (w, h) in [(4u32, 30u32), (30, 4), (5, 5), (7, 9), (9, 11), (11, 13)] {
        let n = (w * h) as usize;
        for &topo in &[
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::Free,
            },
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            Topology::TorusGrid2D {
                width: w,
                height: h,
            },
        ] {
            let require_even = !topo.has_open_boundary();
            for &dens in &[0.15, 0.50] {
                let defects = gen_random_defects(&mut rng, n, dens, require_even);
                check_instance(topo, WeightMode::UnitWeight, &defects, None, true, true);
                check_instance(topo, WeightMode::UnitWeight, &defects, None, false, true);
            }
        }
    }
}

#[test]
fn oracle_fuzz_1200_instances_all_topologies_and_densities() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_F022_1200);
    let sizes = [4u32, 6, 8, 12, 16, 24, 32, 48, 64];
    let densities = [0.01f64, 0.10, 0.50];
    let mut total_checked = 0usize;

    for &l in &sizes {
        let reps = if l <= 16 {
            66
        } else if l <= 32 {
            24
        } else {
            12
        };
        let n = (l * l) as usize;

        for &dens in &densities {
            for r in 0..reps {
                let topo = match (r + (l as usize)) % 3 {
                    0 => Topology::PlanarGrid2D {
                        width: l,
                        height: l,
                        boundary_mode: BoundaryMode::Free,
                    },
                    1 => Topology::PlanarGrid2D {
                        width: l,
                        height: l,
                        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                    },
                    _ => Topology::TorusGrid2D {
                        width: l,
                        height: l,
                    },
                };
                let defects = if topo.is_torus() && (dens - 0.50).abs() < 1e-9 && r % 2 == 0 {
                    gen_pm1_spin_glass_torus_defects(&mut rng, l as usize, l as usize)
                } else {
                    gen_random_defects(&mut rng, n, dens, !topo.has_open_boundary())
                };
                let prematch = (r % 4) != 0;
                check_instance(topo, WeightMode::UnitWeight, &defects, None, prematch, true);
                total_checked += 1;
            }
        }
    }

    for i in 0..30 {
        let topo = match i % 3 {
            0 => Topology::TorusGrid2D {
                width: 100,
                height: 100,
            },
            1 => Topology::PlanarGrid2D {
                width: 100,
                height: 100,
                boundary_mode: BoundaryMode::Free,
            },
            _ => Topology::PlanarGrid2D {
                width: 100,
                height: 100,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
        };
        let dens = densities[i % 3];
        let defects = if topo.is_torus() && (dens - 0.50).abs() < 1e-9 {
            gen_pm1_spin_glass_torus_defects(&mut rng, 100, 100)
        } else {
            gen_random_defects(&mut rng, 10_000, dens, !topo.has_open_boundary())
        };
        check_instance(topo, WeightMode::UnitWeight, &defects, None, true, true);
        total_checked += 1;
    }

    assert!(
        total_checked >= 1000,
        "expected >= 1000 oracle fuzz instances, ran {}",
        total_checked
    );
}

#[test]
fn large_grid_oracle_parity_l200_and_l300() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xB16_0200_0300);

    for &l in &[200u32, 300u32] {
        let lu = l as usize;
        let torus_defects = gen_pm1_spin_glass_torus_defects(&mut rng, lu, lu);
        check_instance(
            Topology::TorusGrid2D {
                width: l,
                height: l,
            },
            WeightMode::UnitWeight,
            &torus_defects,
            None,
            true,
            true,
        );

        let planar_defects = gen_random_defects(&mut rng, lu * lu, 0.50, true);
        check_instance(
            Topology::PlanarGrid2D {
                width: l,
                height: l,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            &planar_defects,
            None,
            true,
            true,
        );
    }
}

#[test]
fn small_integer_weight_oracle_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1E16_4700);
    for (w, h, is_torus, open_b) in [
        (8u32, 8u32, false, false),
        (8, 8, false, true),
        (8, 8, true, false),
        (16, 16, true, false),
        (16, 16, false, false),
    ] {
        let topo = if is_torus {
            Topology::TorusGrid2D {
                width: w,
                height: h,
            }
        } else {
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: if open_b {
                    BoundaryMode::OpenBoundaryVirtualNodes
                } else {
                    BoundaryMode::Free
                },
            }
        };
        let wu = w as usize;
        let hu = h as usize;
        let h_len = if is_torus { hu * wu } else { hu * (wu - 1) };
        let v_len = if is_torus { hu * wu } else { (hu - 1) * wu };

        for _ in 0..10 {
            let horizontal: Vec<u16> = (0..h_len).map(|_| rng.random_range(1..=7u16)).collect();
            let vertical: Vec<u16> = (0..v_len).map(|_| rng.random_range(1..=7u16)).collect();
            let ew = GridEdgeWeights {
                horizontal,
                vertical,
            };
            let defects = gen_random_defects(&mut rng, wu * hu, 0.35, !open_b);
            check_instance(
                topo,
                WeightMode::SmallIntegerWeight { max_edge_weight: 7 },
                &defects,
                Some(&ew),
                false,
                true,
            );
        }
    }
}

#[test]
fn arena_reuse_and_error_handling_and_certificate_rejection() {
    let topo = Topology::TorusGrid2D {
        width: 16,
        height: 16,
    };
    let mut solver =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, SolverConfig::default())
            .expect("solver");

    assert_eq!(
        solver.solve(&[NodeId(0)], None),
        Err(WarpError::OddDefectCount)
    );
    assert_eq!(
        solver.solve(&[NodeId(0), NodeId(0)], None),
        Err(WarpError::DuplicateDefect)
    );
    assert_eq!(
        solver.solve(&[NodeId(0), NodeId(256)], None),
        Err(WarpError::OutOfBoundsNode)
    );

    let mut rng = ChaCha8Rng::seed_from_u64(0x09E0_5E16);
    for _ in 0..25 {
        let defects = gen_pm1_spin_glass_torus_defects(&mut rng, 16, 16);
        let (sol, cert) = solver
            .solve_with_certificate(&defects, None)
            .expect("reuse solve");
        solver
            .verify_certificate(&defects, None, &sol, &cert)
            .expect("valid cert");
        let oracle = fusion_blossom_oracle(topo, &defects, None);
        assert_eq!(sol.total_weight, oracle);

        if !defects.is_empty() {
            let mut bad_cert = cert.clone();
            bad_cert.node_duals_2x[defects[0].index()] += 2;
            assert_eq!(
                solver.verify_certificate(&defects, None, &sol, &bad_cert),
                Err(WarpError::CertificateInvalid)
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_parallel_instance(
    topology: Topology,
    weights: WeightMode,
    defects: &[NodeId],
    edge_weights: Option<&GridEdgeWeights>,
    threads: usize,
    tile_grid: Option<(u32, u32)>,
    prematch: bool,
    verify_oracle: bool,
) {
    let serial_cfg = SolverConfig {
        parallel_threads: 1,
        tile_grid: None,
        enable_dist1_prematch: prematch,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut serial_solver =
        WarpBlossomSolver::new(topology, weights, serial_cfg).expect("serial solver");
    let serial_sol = serial_solver
        .solve(defects, edge_weights)
        .expect("serial solve");

    let par_cfg = SolverConfig {
        parallel_threads: threads,
        tile_grid,
        enable_dist1_prematch: prematch,
        verify_certificate_debug: true,
        ..SolverConfig::default()
    };
    let mut par_solver =
        WarpBlossomSolver::new(topology, weights, par_cfg).expect("parallel solver");
    let (par_sol, par_cert) = par_solver
        .solve_with_certificate(defects, edge_weights)
        .expect("parallel solve_with_certificate");
    par_solver
        .verify_certificate(defects, edge_weights, &par_sol, &par_cert)
        .expect("parallel certificate valid");

    let (w, h) = topology.dimensions();
    if !defects.is_empty() && w >= 8 && h >= 8 && threads > 1 {
        assert!(
            par_sol.stats.tile_merge_rounds > 0,
            "expected tile_merge_rounds > 0 on {:?} threads={}",
            topology,
            threads
        );
    }

    assert_eq!(
        par_sol.total_weight,
        serial_sol.total_weight,
        "parallel vs serial weight mismatch on {:?} (threads={}, tile_grid={:?}, prematch={}, defects={})",
        topology,
        threads,
        tile_grid,
        prematch,
        defects.len()
    );

    if verify_oracle {
        let oracle_w = fusion_blossom_oracle(topology, defects, edge_weights);
        assert_eq!(
            par_sol.total_weight,
            oracle_w,
            "parallel vs fusion-blossom mismatch on {:?} (threads={}, tile_grid={:?}, defects={})",
            topology,
            threads,
            tile_grid,
            defects.len()
        );
    }
}

#[test]
fn parallel_adversarial_and_backend_trait_parity() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x9A2A_AD01);

    for &(w, h) in &[(16u32, 16u32), (17, 23), (24, 16), (16, 48), (48, 16), (33, 25)] {
        let n = (w * h) as usize;
        for &topo in &[
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::Free,
            },
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            Topology::TorusGrid2D {
                width: w,
                height: h,
            },
        ] {
            let require_even = !topo.has_open_boundary();
            let defects = gen_random_defects(&mut rng, n, 0.50, require_even);
            for &threads in &[2usize, 4, 8] {
                check_parallel_instance(
                    topo,
                    WeightMode::UnitWeight,
                    &defects,
                    None,
                    threads,
                    None,
                    true,
                    true,
                );
                check_parallel_instance(
                    topo,
                    WeightMode::UnitWeight,
                    &defects,
                    None,
                    threads,
                    None,
                    false,
                    true,
                );
            }
        }
    }

    let topo16 = Topology::TorusGrid2D {
        width: 16,
        height: 16,
    };
    let all_defects: Vec<NodeId> = (0..256u32).map(NodeId).collect();
    for &tg in &[
        Some((2, 1)),
        Some((1, 2)),
        Some((2, 2)),
        Some((4, 2)),
        Some((2, 4)),
        Some((4, 4)),
    ] {
        check_parallel_instance(
            topo16,
            WeightMode::UnitWeight,
            &all_defects,
            None,
            8,
            tg,
            true,
            true,
        );
        check_parallel_instance(
            topo16,
            WeightMode::UnitWeight,
            &all_defects,
            None,
            8,
            tg,
            false,
            true,
        );
    }

    let mut seam_heavy = Vec::new();
    for y in 0..32u32 {
        for x in [0u32, 7, 8, 15, 16, 23, 24, 31] {
            seam_heavy.push(NodeId(y * 32 + x));
        }
    }
    for &topo in &[
        Topology::TorusGrid2D {
            width: 32,
            height: 32,
        },
        Topology::PlanarGrid2D {
            width: 32,
            height: 32,
            boundary_mode: BoundaryMode::Free,
        },
        Topology::PlanarGrid2D {
            width: 32,
            height: 32,
            boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
        },
    ] {
        check_parallel_instance(
            topo,
            WeightMode::UnitWeight,
            &seam_heavy,
            None,
            8,
            Some((4, 2)),
            false,
            true,
        );
        check_parallel_instance(
            topo,
            WeightMode::UnitWeight,
            &seam_heavy,
            None,
            8,
            Some((4, 4)),
            true,
            true,
        );
    }

    let mut serial_backend = SerialWarpBlossomBackend::new(SolverConfig::default());
    let mut par_backend = ParallelWarpBlossomBackend::new(SolverConfig {
        parallel_threads: 4,
        ..SolverConfig::default()
    });
    assert_eq!(serial_backend.name(), "warpblossom-serial");
    assert_eq!(par_backend.name(), "warpblossom-parallel");
    let defects_b = gen_pm1_spin_glass_torus_defects(&mut rng, 32, 32);
    let topo32 = Topology::TorusGrid2D {
        width: 32,
        height: 32,
    };
    let sb = serial_backend
        .solve(topo32, WeightMode::UnitWeight, &defects_b, None)
        .expect("serial backend");
    let pb = par_backend
        .solve(topo32, WeightMode::UnitWeight, &defects_b, None)
        .expect("parallel backend");
    assert_eq!(sb.total_weight, pb.total_weight);
    assert!(pb.stats.tile_merge_rounds > 0);
}

#[test]
fn parallel_oracle_fuzz_600_instances_all_topologies_weights_threads() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x9A2A_F022_0600);
    let sizes = [16u32, 24, 32, 48, 64];
    let densities = [0.01f64, 0.10, 0.50];
    let thread_counts = [2usize, 4, 8];
    let mut total_checked = 0usize;

    for &l in &sizes {
        let reps = if l <= 24 {
            48usize
        } else if l <= 32 {
            32usize
        } else {
            18usize
        };
        let n = (l * l) as usize;

        for &dens in &densities {
            for r in 0..reps {
                let topo = match (r + (l as usize)) % 3 {
                    0 => Topology::PlanarGrid2D {
                        width: l,
                        height: l,
                        boundary_mode: BoundaryMode::Free,
                    },
                    1 => Topology::PlanarGrid2D {
                        width: l,
                        height: l,
                        boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                    },
                    _ => Topology::TorusGrid2D {
                        width: l,
                        height: l,
                    },
                };
                let defects = if topo.is_torus() && (dens - 0.50).abs() < 1e-9 && r % 2 == 0 {
                    gen_pm1_spin_glass_torus_defects(&mut rng, l as usize, l as usize)
                } else {
                    gen_random_defects(&mut rng, n, dens, !topo.has_open_boundary())
                };
                let threads = thread_counts[(r + (l as usize)) % thread_counts.len()];
                let prematch = (r % 4) != 0;
                check_parallel_instance(
                    topo,
                    WeightMode::UnitWeight,
                    &defects,
                    None,
                    threads,
                    None,
                    prematch,
                    true,
                );
                total_checked += 1;
            }
        }
    }

    for i in 0..24 {
        let topo = match i % 3 {
            0 => Topology::TorusGrid2D {
                width: 100,
                height: 100,
            },
            1 => Topology::PlanarGrid2D {
                width: 100,
                height: 100,
                boundary_mode: BoundaryMode::Free,
            },
            _ => Topology::PlanarGrid2D {
                width: 100,
                height: 100,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
        };
        let dens = densities[i % 3];
        let defects = if topo.is_torus() && (dens - 0.50).abs() < 1e-9 {
            gen_pm1_spin_glass_torus_defects(&mut rng, 100, 100)
        } else {
            gen_random_defects(&mut rng, 10_000, dens, !topo.has_open_boundary())
        };
        let threads = thread_counts[i % thread_counts.len()];
        check_parallel_instance(
            topo,
            WeightMode::UnitWeight,
            &defects,
            None,
            threads,
            None,
            true,
            true,
        );
        total_checked += 1;
    }

    for (w, h, is_torus, open_b) in [
        (16u32, 16u32, false, false),
        (16, 16, false, true),
        (16, 16, true, false),
        (24, 24, true, false),
        (24, 24, false, false),
        (24, 24, false, true),
        (32, 32, true, false),
        (32, 32, false, false),
    ] {
        let topo = if is_torus {
            Topology::TorusGrid2D {
                width: w,
                height: h,
            }
        } else {
            Topology::PlanarGrid2D {
                width: w,
                height: h,
                boundary_mode: if open_b {
                    BoundaryMode::OpenBoundaryVirtualNodes
                } else {
                    BoundaryMode::Free
                },
            }
        };
        let wu = w as usize;
        let hu = h as usize;
        let h_len = if is_torus { hu * wu } else { hu * (wu - 1) };
        let v_len = if is_torus { hu * wu } else { (hu - 1) * wu };

        for r in 0..12 {
            let horizontal: Vec<u16> = (0..h_len).map(|_| rng.random_range(1..=9u16)).collect();
            let vertical: Vec<u16> = (0..v_len).map(|_| rng.random_range(1..=9u16)).collect();
            let ew = GridEdgeWeights {
                horizontal,
                vertical,
            };
            let dens = densities[r % 3];
            let defects = gen_random_defects(&mut rng, wu * hu, dens, !open_b);
            let threads = thread_counts[r % thread_counts.len()];
            check_parallel_instance(
                topo,
                WeightMode::SmallIntegerWeight { max_edge_weight: 9 },
                &defects,
                Some(&ew),
                threads,
                None,
                false,
                true,
            );
            total_checked += 1;
        }
    }

    for &l in &[200u32, 300u32] {
        let lu = l as usize;
        let torus_defects = gen_pm1_spin_glass_torus_defects(&mut rng, lu, lu);
        check_parallel_instance(
            Topology::TorusGrid2D {
                width: l,
                height: l,
            },
            WeightMode::UnitWeight,
            &torus_defects,
            None,
            8,
            None,
            true,
            true,
        );
        total_checked += 1;

        let planar_defects = gen_random_defects(&mut rng, lu * lu, 0.50, true);
        check_parallel_instance(
            Topology::PlanarGrid2D {
                width: l,
                height: l,
                boundary_mode: BoundaryMode::Free,
            },
            WeightMode::UnitWeight,
            &planar_defects,
            None,
            8,
            None,
            true,
            true,
        );
        total_checked += 1;

        let open_defects = gen_random_defects(&mut rng, lu * lu, 0.50, false);
        check_parallel_instance(
            Topology::PlanarGrid2D {
                width: l,
                height: l,
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
            },
            WeightMode::UnitWeight,
            &open_defects,
            None,
            8,
            None,
            true,
            true,
        );
        total_checked += 1;
    }

    assert!(
        total_checked >= 500,
        "expected >= 500 parallel oracle fuzz instances, ran {}",
        total_checked
    );
}
