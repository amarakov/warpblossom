use fusion_blossom::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
use fusion_blossom::dual_module_serial::DualModuleSerial;
use fusion_blossom::primal_module::PrimalModuleImpl;
use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;
use fusion_blossom::util::{SolverInitializer, SyndromePattern, VertexIndex};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use warpblossom::{
    BoundaryMode, GridEdgeWeights, MwpmBackend, NodeId, ParallelWarpBlossomBackend, SeamAxis,
    SeamShift, SerialWarpBlossomBackend, SolverConfig, Topology, WarpBlossomSolver, WarpError,
    WeightMode, WindowPlacement,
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

struct KwTorusInstance {
    w: usize,
    h: usize,
    horiz_prefer_cut: Vec<bool>,
    vert_prefer_cut: Vec<bool>,
}

impl KwTorusInstance {
    fn random(rng: &mut ChaCha8Rng, w: usize, h: usize) -> Self {
        let n = w * h;
        let horiz_prefer_cut: Vec<bool> = (0..n).map(|_| rng.random::<bool>()).collect();
        let vert_prefer_cut: Vec<bool> = (0..n).map(|_| rng.random::<bool>()).collect();
        Self {
            w,
            h,
            horiz_prefer_cut,
            vert_prefer_cut,
        }
    }

    fn torus_defects(&self) -> Vec<NodeId> {
        let w = self.w;
        let h = self.h;
        let mut odd = vec![false; w * h];
        for y in 0..h {
            let uy = (y + h - 1) % h;
            for x in 0..w {
                let lx = (x + w - 1) % w;
                let u = y * w + x;
                if self.horiz_prefer_cut[u] {
                    odd[u] ^= true;
                    odd[uy * w + x] ^= true;
                }
                if self.vert_prefer_cut[u] {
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

    fn kw_window_defects_and_eff_h(
        &self,
        spins: &[u8],
        ax: usize,
        ay: usize,
    ) -> (Vec<NodeId>, Vec<bool>) {
        let w = self.w;
        let h = self.h;
        let iw = w - 2;
        let ih = h - 2;
        let dw = iw + 1;
        let dh = ih + 1;
        let mut prefer_cut_eff_h = vec![false; dw * ih];
        let mut face_odd = vec![false; dw * dh];

        for iy in 0..ih {
            let ty = (ay + 2 + iy) % h;
            let row_base = ty * w;
            for gx in 0..dw {
                let tx_left = (ax + 1 + gx) % w;
                let u_left = row_base + tx_left;
                let mut pref = self.horiz_prefer_cut[u_left];
                if gx == 0 {
                    pref ^= spins[u_left] != 0;
                } else if gx == iw {
                    let tx_right = (ax + 2 + gx) % w;
                    pref ^= spins[row_base + tx_right] != 0;
                }
                prefer_cut_eff_h[iy * dw + gx] = pref;
                if pref {
                    face_odd[iy * dw + gx] ^= true;
                    face_odd[(iy + 1) * dw + gx] ^= true;
                }
            }
        }

        for gy in 0..dh {
            let ty_top = (ay + 1 + gy) % h;
            let top_base = ty_top * w;
            let ty_bot = (ay + 2 + gy) % h;
            let bot_base = ty_bot * w;
            for ix in 0..iw {
                let tx = (ax + 2 + ix) % w;
                let u_top = top_base + tx;
                let mut pref = self.vert_prefer_cut[u_top];
                if gy == 0 {
                    pref ^= spins[u_top] != 0;
                } else if gy == ih {
                    pref ^= spins[bot_base + tx] != 0;
                }
                if pref {
                    face_odd[gy * dw + ix] ^= true;
                    face_odd[gy * dw + ix + 1] ^= true;
                }
            }
        }

        let defects: Vec<NodeId> = face_odd
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
            .collect();
        assert_eq!(defects.len() % 2, 0);
        (defects, prefer_cut_eff_h)
    }

    fn apply_window_solution_to_spins(
        &self,
        spins: &mut [u8],
        ax: usize,
        ay: usize,
        prefer_cut_eff_h: &[bool],
        pairs: &[warpblossom::MatchedPair],
    ) {
        let w = self.w;
        let h = self.h;
        let iw = w - 2;
        let ih = h - 2;
        let dw = iw + 1;
        let mut repaired_h = vec![false; dw * ih];

        for p in pairs {
            let f1 = p.u.index();
            let f2 = p.v.expect("closed window pair").index();
            let x2 = f2 % dw;
            let mut y = f1 / dw;
            let y2 = f2 / dw;
            while y < y2 {
                repaired_h[y * dw + x2] ^= true;
                y += 1;
            }
            while y > y2 {
                y -= 1;
                repaired_h[y * dw + x2] ^= true;
            }
        }

        for iy in 0..ih {
            let ty = (ay + 2 + iy) % h;
            let row_h = iy * dw;
            let mut cur = (prefer_cut_eff_h[row_h] ^ repaired_h[row_h]) as u8;
            spins[ty * w + (ax + 2) % w] = cur;
            for ix in 1..iw {
                cur ^= (prefer_cut_eff_h[row_h + ix] ^ repaired_h[row_h + ix]) as u8;
                spins[ty * w + (ax + 2 + ix) % w] = cur;
            }
        }
    }

    fn subwindow_defects_l_minus_2(
        &self,
        rng: &mut ChaCha8Rng,
        ox: usize,
        oy: usize,
    ) -> Vec<NodeId> {
        let w = self.w;
        let h = self.h;
        let dw = w - 2;
        let dh = h - 2;
        let torus_def = self.torus_defects();
        let mut torus_odd = vec![false; w * h];
        for d in torus_def {
            torus_odd[d.index()] = true;
        }
        let mut face_odd = vec![false; dw * dh];
        for gy in 0..dh {
            let ty = (oy + gy) % h;
            for gx in 0..dw {
                let tx = (ox + gx) % w;
                let mut odd = torus_odd[ty * w + tx];
                if (gx == 0 || gx + 1 == dw || gy == 0 || gy + 1 == dh)
                    && rng.random::<f64>() < 0.35
                {
                    odd ^= true;
                }
                face_odd[gy * dw + gx] = odd;
            }
        }
        let mut defects: Vec<NodeId> = face_odd
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
            .collect();
        if (defects.len() & 1) != 0 {
            let toggle_id = NodeId(0);
            if let Some(pos) = defects.iter().position(|&d| d == toggle_id) {
                defects.swap_remove(pos);
            } else {
                defects.push(toggle_id);
            }
        }
        defects
    }
}

fn mutate_defects_delta(
    rng: &mut ChaCha8Rng,
    n: usize,
    old_defects: &[NodeId],
    delta_frac: f64,
    require_even: bool,
) -> Vec<NodeId> {
    let mut mask = vec![false; n];
    for &d in old_defects {
        mask[d.index()] = true;
    }
    let flips = ((n as f64) * delta_frac).round().max(2.0) as usize;
    for _ in 0..flips {
        let u = rng.random_range(0..n);
        mask[u] ^= true;
    }
    let mut out: Vec<NodeId> = mask
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
        .collect();
    if require_even && (out.len() & 1) != 0 {
        let u = rng.random_range(0..n) as u32;
        if let Some(pos) = out.iter().position(|&d| d.0 == u) {
            out.swap_remove(pos);
        } else {
            out.push(NodeId(u));
        }
    }
    out
}

#[test]
fn warm_start_edge_cases_and_error_handling() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xFA12_ED6E);
    let topo = Topology::TorusGrid2D {
        width: 16,
        height: 16,
    };
    let mut solver =
        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, SolverConfig::default())
            .expect("solver");
    let defects = gen_pm1_spin_glass_torus_defects(&mut rng, 16, 16);
    let (sol0, warm0) = solver
        .solve_with_warm_state(&defects, None)
        .expect("cold warm_state");

    let (sol_same, warm_same, cert_same) = solver
        .re_solve_incremental_with_certificate(&warm0, &defects, None)
        .expect("identical warm solve");
    solver
        .verify_certificate(&defects, None, &sol_same, &cert_same)
        .expect("valid cert");
    assert_eq!(sol_same.total_weight, sol0.total_weight);
    assert_eq!(sol_same.stats.warm_start_unmatched_paths, 0);
    assert!((warm_same.retained_pair_fraction() - 1.0).abs() < 1e-12);
    assert_eq!(warm_same.released_defects(), 0);

    let mut inverted = Vec::new();
    let mut is_old = vec![false; 256];
    for &d in &defects {
        is_old[d.index()] = true;
    }
    for (u, &old) in is_old.iter().enumerate() {
        if !old {
            inverted.push(NodeId(u as u32));
        }
    }
    if (inverted.len() & 1) != 0 {
        inverted.pop();
    }
    let (sol_inv, _warm_inv, cert_inv) = solver
        .re_solve_incremental_with_certificate(&warm0, &inverted, None)
        .expect("100pct dirty warm solve");
    solver
        .verify_certificate(&inverted, None, &sol_inv, &cert_inv)
        .expect("valid cert");
    assert_eq!(
        sol_inv.total_weight,
        fusion_blossom_oracle(topo, &inverted, None)
    );

    let (sol_empty, warm_empty, cert_empty) = solver
        .re_solve_incremental_with_certificate(&warm0, &[], None)
        .expect("empty warm solve");
    solver
        .verify_certificate(&[], None, &sol_empty, &cert_empty)
        .expect("valid empty cert");
    assert_eq!(sol_empty.total_weight, 0);

    let (sol_back, _warm_back, cert_back) = solver
        .re_solve_incremental_with_certificate(&warm_empty, &defects, None)
        .expect("from empty warm solve");
    solver
        .verify_certificate(&defects, None, &sol_back, &cert_back)
        .expect("valid back cert");
    assert_eq!(sol_back.total_weight, sol0.total_weight);

    let shift = SeamShift {
        axis: SeamAxis::VerticalX,
        old_seam_index: 3,
        new_seam_index: 9,
        dirty_margin: 1,
        dirty_nodes: vec![NodeId(0), NodeId(17)],
    };
    let shifted_defects = mutate_defects_delta(&mut rng, 256, &defects, 0.05, true);
    let (sol_sh, _warm_sh, cert_sh) = solver
        .re_solve_shifted_window_with_certificate(&warm0, &shift, &shifted_defects, None)
        .expect("seam shift solve");
    solver
        .verify_certificate(&shifted_defects, None, &sol_sh, &cert_sh)
        .expect("valid shift cert");
    assert_eq!(
        sol_sh.total_weight,
        fusion_blossom_oracle(topo, &shifted_defects, None)
    );

    let planar_same = Topology::PlanarGrid2D {
        width: 16,
        height: 16,
        boundary_mode: BoundaryMode::Free,
    };
    let mut planar_solver =
        WarpBlossomSolver::new(planar_same, WeightMode::UnitWeight, SolverConfig::default())
            .expect("planar solver");
    let (sol_cut, _warm_cut, cert_cut) = planar_solver
        .re_solve_shifted_window_with_certificate(&warm0, &shift, &shifted_defects, None)
        .expect("torus to same-size planar");
    planar_solver
        .verify_certificate(&shifted_defects, None, &sol_cut, &cert_cut)
        .expect("valid cut cert");
    assert_eq!(
        sol_cut.total_weight,
        fusion_blossom_oracle(planar_same, &shifted_defects, None)
    );

    let mut wrong_dim_solver = WarpBlossomSolver::new(
        Topology::PlanarGrid2D {
            width: 12,
            height: 12,
            boundary_mode: BoundaryMode::Free,
        },
        WeightMode::UnitWeight,
        SolverConfig::default(),
    )
    .expect("wrong dim");
    assert_eq!(
        wrong_dim_solver
            .re_solve_shifted_window(&warm0, &shift, &[], None)
            .unwrap_err(),
        WarpError::TopologyMismatch
    );

    let mut wrong_wt_solver = WarpBlossomSolver::new(
        topo,
        WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
        SolverConfig::default(),
    )
    .expect("wrong wt");
    assert_eq!(
        wrong_wt_solver
            .re_solve_incremental(&warm0, &[], None)
            .unwrap_err(),
        WarpError::TopologyMismatch
    );

    let (_, planar_no_place) = planar_solver
        .solve_with_warm_state(&defects, None)
        .expect("planar cold");
    assert_eq!(
        planar_solver
            .re_solve_window(
                &planar_no_place,
                WindowPlacement::from_origin(16, 16, 0, 0),
                &defects,
                None
            )
            .unwrap_err(),
        WarpError::TopologyMismatch
    );

    assert_eq!(
        solver
            .re_solve_incremental(&warm0, &[NodeId(0)], None)
            .unwrap_err(),
        WarpError::OddDefectCount
    );
    assert_eq!(
        solver
            .re_solve_incremental(&warm0, &[NodeId(0), NodeId(0)], None)
            .unwrap_err(),
        WarpError::DuplicateDefect
    );
    assert_eq!(
        solver
            .re_solve_incremental(&warm0, &[NodeId(0), NodeId(256)], None)
            .unwrap_err(),
        WarpError::OutOfBoundsNode
    );
}

#[test]
fn warm_start_oracle_fuzz_450_instances_kw_windows_and_deltas() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3333_F022_0450);
    let mut total_checked = 0usize;

    let kw_sizes = [10u32, 16, 24, 32, 48, 64, 100, 200];
    for &l in &kw_sizes {
        let lu = l as usize;
        let reps = if l <= 24 {
            12usize
        } else if l <= 48 {
            8usize
        } else if l <= 64 {
            5usize
        } else if l == 100 {
            4usize
        } else {
            1usize
        };
        let torus_topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let kw_topo = Topology::PlanarGrid2D {
            width: l - 1,
            height: l - 1,
            boundary_mode: BoundaryMode::Free,
        };
        let sub_topo = Topology::PlanarGrid2D {
            width: l - 2,
            height: l - 2,
            boundary_mode: BoundaryMode::Free,
        };

        for r in 0..reps {
            let inst = KwTorusInstance::random(&mut rng, lu, lu);
            let torus_def = inst.torus_defects();
            let torus_threads = if r % 2 == 0 && l >= 16 { 4 } else { 1 };
            let mut torus_solver = WarpBlossomSolver::new(
                torus_topo,
                WeightMode::UnitWeight,
                SolverConfig {
                    parallel_threads: torus_threads,
                    ..SolverConfig::default()
                },
            )
            .expect("torus solver");
            let (_torus_sol, torus_warm) = torus_solver
                .solve_with_warm_state(&torus_def, None)
                .expect("torus warm_state");

            let retain_blossoms = (r % 3) != 2;
            let mut win_solver = WarpBlossomSolver::new(
                kw_topo,
                WeightMode::UnitWeight,
                SolverConfig {
                    parallel_threads: if l >= 64 { 4 } else { 1 },
                    warm_start_retain_blossoms: retain_blossoms,
                    ..SolverConfig::default()
                },
            )
            .expect("win solver");
            let mut cold_solver = WarpBlossomSolver::new(
                kw_topo,
                WeightMode::UnitWeight,
                SolverConfig {
                    parallel_threads: if l >= 64 { 4 } else { 1 },
                    ..SolverConfig::default()
                },
            )
            .expect("cold solver");

            let mut spins: Vec<u8> = (0..(lu * lu))
                .map(|_| u8::from(rng.random::<bool>()))
                .collect();
            let anchors = [
                (0usize, 0usize),
                (lu / 4, lu / 4),
                (lu / 2, lu / 2),
                ((3 * lu) / 4, (3 * lu) / 4),
            ];

            let mut prev_warm = torus_warm.clone();
            for (win_idx, &(ax, ay)) in anchors.iter().enumerate() {
                let (w_def, eff_h) = inst.kw_window_defects_and_eff_h(&spins, ax, ay);
                let placement =
                    WindowPlacement::from_kw_anchor(l, l, ax as u32, ay as u32);
                let (warm_sol, next_warm, warm_cert) = win_solver
                    .re_solve_window_with_certificate(&prev_warm, placement, &w_def, None)
                    .expect("warm kw window");
                win_solver
                    .verify_certificate(&w_def, None, &warm_sol, &warm_cert)
                    .expect("kw cert valid");

                let cold_sol = cold_solver.solve(&w_def, None).expect("cold kw window");
                assert_eq!(
                    warm_sol.total_weight, cold_sol.total_weight,
                    "KW warm vs cold mismatch at L={} rep={} win={}",
                    l, r, win_idx
                );
                let oracle_w = fusion_blossom_oracle(kw_topo, &w_def, None);
                assert_eq!(
                    warm_sol.total_weight, oracle_w,
                    "KW warm vs fusion mismatch at L={} rep={} win={}",
                    l, r, win_idx
                );

                if retain_blossoms && l >= 64 {
                    assert!(
                        next_warm.retained_pair_fraction() > 0.70,
                        "expected >70% retention at L={} win={}, got {:.2}%",
                        l,
                        win_idx,
                        next_warm.retained_pair_fraction() * 100.0
                    );
                }

                inst.apply_window_solution_to_spins(&mut spins, ax, ay, &eff_h, &warm_sol.pairs);
                prev_warm = next_warm;
                total_checked += 1;
            }

            if l <= 64 {
                let ox = rng.random_range(0..lu);
                let oy = rng.random_range(0..lu);
                let sub_def = inst.subwindow_defects_l_minus_2(&mut rng, ox, oy);
                let mut sub_solver = WarpBlossomSolver::new(
                    sub_topo,
                    WeightMode::UnitWeight,
                    SolverConfig::default(),
                )
                .expect("sub solver");
                let placement = WindowPlacement::from_origin(l, l, ox as u32, oy as u32);
                let (sub_sol, _sub_warm, sub_cert) = sub_solver
                    .re_solve_window_with_certificate(&torus_warm, placement, &sub_def, None)
                    .expect("L-2 subwindow warm");
                sub_solver
                    .verify_certificate(&sub_def, None, &sub_sol, &sub_cert)
                    .expect("L-2 cert valid");
                let cold_sub = sub_solver.solve(&sub_def, None).expect("cold L-2");
                assert_eq!(sub_sol.total_weight, cold_sub.total_weight);
                assert_eq!(
                    sub_sol.total_weight,
                    fusion_blossom_oracle(sub_topo, &sub_def, None)
                );
                total_checked += 1;
            }
        }
    }

    let delta_sizes = [10u32, 16, 24, 32, 48, 64, 100];
    let deltas = [0.01f64, 0.05, 0.10];
    for &l in &delta_sizes {
        let lu = l as usize;
        let n = lu * lu;
        let reps = if l <= 32 {
            9usize
        } else if l <= 64 {
            6usize
        } else {
            3usize
        };
        for r in 0..reps {
            let topo = match (r + lu) % 3 {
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
            let require_even = !topo.has_open_boundary();
            let base_def = if topo.is_torus() && r % 2 == 0 {
                gen_pm1_spin_glass_torus_defects(&mut rng, lu, lu)
            } else {
                gen_random_defects(&mut rng, n, 0.50, require_even)
            };
            let mut solver = WarpBlossomSolver::new(
                topo,
                WeightMode::UnitWeight,
                SolverConfig {
                    parallel_threads: if r % 2 == 0 && l >= 16 { 4 } else { 1 },
                    warm_start_retain_blossoms: (r % 4) != 3,
                    ..SolverConfig::default()
                },
            )
            .expect("delta solver");
            let (_, mut warm) = solver
                .solve_with_warm_state(&base_def, None)
                .expect("base warm");
            let mut cur_def = base_def;

            for &delta in &deltas {
                let next_def = mutate_defects_delta(&mut rng, n, &cur_def, delta, require_even);
                let (w_sol, next_warm, w_cert) = solver
                    .re_solve_incremental_with_certificate(&warm, &next_def, None)
                    .expect("delta warm");
                solver
                    .verify_certificate(&next_def, None, &w_sol, &w_cert)
                    .expect("delta cert valid");
                let cold_sol = solver.solve(&next_def, None).expect("delta cold");
                assert_eq!(w_sol.total_weight, cold_sol.total_weight);
                assert_eq!(
                    w_sol.total_weight,
                    fusion_blossom_oracle(topo, &next_def, None)
                );
                warm = next_warm;
                cur_def = next_def;
                total_checked += 1;
            }
        }
    }

    for &(w, h, is_torus, open_b) in &[
        (12u32, 12u32, false, false),
        (12, 12, false, true),
        (12, 12, true, false),
        (20, 20, true, false),
        (20, 20, false, false),
        (20, 20, false, true),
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
        let wm = WeightMode::SmallIntegerWeight { max_edge_weight: 7 };

        for r in 0..8 {
            let mut ew = GridEdgeWeights {
                horizontal: (0..h_len).map(|_| rng.random_range(1..=7u16)).collect(),
                vertical: (0..v_len).map(|_| rng.random_range(1..=7u16)).collect(),
            };
            let base_def = gen_random_defects(&mut rng, wu * hu, 0.35, !open_b);
            let mut solver = WarpBlossomSolver::new(
                topo,
                wm,
                SolverConfig {
                    parallel_threads: if r % 2 == 0 { 4 } else { 1 },
                    ..SolverConfig::default()
                },
            )
            .expect("weighted solver");
            let (_, warm0) = solver
                .solve_with_warm_state(&base_def, Some(&ew))
                .expect("weighted base");

            let new_def = mutate_defects_delta(&mut rng, wu * hu, &base_def, 0.05, !open_b);
            for _ in 0..5 {
                let hi = rng.random_range(0..h_len);
                ew.horizontal[hi] = rng.random_range(1..=7u16);
                let vi = rng.random_range(0..v_len);
                ew.vertical[vi] = rng.random_range(1..=7u16);
            }
            let (w_sol, _warm1, w_cert) = solver
                .re_solve_incremental_with_certificate(&warm0, &new_def, Some(&ew))
                .expect("weighted warm");
            solver
                .verify_certificate(&new_def, Some(&ew), &w_sol, &w_cert)
                .expect("weighted cert valid");
            let cold_sol = solver.solve(&new_def, Some(&ew)).expect("weighted cold");
            assert_eq!(w_sol.total_weight, cold_sol.total_weight);
            assert_eq!(
                w_sol.total_weight,
                fusion_blossom_oracle(topo, &new_def, Some(&ew))
            );
            total_checked += 1;
        }
    }

    assert!(
        total_checked >= 450,
        "expected >= 450 warm-start oracle fuzz instances, ran {}",
        total_checked
    );
}
