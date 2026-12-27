use fusion_blossom::dual_module::{DualModuleImpl, DualModuleInterfacePtr};
use fusion_blossom::dual_module_serial::DualModuleSerial;
use fusion_blossom::primal_module::PrimalModuleImpl;
use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;
use fusion_blossom::util::{SolverInitializer, SyndromePattern, VertexIndex};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::time::Instant;
use warpblossom::{
    BoundaryMode, NodeId, SolverConfig, Topology, WarpBlossomSolver, WeightMode,
};

fn gen_pm1_spin_glass_torus_defects(rng: &mut ChaCha8Rng, l: usize) -> Vec<NodeId> {
    let n = l * l;
    let mut odd = vec![false; n];
    for y in 0..l {
        let uy = (y + l - 1) % l;
        for x in 0..l {
            let lx = (x + l - 1) % l;
            let u = y * l + x;
            if rng.random::<bool>() {
                odd[u] ^= true;
                odd[uy * l + x] ^= true;
            }
            if rng.random::<bool>() {
                odd[u] ^= true;
                odd[y * l + lx] ^= true;
            }
        }
    }
    odd.into_iter()
        .enumerate()
        .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
        .collect()
}

fn gen_planar_50pct_defects(rng: &mut ChaCha8Rng, l: usize) -> Vec<NodeId> {
    let n = l * l;
    let mut defects = Vec::with_capacity(n / 2 + 1);
    for u in 0..n {
        if rng.random::<bool>() {
            defects.push(NodeId(u as u32));
        }
    }
    if (defects.len() & 1) != 0 {
        defects.pop();
    }
    defects
}

fn build_fusion_initializer(topology: Topology) -> SolverInitializer {
    let (w, h) = topology.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;
    let is_torus = topology.is_torus();
    let mut weighted_edges: Vec<(VertexIndex, VertexIndex, i32)> = Vec::with_capacity(2 * n);
    for y in 0..hu {
        for x in 0..wu {
            let u = (y * wu + x) as VertexIndex;
            if x + 1 < wu {
                weighted_edges.push((u, (y * wu + x + 1) as VertexIndex, 2));
            } else if is_torus {
                weighted_edges.push((u, (y * wu) as VertexIndex, 2));
            }
            if y + 1 < hu {
                weighted_edges.push((u, ((y + 1) * wu + x) as VertexIndex, 2));
            } else if is_torus {
                weighted_edges.push((u, x as VertexIndex, 2));
            }
        }
    }
    SolverInitializer {
        vertex_num: n as VertexIndex,
        weighted_edges,
        virtual_vertices: Vec::new(),
    }
}

fn bench_fusion_solve_only(topology: Topology, defects: &[NodeId]) -> (u64, f64) {
    let labeled: Vec<VertexIndex> = defects.iter().map(|d| d.0 as VertexIndex).collect();
    let handle = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let init = build_fusion_initializer(topology);
            let mut dual = DualModuleSerial::new_empty(&init);
            let mut primal = PrimalModuleSerialPtr::new_empty(&init);
            let iface = DualModuleInterfacePtr::new_empty();
            let syn = SyndromePattern::new_vertices(labeled);
            let t0 = Instant::now();
            primal.solve(&iface, &syn, &mut dual);
            let _pm = primal.perfect_matching(&iface, &mut dual);
            let dual_sum = iface.sum_dual_variables();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            ((dual_sum / 2) as u64, ms)
        })
        .expect("spawn fusion thread");
    handle.join().expect("join fusion thread")
}

fn bench_warp_solve_only(
    solver: &mut WarpBlossomSolver,
    defects: &[NodeId],
) -> (u64, f64, u32, u32) {
    let t0 = Instant::now();
    let sol = solver.solve(defects, None).expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (
        sol.total_weight,
        ms,
        sol.stats.dist1_prematched_pairs,
        sol.stats.tile_merge_rounds,
    )
}

fn run_suite(label: &str, is_torus: bool, threads: usize, tile_grid: Option<(u32, u32)>) {
    println!(
        "=== {} (50% dense defects, 1c vs {}c, tile_grid={:?}) ===",
        label, threads, tile_grid
    );
    println!(
        "{:>5} {:>9} {:>8} | {:>10} {:>10} {:>10} | {:>8} {:>8} | {:>6} {:>4}",
        "L",
        "N",
        "Defects",
        "Fus1c_ms",
        "Wrp1c_ms",
        "Wrp8c_ms",
        "8c/1c",
        "8c/Fus",
        "Cert",
        "Rnds"
    );

    let sizes = [64u32, 100, 200, 300, 500, 1000];

    for &l in &sizes {
        let topo = if is_torus {
            Topology::TorusGrid2D {
                width: l,
                height: l,
            }
        } else {
            Topology::PlanarGrid2D {
                width: l,
                height: l,
                boundary_mode: BoundaryMode::Free,
            }
        };
        let trials = if l <= 100 {
            3usize
        } else if l <= 300 {
            2usize
        } else {
            1usize
        };
        let run_fusion = l <= 300;

        let mut rng = ChaCha8Rng::seed_from_u64(
            0xBE4C_2000 + u64::from(l) + if is_torus { 1 } else { 1000 },
        );
        let mut solver_1c = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 1,
                tile_grid: None,
                enable_dist1_prematch: true,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("serial solver");
        let mut solver_mc = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                tile_grid,
                enable_dist1_prematch: true,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("parallel solver");

        let mut sum_fus = 0.0;
        let mut sum_1c = 0.0;
        let mut sum_mc = 0.0;
        let mut last_defects = 0usize;
        let mut last_rounds = 0u32;

        for t in 0..trials {
            let defects = if is_torus {
                gen_pm1_spin_glass_torus_defects(&mut rng, l as usize)
            } else {
                gen_planar_50pct_defects(&mut rng, l as usize)
            };
            last_defects = defects.len();

            let (w1, ms_1c, _pre1, _r1) = bench_warp_solve_only(&mut solver_1c, &defects);
            let (wm, ms_mc, _prem, rounds) = bench_warp_solve_only(&mut solver_mc, &defects);
            assert_eq!(w1, wm, "1c vs mc weight mismatch at L={}", l);
            last_rounds = rounds;

            if run_fusion {
                let (wf, ms_fus) = bench_fusion_solve_only(topo, &defects);
                assert_eq!(wf, wm, "fusion vs mc weight mismatch at L={}", l);
                sum_fus += ms_fus;
            }

            if t == 0 {
                let (sol_cert, cert) = solver_mc
                    .solve_with_certificate(&defects, None)
                    .expect("parallel cert solve");
                solver_mc
                    .verify_certificate(&defects, None, &sol_cert, &cert)
                    .expect("parallel cert valid");
                assert_eq!(sol_cert.total_weight, w1);
            }

            sum_1c += ms_1c;
            sum_mc += ms_mc;
        }

        let avg_1c = sum_1c / (trials as f64);
        let avg_mc = sum_mc / (trials as f64);
        let n = u64::from(l) * u64::from(l);

        if run_fusion {
            let avg_fus = sum_fus / (trials as f64);
            println!(
                "{:>5} {:>9} {:>8} | {:>10.2} {:>10.2} {:>10.2} | {:>7.2}x {:>7.2}x | {:>6} {:>4}",
                l,
                n,
                last_defects,
                avg_fus,
                avg_1c,
                avg_mc,
                avg_1c / avg_mc,
                avg_fus / avg_mc,
                "PASS",
                last_rounds
            );
        } else {
            println!(
                "{:>5} {:>9} {:>8} | {:>10} {:>10.2} {:>10.2} | {:>7.2}x {:>8} | {:>6} {:>4}",
                l,
                n,
                last_defects,
                "-",
                avg_1c,
                avg_mc,
                avg_1c / avg_mc,
                "-",
                "PASS",
                last_rounds
            );
        }
    }
    println!();
}

fn main() {
    let threads = std::env::var("WARP_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    let tile_grid = std::env::var("WARP_TILES").ok().and_then(|s| {
        let mut parts = s.split('x');
        let tx = parts.next()?.parse::<u32>().ok()?;
        let ty = parts.next()?.parse::<u32>().ok()?;
        Some((tx, ty))
    });
    run_suite("TorusGrid2D +-1 Spin Glass", true, threads, tile_grid);
    run_suite("PlanarGrid2D Free 50% Window", false, threads, tile_grid);
}
