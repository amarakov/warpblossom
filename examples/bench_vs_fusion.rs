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

fn bench_fusion_cold(topology: Topology, defects: &[NodeId]) -> (u64, f64) {
    let labeled: Vec<VertexIndex> = defects.iter().map(|d| d.0 as VertexIndex).collect();
    let handle = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let t0 = Instant::now();
            let init = build_fusion_initializer(topology);
            let mut dual = DualModuleSerial::new_empty(&init);
            let mut primal = PrimalModuleSerialPtr::new_empty(&init);
            let iface = DualModuleInterfacePtr::new_empty();
            let syn = SyndromePattern::new_vertices(labeled);
            primal.solve(&iface, &syn, &mut dual);
            let _pm = primal.perfect_matching(&iface, &mut dual);
            let dual_sum = iface.sum_dual_variables();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            ((dual_sum / 2) as u64, ms)
        })
        .expect("spawn fusion thread");
    handle.join().expect("join fusion thread")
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

fn bench_warp_cold(topology: Topology, defects: &[NodeId]) -> (u64, f64, usize, u32, u32) {
    let cfg = SolverConfig {
        enable_dist1_prematch: true,
        verify_certificate_debug: false,
        ..SolverConfig::default()
    };
    let t0 = Instant::now();
    let mut solver =
        WarpBlossomSolver::new(topology, WeightMode::UnitWeight, cfg).expect("valid solver");
    let sol = solver.solve(defects, None).expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (
        sol.total_weight,
        ms,
        sol.pairs.len(),
        sol.stats.dist1_prematched_pairs,
        sol.stats.blossoms_created,
    )
}

fn bench_warp_solve_only(
    solver: &mut WarpBlossomSolver,
    defects: &[NodeId],
) -> (u64, f64) {
    let t0 = Instant::now();
    let sol = solver.solve(defects, None).expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (sol.total_weight, ms)
}

fn run_suite(label: &str, is_torus: bool, sizes: &[u32], include_l500_warp: bool) {
    println!("=== {} (50% dense defects, single-threaded) ===", label);
    println!(
        "{:>5} {:>8} {:>8} | {:>10} {:>10} {:>8} | {:>10} {:>10} {:>8} | {:>7} {:>8}",
        "L",
        "N",
        "Defects",
        "FusCold_ms",
        "WrpCold_ms",
        "SpdCold",
        "FusSlv_ms",
        "WrpSlv_ms",
        "SpdSlv",
        "Pre%",
        "Blossoms"
    );

    let mut warp_points: Vec<(f64, f64)> = Vec::new();
    let mut fusion_points: Vec<(f64, f64)> = Vec::new();

    for &l in sizes {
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
        let trials = if l <= 64 {
            5usize
        } else if l <= 100 {
            3usize
        } else {
            2usize
        };

        let mut rng = ChaCha8Rng::seed_from_u64(0xBE4C_0000 + u64::from(l) + if is_torus { 1 } else { 1000 });
        let mut solver = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                enable_dist1_prematch: true,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("solver");

        let mut sum_fc = 0.0;
        let mut sum_wc = 0.0;
        let mut sum_fs = 0.0;
        let mut sum_ws = 0.0;
        let mut last_defects = 0usize;
        let mut last_pre_pct = 0.0;
        let mut last_blossoms = 0u32;

        for _ in 0..trials {
            let defects = if is_torus {
                gen_pm1_spin_glass_torus_defects(&mut rng, l as usize)
            } else {
                gen_planar_50pct_defects(&mut rng, l as usize)
            };
            last_defects = defects.len();

            let (fw_c, fc_ms) = bench_fusion_cold(topo, &defects);
            let (fw_s, fs_ms) = bench_fusion_solve_only(topo, &defects);
            assert_eq!(fw_c, fw_s);

            let (ww_c, wc_ms, _pairs, pre, blos) = bench_warp_cold(topo, &defects);
            let (ww_s, ws_ms) = bench_warp_solve_only(&mut solver, &defects);
            assert_eq!(ww_c, fw_c, "MISMATCH at L={}", l);
            assert_eq!(ww_s, fw_c, "MISMATCH at L={}", l);

            let (sol_cert, cert) = solver
                .solve_with_certificate(&defects, None)
                .expect("cert solve");
            solver
                .verify_certificate(&defects, None, &sol_cert, &cert)
                .expect("cert valid");
            assert_eq!(sol_cert.total_weight, fw_c);

            sum_fc += fc_ms;
            sum_wc += wc_ms;
            sum_fs += fs_ms;
            sum_ws += ws_ms;
            last_pre_pct = if defects.is_empty() {
                0.0
            } else {
                (f64::from(pre) * 2.0 / (defects.len() as f64)) * 100.0
            };
            last_blossoms = blos;
        }

        let fc = sum_fc / (trials as f64);
        let wc = sum_wc / (trials as f64);
        let fs = sum_fs / (trials as f64);
        let ws = sum_ws / (trials as f64);
        let n = u64::from(l) * u64::from(l);
        println!(
            "{:>5} {:>8} {:>8} | {:>10.2} {:>10.2} {:>7.2}x | {:>10.2} {:>10.2} {:>7.2}x | {:>6.1}% {:>8}",
            l,
            n,
            last_defects,
            fc,
            wc,
            fc / wc,
            fs,
            ws,
            fs / ws,
            last_pre_pct,
            last_blossoms
        );
        warp_points.push((n as f64, ws));
        fusion_points.push((n as f64, fs));
    }

    if include_l500_warp {
        let l = 500u32;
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
        let mut rng = ChaCha8Rng::seed_from_u64(0xBE4C_0500 + if is_torus { 1 } else { 1000 });
        let defects = if is_torus {
            gen_pm1_spin_glass_torus_defects(&mut rng, l as usize)
        } else {
            gen_planar_50pct_defects(&mut rng, l as usize)
        };
        let (ww_c, wc_ms, _pairs, pre, blos) = bench_warp_cold(topo, &defects);
        let mut solver = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                enable_dist1_prematch: true,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("solver");
        let (ww_s, ws_ms) = bench_warp_solve_only(&mut solver, &defects);
        assert_eq!(ww_c, ww_s);
        let t_cert = Instant::now();
        let (sol_cert, cert) = solver
            .solve_with_certificate(&defects, None)
            .expect("cert solve L=500");
        solver
            .verify_certificate(&defects, None, &sol_cert, &cert)
            .expect("cert valid L=500");
        let cert_ms = t_cert.elapsed().as_secs_f64() * 1000.0;
        let pre_pct = (f64::from(pre) * 2.0 / (defects.len() as f64)) * 100.0;
        println!(
            "{:>5} {:>8} {:>8} | {:>10} {:>10.2} {:>8} | {:>10} {:>10.2} {:>8} | {:>6.1}% {:>8} (cert_total={:.1}ms, W={})",
            l,
            u64::from(l) * u64::from(l),
            defects.len(),
            "-",
            wc_ms,
            "-",
            "-",
            ws_ms,
            "-",
            pre_pct,
            blos,
            cert_ms,
            ww_c
        );
        warp_points.push((250_000.0, ws_ms));
    }

    if warp_points.len() >= 2 {
        let (n1, t1) = warp_points[1];
        let (n2, t2) = *warp_points.last().unwrap();
        let alpha_w = (t2 / t1).ln() / (n2 / n1).ln();
        let (fn1, ft1) = fusion_points[1];
        let (fn2, ft2) = *fusion_points.last().unwrap();
        let alpha_f = (ft2 / ft1).ln() / (fn2 / fn1).ln();
        println!(
            "Empirical scaling exponent alpha (T ~ N^alpha): warpblossom = {:.3}, fusion-blossom = {:.3}\n",
            alpha_w, alpha_f
        );
    }
}

fn main() {
    let sizes = [32u32, 64, 100, 200, 300];
    run_suite("TorusGrid2D +-1 Spin Glass", true, &sizes, true);
    run_suite("PlanarGrid2D Free 50% Window", false, &sizes, true);
}
