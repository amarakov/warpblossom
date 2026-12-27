use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::time::Instant;
use warpblossom::{
    BoundaryMode, MatchedPair, NodeId, SolverConfig, Topology, WarpBlossomSolver, WeightMode,
    WindowPlacement,
};

struct KwTorusBench {
    w: usize,
    h: usize,
    horiz_prefer_cut: Vec<bool>,
    vert_prefer_cut: Vec<bool>,
}

impl KwTorusBench {
    fn random(rng: &mut ChaCha8Rng, l: usize) -> Self {
        let n = l * l;
        let horiz_prefer_cut: Vec<bool> = (0..n).map(|_| rng.random::<bool>()).collect();
        let vert_prefer_cut: Vec<bool> = (0..n).map(|_| rng.random::<bool>()).collect();
        Self {
            w: l,
            h: l,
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

    fn project_torus_mwpm_spins(
        &self,
        pairs: &[MatchedPair],
        winding: [bool; 2],
        seam_x: usize,
        seam_y: usize,
    ) -> Vec<u8> {
        let w = self.w;
        let h = self.h;
        let n = w * h;
        let mut repaired_h = vec![false; n];
        let mut repaired_v = vec![false; n];

        for p in pairs {
            let f1 = p.u.index();
            let f2 = p.v.expect("torus pair").index();
            let mut x = f1 % w;
            let mut y = f1 / w;
            let x2 = f2 % w;
            let y2 = f2 / w;

            let dx_fwd = (x2 + w - x) % w;
            let dx_bwd = (x + w - x2) % w;
            if dx_fwd <= dx_bwd {
                for _ in 0..dx_fwd {
                    let nx = (x + 1) % w;
                    repaired_v[y * w + nx] ^= true;
                    x = nx;
                }
            } else {
                for _ in 0..dx_bwd {
                    repaired_v[y * w + x] ^= true;
                    x = (x + w - 1) % w;
                }
            }

            let dy_fwd = (y2 + h - y) % h;
            let dy_bwd = (y + h - y2) % h;
            if dy_fwd <= dy_bwd {
                for _ in 0..dy_fwd {
                    let ny = (y + 1) % h;
                    repaired_h[ny * w + x] ^= true;
                    y = ny;
                }
            } else {
                for _ in 0..dy_bwd {
                    repaired_h[y * w + x] ^= true;
                    y = (y + h - 1) % h;
                }
            }
        }

        let cut_x = winding[0];
        let cut_y = winding[1];
        let sx = seam_x % w;
        let sy = seam_y % h;

        let mut visited = vec![false; n];
        let mut spins = vec![0u8; n];
        let mut queue = Vec::with_capacity(n);
        visited[0] = true;
        spins[0] = 0;
        queue.push(0usize);

        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let y = u / w;
            let x = u % w;
            let su = spins[u];

            if !(cut_x && x == sx) {
                let v = y * w + (x + 1) % w;
                let parity = (self.horiz_prefer_cut[u] ^ repaired_h[u]) as u8;
                if !visited[v] {
                    visited[v] = true;
                    spins[v] = su ^ parity;
                    queue.push(v);
                }
            }
            let lx = (x + w - 1) % w;
            if !(cut_x && lx == sx) {
                let v = y * w + lx;
                let parity = (self.horiz_prefer_cut[v] ^ repaired_h[v]) as u8;
                if !visited[v] {
                    visited[v] = true;
                    spins[v] = su ^ parity;
                    queue.push(v);
                }
            }
            if !(cut_y && y == sy) {
                let v = ((y + 1) % h) * w + x;
                let parity = (self.vert_prefer_cut[u] ^ repaired_v[u]) as u8;
                if !visited[v] {
                    visited[v] = true;
                    spins[v] = su ^ parity;
                    queue.push(v);
                }
            }
            let uy = (y + h - 1) % h;
            if !(cut_y && uy == sy) {
                let v = uy * w + x;
                let parity = (self.vert_prefer_cut[v] ^ repaired_v[v]) as u8;
                if !visited[v] {
                    visited[v] = true;
                    spins[v] = su ^ parity;
                    queue.push(v);
                }
            }
        }

        spins
    }

    fn apply_window_solution_to_spins(
        &self,
        spins: &mut [u8],
        ax: usize,
        ay: usize,
        prefer_cut_eff_h: &[bool],
        pairs: &[MatchedPair],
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
}

fn main() {
    let threads = std::env::var("WARP_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    let warm_tile_grid = std::env::var("WARP_WARM_TILES").ok().and_then(|s| {
        let mut parts = s.split('x');
        let tx = parts.next()?.parse::<u32>().ok()?;
        let ty = parts.next()?.parse::<u32>().ok()?;
        Some((tx, ty))
    });
    let from_torus = std::env::var_os("WARP_FROM_TORUS").is_some();

    let only_l = std::env::var("WARP_ONLY_L")
        .ok()
        .and_then(|s| s.parse::<u32>().ok());
    let sizes = [100u32, 200, 300, 500, 1000];
    println!(
        "=== CERT-KW 4-Window Shifted Warm-Start Benchmark (50% +-1 Torus, m2={}c) ===",
        threads
    );
    println!(
        "{:>5} {:>4} {:>8} {:>9} {:>9} | {:>10} {:>10} {:>10} | {:>8} {:>8} | {:>5}",
        "L",
        "Win",
        "Defects",
        "Released",
        "Retained",
        "m1_1c_ms",
        "m2_8c_ms",
        "m3_wrm_ms",
        "m3/m1",
        "m3/m2",
        "Cert"
    );

    let mut summary_rows: Vec<(u32, f64, f64, f64, f64, f64)> = Vec::new();

    for &l in &sizes {
        if let Some(target) = only_l {
            if l != target {
                continue;
            }
        }
        let lu = l as usize;
        let mut rng = ChaCha8Rng::seed_from_u64(0xC327_0000 + u64::from(l));
        let inst = KwTorusBench::random(&mut rng, lu);
        let torus_def = inst.torus_defects();

        let torus_topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };
        let kw_topo = Topology::PlanarGrid2D {
            width: l - 1,
            height: l - 1,
            boundary_mode: BoundaryMode::Free,
        };

        let mut torus_solver = WarpBlossomSolver::new(
            torus_topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("torus solver");
        let t_tor = Instant::now();
        let (torus_sol, torus_warm) = torus_solver
            .solve_with_warm_state(&torus_def, None)
            .expect("torus warm");
        let torus_ms = t_tor.elapsed().as_secs_f64() * 1000.0;
        let winding = torus_sol.homology_winding.unwrap_or([false, false]);
        let mut spins = inst.project_torus_mwpm_spins(&torus_sol.pairs, winding, lu / 2, lu / 2);

        let mut solver_m1 = WarpBlossomSolver::new(
            kw_topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 1,
                tile_grid: None,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("m1 solver");

        let mut solver_m2 = WarpBlossomSolver::new(
            kw_topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("m2 solver");

        let mut solver_m3 = WarpBlossomSolver::new(
            kw_topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                tile_grid: warm_tile_grid,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("m3 solver");

        let anchors = [
            (0usize, 0usize),
            (lu / 4, lu / 4),
            (lu / 2, lu / 2),
            ((3 * lu) / 4, (3 * lu) / 4),
        ];

        let mut prev_warm = torus_warm.clone();
        let mut sum_m1 = 0.0f64;
        let mut sum_m2 = 0.0f64;
        let mut sum_m3 = 0.0f64;
        let mut sum_ret = 0.0f64;

        for (win_idx, &(ax, ay)) in anchors.iter().enumerate() {
            let (w_def, eff_h) = inst.kw_window_defects_and_eff_h(&spins, ax, ay);
            let placement = WindowPlacement::from_kw_anchor(l, l, ax as u32, ay as u32);

            let t1 = Instant::now();
            let sol_m1 = solver_m1.solve(&w_def, None).expect("m1 cold");
            let ms_m1 = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            let sol_m2 = solver_m2.solve(&w_def, None).expect("m2 cold");
            let ms_m2 = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let (sol_m3, next_warm) = solver_m3
                .re_solve_window(&prev_warm, placement, &w_def, None)
                .expect("m3 warm");
            let ms_m3 = t3.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(sol_m1.total_weight, sol_m2.total_weight);
            assert_eq!(sol_m3.total_weight, sol_m2.total_weight);

            let (sol_chk, _w_chk, cert_chk) = solver_m3
                .re_solve_window_with_certificate(&prev_warm, placement, &w_def, None)
                .expect("m3 cert check");
            solver_m3
                .verify_certificate(&w_def, None, &sol_chk, &cert_chk)
                .expect("m3 cert valid");
            assert_eq!(sol_chk.total_weight, sol_m2.total_weight);

            let ret_pct = next_warm.retained_pair_fraction() * 100.0;
            println!(
                "{:>5} {:>4} {:>8} {:>9} {:>8.2}% | {:>10.2} {:>10.2} {:>10.2} | {:>7.2}x {:>7.2}x | {:>5}",
                l,
                win_idx,
                w_def.len(),
                next_warm.released_defects(),
                ret_pct,
                ms_m1,
                ms_m2,
                ms_m3,
                ms_m1 / ms_m3,
                ms_m2 / ms_m3,
                "PASS"
            );

            sum_m1 += ms_m1;
            sum_m2 += ms_m2;
            sum_m3 += ms_m3;
            sum_ret += ret_pct;

            inst.apply_window_solution_to_spins(&mut spins, ax, ay, &eff_h, &sol_m3.pairs);
            if !from_torus {
                prev_warm = next_warm;
            }
        }

        summary_rows.push((l, torus_ms, sum_m1, sum_m2, sum_m3, sum_ret / 4.0));
        println!();
    }

    println!("=== 4-Window Cumulative Summary ===");
    println!(
        "{:>5} {:>10} | {:>10} {:>10} {:>10} | {:>9} {:>8} {:>8}",
        "L", "Torus8c_ms", "4Win_m1_ms", "4Win_m2_ms", "4Win_m3_ms", "AvgRet%", "m3/m1", "m3/m2"
    );
    for (l, tor_ms, s1, s2, s3, avg_ret) in summary_rows {
        println!(
            "{:>5} {:>10.2} | {:>10.2} {:>10.2} {:>10.2} | {:>8.2}% {:>7.2}x {:>7.2}x",
            l,
            tor_ms,
            s1,
            s2,
            s3,
            avg_ret,
            s1 / s3,
            s2 / s3
        );
    }

    println!();
    println!(
        "=== Localized Sparse Defect-Delta Warm-Start (0.1% toggled on 50% Torus, m2={}c) ===",
        threads
    );
    println!(
        "{:>5} {:>8} {:>9} {:>9} | {:>10} {:>10} {:>10} | {:>8} {:>8} | {:>5}",
        "L",
        "Defects",
        "Released",
        "Retained",
        "m1_1c_ms",
        "m2_8c_ms",
        "m3_wrm_ms",
        "m3/m1",
        "m3/m2",
        "Cert"
    );

    for &l in &sizes {
        if let Some(target) = only_l {
            if l != target {
                continue;
            }
        }
        let lu = l as usize;
        let n = lu * lu;
        let mut rng = ChaCha8Rng::seed_from_u64(0xDE17_0000 + u64::from(l));
        let inst = KwTorusBench::random(&mut rng, lu);
        let base_def = inst.torus_defects();
        let topo = Topology::TorusGrid2D {
            width: l,
            height: l,
        };

        let mut solver_m1 = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: 1,
                tile_grid: None,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("m1");
        let mut solver_m2 = WarpBlossomSolver::new(
            topo,
            WeightMode::UnitWeight,
            SolverConfig {
                parallel_threads: threads,
                verify_certificate_debug: false,
                ..SolverConfig::default()
            },
        )
        .expect("m2");

        let (_base_sol, base_warm) = solver_m2
            .solve_with_warm_state(&base_def, None)
            .expect("base warm");

        let mut mask = vec![false; n];
        for &d in &base_def {
            mask[d.index()] = true;
        }
        let n_flips = ((n as f64) * 0.001).round().max(4.0) as usize;
        for _ in 0..n_flips {
            let idx = rng.random_range(0..n);
            mask[idx] ^= true;
        }
        let mut new_def: Vec<NodeId> = mask
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| b.then_some(NodeId(i as u32)))
            .collect();
        if (new_def.len() & 1) != 0 {
            new_def.pop();
        }

        let t1 = Instant::now();
        let sol_m1 = solver_m1.solve(&new_def, None).expect("delta m1");
        let ms_m1 = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let sol_m2 = solver_m2.solve(&new_def, None).expect("delta m2");
        let ms_m2 = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let (sol_m3, warm_m3) = solver_m2
            .re_solve_incremental(&base_warm, &new_def, None)
            .expect("delta m3");
        let ms_m3 = t3.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(sol_m1.total_weight, sol_m2.total_weight);
        assert_eq!(sol_m3.total_weight, sol_m2.total_weight);

        let (sol_chk, _w_chk, cert_chk) = solver_m2
            .re_solve_incremental_with_certificate(&base_warm, &new_def, None)
            .expect("delta cert");
        solver_m2
            .verify_certificate(&new_def, None, &sol_chk, &cert_chk)
            .expect("delta cert valid");
        assert_eq!(sol_chk.total_weight, sol_m2.total_weight);

        println!(
            "{:>5} {:>8} {:>9} {:>8.2}% | {:>10.2} {:>10.2} {:>10.2} | {:>7.2}x {:>7.2}x | {:>5}",
            l,
            new_def.len(),
            warm_m3.released_defects(),
            warm_m3.retained_pair_fraction() * 100.0,
            ms_m1,
            ms_m2,
            ms_m3,
            ms_m1 / ms_m3,
            ms_m2 / ms_m3,
            "PASS"
        );
    }
}
