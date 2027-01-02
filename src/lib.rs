pub mod arena;
pub mod bucket_queue;
pub mod certificate;
pub mod csr;
pub mod grid;
pub mod parallel_blossom;
pub mod prematch;
pub mod radix_heap;
pub mod serial_blossom;
pub mod spin_pool;
pub mod traits;
pub mod types;
pub mod warm_start;

use crate::arena::SolverArena;
use crate::certificate::{populate_grid_certificate_witnesses, verify_primal_dual_certificate};
use crate::grid::ImplicitGrid;
use crate::parallel_blossom::{should_use_parallel, solve_parallel_inner};
use crate::serial_blossom::solve_serial_inner;
use crate::warm_start::{
    build_warm_state_from_snapshot, solve_incremental_warm, solve_incremental_warm_owned,
    solve_window_warm, solve_window_warm_owned, WarmArenaSnapshot,
};
use std::time::Instant;

pub use crate::csr::{
    verify_csr_primal_dual_certificate, CsrBatchDecoder, CsrBoundaryInput, CsrDualCertificate,
    CsrEdgeInput, CsrGraph, CsrMatchedEdge, CsrMatchedPair, CsrMatchingSolution, CsrSolveStats,
    CsrSolver, CsrSolverConfig, CsrWarmStats, EdgeWeightTarget, EdgeWeightUpdate, MAX_CSR_WEIGHT,
    NO_BOUNDARY_W2X,
};
pub use crate::grid::ImplicitGrid as GridMetric2D;
pub use crate::parallel_blossom::ParallelWarpBlossomBackend;
pub use crate::radix_heap::{EventRadixHeap, RadixHeap};
pub use crate::traits::{DualGridMetric, MwpmBackend};
pub use crate::types::{
    BlossomDualEntry, BlossomId, BoundaryMode, DualCertificate, DualCoord, GridEdgeWeights,
    MatchedPair, MatchingSolution, NodeId, SeamAxis, SeamShift, SolveStats, SolverConfig,
    Topology, TreeId, WarmState, WarpError, WeightMode, WindowPlacement,
};

#[derive(Debug)]
pub struct WarpBlossomSolver {
    grid: ImplicitGrid,
    weight_mode: WeightMode,
    config: SolverConfig,
    arena: Option<SolverArena>,
    thread_pool: Option<rayon::ThreadPool>,
}

impl WarpBlossomSolver {
    pub fn new(
        topology: Topology,
        weights: WeightMode,
        config: SolverConfig,
    ) -> Result<Self, WarpError> {
        let grid = ImplicitGrid::new(topology)?;
        Ok(Self {
            grid,
            weight_mode: weights,
            config,
            arena: None,
            thread_pool: None,
        })
    }

    #[doc(hidden)]
    #[inline]
    pub fn has_serial_arena(&self) -> bool {
        self.arena.is_some()
    }

    fn ensure_warm_thread_pool(&mut self) {
        if self.thread_pool.is_none()
            && self.config.parallel_threads > 1
            && self.config.parallel_threads != rayon::current_num_threads()
        {
            self.thread_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(self.config.parallel_threads)
                .build()
                .ok();
        }
    }

    #[inline]
    pub fn topology(&self) -> Topology {
        self.grid.topology()
    }

    #[inline]
    pub fn weight_mode(&self) -> WeightMode {
        self.weight_mode
    }

    #[inline]
    pub fn config(&self) -> &SolverConfig {
        &self.config
    }

    #[inline]
    pub fn grid(&self) -> &ImplicitGrid {
        &self.grid
    }

    fn solve_internal(
        &mut self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
        build_certificate: bool,
        build_warm_snapshot: bool,
    ) -> Result<(MatchingSolution, Option<DualCertificate>, Option<WarmArenaSnapshot>), WarpError>
    {
        if defects.is_empty() {
            let start_instant = Instant::now();
            self.grid
                .validate_edge_weights(self.weight_mode, edge_weights)?;
            let n_nodes = self.grid.num_nodes();
            let stats = SolveStats {
                num_nodes: n_nodes,
                num_defects: 0,
                elapsed_ns: start_instant.elapsed().as_nanos() as u64,
                ..SolveStats::default()
            };
            let sol = MatchingSolution {
                total_weight: 0,
                dual_objective_2x: 0,
                pairs: Vec::new(),
                homology_winding: if self.grid.is_torus() {
                    Some([false, false])
                } else {
                    None
                },
                stats,
            };
            let cert = if build_certificate {
                Some(DualCertificate {
                    node_duals_2x: vec![0; n_nodes as usize],
                    blossom_duals: Vec::new(),
                    primal_weight: 0,
                    dual_objective_2x: 0,
                    pair_step_witnesses: None,
                })
            } else {
                None
            };
            let snap = if build_warm_snapshot {
                let snap_weights = match self.weight_mode {
                    WeightMode::UnitWeight => None,
                    WeightMode::SmallIntegerWeight { .. } => edge_weights,
                };
                Some(WarmArenaSnapshot::empty(
                    self.grid.width(),
                    self.grid.height(),
                    snap_weights,
                ))
            } else {
                None
            };
            return Ok((sol, cert, snap));
        }

        self.grid
            .validate_edge_weights(self.weight_mode, edge_weights)?;
        if !self.grid.has_open_boundary() && (defects.len() & 1) != 0 {
            return Err(WarpError::OddDefectCount);
        }

        if should_use_parallel(&self.grid, &self.config, defects.len()) {
            solve_parallel_inner(
                &self.grid,
                self.weight_mode,
                &self.config,
                defects,
                edge_weights,
                build_certificate,
                build_warm_snapshot,
                None,
            )
        } else {
            let n_nodes = self.grid.num_nodes() as usize;
            let radix = self.config.bucket_queue_radix;
            let arena = self
                .arena
                .get_or_insert_with(|| SolverArena::new(n_nodes, radix));
            solve_serial_inner(
                &self.grid,
                self.weight_mode,
                &self.config,
                arena,
                defects,
                edge_weights,
                build_certificate,
                build_warm_snapshot,
            )
        }
    }

    pub fn solve(
        &mut self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<MatchingSolution, WarpError> {
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, cert_opt, _) = self.solve_internal(defects, edge_weights, verify_debug, false)?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                defects,
                edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok(sol)
    }

    pub fn solve_with_certificate(
        &mut self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, DualCertificate), WarpError> {
        let (sol, cert_opt, _) = self.solve_internal(defects, edge_weights, true, false)?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            defects,
            edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, cert))
    }

    pub fn verify_certificate(
        &self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
        solution: &MatchingSolution,
        certificate: &DualCertificate,
    ) -> Result<(), WarpError> {
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            defects,
            edge_weights,
            solution,
            certificate,
        )
    }

    pub fn populate_certificate_witnesses(
        &self,
        edge_weights: Option<&GridEdgeWeights>,
        solution: &MatchingSolution,
        certificate: &mut DualCertificate,
    ) -> Result<(), WarpError> {
        populate_grid_certificate_witnesses(
            &self.grid,
            self.weight_mode,
            edge_weights,
            solution,
            certificate,
        )
    }

    pub fn solve_with_warm_state(
        &mut self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, cert_opt, snap_opt) =
            self.solve_internal(defects, edge_weights, verify_debug, true)?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                defects,
                edge_weights,
                &sol,
                &cert,
            )?;
        }
        let snap = snap_opt.ok_or(WarpError::CertificateInvalid)?;
        let warm = build_warm_state_from_snapshot(
            self.grid.topology(),
            self.weight_mode,
            snap,
            None,
            0,
            0,
            0,
            defects.len() as u32,
        );
        Ok((sol, warm))
    }

    pub fn re_solve_shifted_window(
        &mut self,
        warm_state: &WarmState,
        shift: &SeamShift,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_incremental_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            Some(shift),
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_shifted_window_with_certificate(
        &mut self,
        warm_state: &WarmState,
        shift: &SeamShift,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_incremental_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            Some(shift),
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }

    pub fn re_solve_incremental(
        &mut self,
        warm_state: &WarmState,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_incremental_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            None,
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_incremental_with_certificate(
        &mut self,
        warm_state: &WarmState,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_incremental_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            None,
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }

    pub fn re_solve_window(
        &mut self,
        warm_state: &WarmState,
        new_placement: WindowPlacement,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_window_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            new_placement,
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_window_with_certificate(
        &mut self,
        warm_state: &WarmState,
        new_placement: WindowPlacement,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_window_warm(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            new_placement,
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }

    pub fn re_solve_shifted_window_owned(
        &mut self,
        warm_state: WarmState,
        shift: &SeamShift,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_incremental_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            Some(shift),
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_shifted_window_owned_with_certificate(
        &mut self,
        warm_state: WarmState,
        shift: &SeamShift,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_incremental_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            Some(shift),
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }

    pub fn re_solve_incremental_owned(
        &mut self,
        warm_state: WarmState,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_incremental_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            None,
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_incremental_owned_with_certificate(
        &mut self,
        warm_state: WarmState,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_incremental_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            None,
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }

    pub fn re_solve_window_owned(
        &mut self,
        warm_state: WarmState,
        new_placement: WindowPlacement,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        self.ensure_warm_thread_pool();
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, next_warm, cert_opt) = solve_window_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            new_placement,
            new_defects,
            new_edge_weights,
            verify_debug,
            self.thread_pool.as_ref(),
        )?;
        if let Some(cert) = cert_opt {
            verify_primal_dual_certificate(
                &self.grid,
                self.weight_mode,
                new_defects,
                new_edge_weights,
                &sol,
                &cert,
            )?;
        }
        Ok((sol, next_warm))
    }

    pub fn re_solve_window_owned_with_certificate(
        &mut self,
        warm_state: WarmState,
        new_placement: WindowPlacement,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState, DualCertificate), WarpError> {
        self.ensure_warm_thread_pool();
        let (sol, next_warm, cert_opt) = solve_window_warm_owned(
            &self.grid,
            self.weight_mode,
            &self.config,
            warm_state,
            new_placement,
            new_defects,
            new_edge_weights,
            true,
            self.thread_pool.as_ref(),
        )?;
        let cert = cert_opt.ok_or(WarpError::CertificateInvalid)?;
        verify_primal_dual_certificate(
            &self.grid,
            self.weight_mode,
            new_defects,
            new_edge_weights,
            &sol,
            &cert,
        )?;
        Ok((sol, next_warm, cert))
    }
}

#[derive(Debug, Default)]
pub struct SerialWarpBlossomBackend {
    config: SolverConfig,
    cached_solver: Option<WarpBlossomSolver>,
}

impl SerialWarpBlossomBackend {
    pub fn new(config: SolverConfig) -> Self {
        Self {
            config,
            cached_solver: None,
        }
    }
}

impl MwpmBackend for SerialWarpBlossomBackend {
    fn name(&self) -> &'static str {
        "warpblossom-serial"
    }

    fn solve(
        &mut self,
        topology: Topology,
        weights: WeightMode,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<MatchingSolution, WarpError> {
        let needs_rebuild = match self.cached_solver.as_ref() {
            Some(solver) => solver.topology() != topology || solver.weight_mode() != weights,
            None => true,
        };
        if needs_rebuild {
            let mut cfg = self.config;
            cfg.parallel_threads = 1;
            cfg.tile_grid = None;
            let replacement = WarpBlossomSolver::new(topology, weights, cfg)?;
            self.cached_solver = Some(replacement);
        }
        self.cached_solver
            .as_mut()
            .expect("cached serial solver initialized")
            .solve(defects, edge_weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_solver_zero_defect_and_lazy_thread_pool_invariants() {
        let rayon_default = rayon::current_num_threads();
        let custom_threads = if rayon_default == 2 { 3 } else { 2 };
        let topo = Topology::TorusGrid2D {
            width: 64,
            height: 64,
        };
        let cfg = SolverConfig {
            parallel_threads: custom_threads,
            tile_grid: Some((2, 2)),
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_none());

        let sol0 = solver.solve(&[], None).unwrap();
        assert_eq!(sol0.total_weight, 0);
        assert!(sol0.pairs.is_empty());
        assert_eq!(sol0.homology_winding, Some([false, false]));
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_none());

        let (sol1, cert1) = solver.solve_with_certificate(&[], None).unwrap();
        assert_eq!(sol1.total_weight, 0);
        assert_eq!(cert1.node_duals_2x.len(), 64 * 64);
        assert!(cert1.blossom_duals.is_empty());
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_none());

        let (sol2, warm2) = solver.solve_with_warm_state(&[], None).unwrap();
        assert_eq!(sol2.total_weight, 0);
        assert_eq!(warm2.node_duals_2x().len(), 64 * 64);
        assert_eq!(warm2.snapshot.owner.capacity(), 0);
        assert_eq!(warm2.snapshot.source_leaf.capacity(), 0);
        assert_eq!(warm2.snapshot.vert_next.capacity(), 0);
        assert_eq!(warm2.snapshot.frozen_excess.capacity(), 0);
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_none());

        let (sol_z2z, warm_z2z) = solver.re_solve_incremental(&warm2, &[], None).unwrap();
        assert_eq!(sol_z2z.total_weight, 0);
        assert_eq!(warm_z2z.snapshot.owner.capacity(), 0);
        assert_eq!(warm_z2z.snapshot.source_leaf.capacity(), 0);
        assert_eq!(warm_z2z.snapshot.vert_next.capacity(), 0);
        assert_eq!(warm_z2z.snapshot.frozen_excess.capacity(), 0);
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_some());

        let defects = [NodeId(0), NodeId(5), NodeId(100), NodeId(105)];
        let sol3 = solver.solve(&defects, None).unwrap();
        assert_eq!(sol3.total_weight, 10);
        assert!(solver.arena.is_none());

        let (sol4, warm4) = solver.re_solve_incremental(&warm_z2z, &defects, None).unwrap();
        assert_eq!(sol4.total_weight, 10);
        assert_eq!(warm4.node_duals_2x().len(), 64 * 64);
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_some());

        let win_placement = WindowPlacement::from_origin(64, 64, 1, 1);
        let (sol_win0, warm_win0) = solver
            .re_solve_window(&warm2, win_placement, &[], None)
            .unwrap();
        assert_eq!(sol_win0.total_weight, 0);
        assert_eq!(warm_win0.snapshot.owner.capacity(), 0);
        let (sol_win1, _) = solver
            .re_solve_window(&warm_win0, win_placement, &defects, None)
            .unwrap();
        assert_eq!(sol_win1.total_weight, 10);
    }

    #[test]
    fn parallel_solver_thread_pool_remains_none_until_re_solve() {
        let rayon_default = rayon::current_num_threads();
        let custom_threads = if rayon_default == 2 { 3 } else { 2 };
        let topo = Topology::TorusGrid2D {
            width: 64,
            height: 64,
        };
        let cfg = SolverConfig {
            parallel_threads: custom_threads,
            tile_grid: Some((2, 2)),
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        let defects = [NodeId(0), NodeId(5), NodeId(100), NodeId(105)];
        let _ = solver.solve(&[], None).unwrap();
        let _ = solver.solve(&defects, None).unwrap();
        let (_, warm) = solver.solve_with_warm_state(&[], None).unwrap();
        assert!(solver.arena.is_none());
        assert!(solver.thread_pool.is_none());
        let _ = solver.re_solve_incremental(&warm, &defects, None).unwrap();
        assert!(solver.thread_pool.is_some());
    }

    #[test]
    fn serial_backend_reuses_and_rebuilds_cached_solver() {
        let mut backend = SerialWarpBlossomBackend::new(SolverConfig::default());
        assert!(backend.cached_solver.is_none());

        let topo_a = Topology::PlanarGrid2D {
            width: 16,
            height: 16,
            boundary_mode: BoundaryMode::Free,
        };
        let sol1 = backend
            .solve(topo_a, WeightMode::UnitWeight, &[NodeId(0), NodeId(3)], None)
            .unwrap();
        assert_eq!(sol1.total_weight, 3);
        let ptr_a = backend
            .cached_solver
            .as_ref()
            .and_then(|s| s.arena.as_ref())
            .expect("serial arena allocated")
            .owner
            .as_ptr() as usize;

        let sol2 = backend
            .solve(
                topo_a,
                WeightMode::UnitWeight,
                &[NodeId(16), NodeId(20)],
                None,
            )
            .unwrap();
        assert_eq!(sol2.total_weight, 4);
        let ptr_a2 = backend
            .cached_solver
            .as_ref()
            .and_then(|s| s.arena.as_ref())
            .expect("serial arena allocated")
            .owner
            .as_ptr() as usize;
        assert_eq!(ptr_a, ptr_a2);

        assert_eq!(
            backend.solve(
                Topology::PlanarGrid2D {
                    width: 0,
                    height: 8,
                    boundary_mode: BoundaryMode::Free,
                },
                WeightMode::UnitWeight,
                &[],
                None,
            ),
            Err(WarpError::InvalidDimensions)
        );
        let ptr_after_invalid = backend
            .cached_solver
            .as_ref()
            .and_then(|s| s.arena.as_ref())
            .expect("cached solver preserved across InvalidDimensions")
            .owner
            .as_ptr() as usize;
        assert_eq!(ptr_a, ptr_after_invalid);

        let topo_b = Topology::PlanarGrid2D {
            width: 20,
            height: 20,
            boundary_mode: BoundaryMode::Free,
        };
        let sol3 = backend
            .solve(topo_b, WeightMode::UnitWeight, &[NodeId(0), NodeId(5)], None)
            .unwrap();
        assert_eq!(sol3.total_weight, 5);
        assert_eq!(
            backend.cached_solver.as_ref().unwrap().topology(),
            topo_b
        );

        let ew = GridEdgeWeights {
            horizontal: vec![3u16; 20 * 19],
            vertical: vec![3u16; 19 * 20],
        };
        let sol4 = backend
            .solve(
                topo_b,
                WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
                &[NodeId(0), NodeId(2)],
                Some(&ew),
            )
            .unwrap();
        assert_eq!(sol4.total_weight, 6);
        assert_eq!(
            backend.cached_solver.as_ref().unwrap().weight_mode(),
            WeightMode::SmallIntegerWeight { max_edge_weight: 5 }
        );
    }

    #[test]
    fn serial_solver_allocates_arena_lazily_on_first_non_empty_solve() {
        let topo = Topology::TorusGrid2D {
            width: 32,
            height: 32,
        };
        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        assert!(solver.arena.is_none());

        let (sol0, cert0) = solver.solve_with_certificate(&[], None).unwrap();
        assert_eq!(sol0.total_weight, 0);
        assert!(solver.arena.is_none());

        solver.verify_certificate(&[], None, &sol0, &cert0).unwrap();
        assert!(solver.arena.is_none());

        let (_, warm0) = solver.solve_with_warm_state(&[], None).unwrap();
        assert!(solver.arena.is_none());

        let defects = [NodeId(0), NodeId(5)];
        let (sol_warm, _) = solver.re_solve_incremental(&warm0, &defects, None).unwrap();
        assert_eq!(sol_warm.total_weight, 5);
        assert!(solver.arena.is_none());

        let placement = WindowPlacement::from_origin(32, 32, 1, 1);
        let (sol_win, _) = solver
            .re_solve_window(&warm0, placement, &defects, None)
            .unwrap();
        assert_eq!(sol_win.total_weight, 5);
        assert!(solver.arena.is_none());

        let sol1 = solver.solve(&defects, None).unwrap();
        assert_eq!(sol1.total_weight, 5);
        let ptr1 = solver
            .arena
            .as_ref()
            .expect("arena lazily allocated")
            .owner
            .as_ptr() as usize;

        let sol2 = solver.solve(&[NodeId(32), NodeId(38)], None).unwrap();
        assert_eq!(sol2.total_weight, 6);
        let ptr2 = solver
            .arena
            .as_ref()
            .expect("arena reused")
            .owner
            .as_ptr() as usize;
        assert_eq!(ptr1, ptr2);
    }

    #[test]
    fn serial_solver_validation_errors_do_not_allocate_arena() {
        let topo = Topology::TorusGrid2D {
            width: 32,
            height: 32,
        };
        let cfg = SolverConfig {
            parallel_threads: 1,
            tile_grid: None,
            ..SolverConfig::default()
        };
        let mut unit_solver =
            WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        assert!(!unit_solver.has_serial_arena());
        assert_eq!(
            unit_solver.solve(&[NodeId(0)], None),
            Err(WarpError::OddDefectCount)
        );
        assert!(!unit_solver.has_serial_arena());

        let mut weighted_solver = WarpBlossomSolver::new(
            topo,
            WeightMode::SmallIntegerWeight { max_edge_weight: 5 },
            cfg,
        )
        .unwrap();
        assert!(!weighted_solver.has_serial_arena());
        assert_eq!(
            weighted_solver.solve(&[NodeId(0), NodeId(1)], None),
            Err(WarpError::WeightLengthMismatch)
        );
        assert!(!weighted_solver.has_serial_arena());
        let bad_ew = GridEdgeWeights {
            horizontal: vec![1u16; 10],
            vertical: vec![1u16; 10],
        };
        assert_eq!(
            weighted_solver.solve(&[NodeId(0), NodeId(1)], Some(&bad_ew)),
            Err(WarpError::WeightLengthMismatch)
        );
        assert!(!weighted_solver.has_serial_arena());
        let over_ew = GridEdgeWeights {
            horizontal: vec![9u16; 32 * 32],
            vertical: vec![1u16; 32 * 32],
        };
        assert_eq!(
            weighted_solver.solve(&[NodeId(0), NodeId(1)], Some(&over_ew)),
            Err(WarpError::WeightExceedsBound)
        );
        assert!(!weighted_solver.has_serial_arena());
    }
}
