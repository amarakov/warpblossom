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
use crate::certificate::verify_primal_dual_certificate;
use crate::grid::ImplicitGrid;
use crate::parallel_blossom::{should_use_parallel, solve_parallel_inner};
use crate::serial_blossom::solve_serial_inner;
use crate::warm_start::{
    build_warm_state_from_snapshot, solve_incremental_warm, solve_window_warm, WarmArenaSnapshot,
};

pub use crate::csr::{
    verify_csr_primal_dual_certificate, CsrBoundaryInput, CsrDualCertificate, CsrEdgeInput,
    CsrGraph, CsrMatchedEdge, CsrMatchedPair, CsrMatchingSolution, CsrSolveStats, CsrSolver,
    CsrSolverConfig, CsrWarmStats, EdgeWeightTarget, EdgeWeightUpdate, MAX_CSR_WEIGHT,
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
        let use_par_default = should_use_parallel(&grid, &config, 1);
        let arena = if use_par_default {
            None
        } else {
            Some(SolverArena::new(
                grid.num_nodes() as usize,
                config.bucket_queue_radix,
            ))
        };
        let thread_pool = if config.parallel_threads > 1
            && config.parallel_threads != rayon::current_num_threads()
        {
            rayon::ThreadPoolBuilder::new()
                .num_threads(config.parallel_threads)
                .build()
                .ok()
        } else {
            None
        };
        Ok(Self {
            grid,
            weight_mode: weights,
            config,
            arena,
            thread_pool,
        })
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
        if should_use_parallel(&self.grid, &self.config, defects.len()) {
            solve_parallel_inner(
                &self.grid,
                self.weight_mode,
                &self.config,
                defects,
                edge_weights,
                build_certificate,
                build_warm_snapshot,
                self.thread_pool.as_ref(),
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
            defects,
            &sol,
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
}

#[derive(Debug, Default)]
pub struct SerialWarpBlossomBackend {
    config: SolverConfig,
}

impl SerialWarpBlossomBackend {
    pub fn new(config: SolverConfig) -> Self {
        Self { config }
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
        let mut cfg = self.config;
        cfg.parallel_threads = 1;
        cfg.tile_grid = None;
        let mut solver = WarpBlossomSolver::new(topology, weights, cfg)?;
        solver.solve(defects, edge_weights)
    }
}
