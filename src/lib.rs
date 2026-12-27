pub mod arena;
pub mod bucket_queue;
pub mod certificate;
pub mod grid;
pub mod parallel_blossom;
pub mod prematch;
pub mod serial_blossom;
pub mod traits;
pub mod types;

use crate::arena::SolverArena;
use crate::certificate::verify_primal_dual_certificate;
use crate::grid::ImplicitGrid;
use crate::parallel_blossom::{should_use_parallel, solve_parallel};
use crate::serial_blossom::solve_serial;

pub use crate::grid::ImplicitGrid as GridMetric2D;
pub use crate::parallel_blossom::ParallelWarpBlossomBackend;
pub use crate::traits::{DualGridMetric, MwpmBackend};
pub use crate::types::{
    BlossomDualEntry, BlossomId, BoundaryMode, DualCertificate, DualCoord, GridEdgeWeights,
    MatchedPair, MatchingSolution, NodeId, SeamAxis, SeamShift, SolveStats, SolverConfig,
    Topology, TreeId, WarmState, WarpError, WeightMode,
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
    ) -> Result<(MatchingSolution, Option<DualCertificate>), WarpError> {
        if should_use_parallel(&self.grid, &self.config, defects.len()) {
            solve_parallel(
                &self.grid,
                self.weight_mode,
                &self.config,
                defects,
                edge_weights,
                build_certificate,
                self.thread_pool.as_ref(),
            )
        } else {
            let n_nodes = self.grid.num_nodes() as usize;
            let radix = self.config.bucket_queue_radix;
            let arena = self
                .arena
                .get_or_insert_with(|| SolverArena::new(n_nodes, radix));
            solve_serial(
                &self.grid,
                self.weight_mode,
                &self.config,
                arena,
                defects,
                edge_weights,
                build_certificate,
            )
        }
    }

    pub fn solve(
        &mut self,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<MatchingSolution, WarpError> {
        let verify_debug = cfg!(debug_assertions) && self.config.verify_certificate_debug;
        let (sol, cert_opt) = self.solve_internal(defects, edge_weights, verify_debug)?;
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
        let (sol, cert_opt) = self.solve_internal(defects, edge_weights, true)?;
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
        let (sol, cert) = self.solve_with_certificate(defects, edge_weights)?;
        let n_nodes = self.grid.num_nodes() as usize;
        let mut mate_node = vec![NodeId::NONE; n_nodes];
        for p in &sol.pairs {
            if let Some(v) = p.v {
                mate_node[p.u.index()] = v;
                mate_node[v.index()] = p.u;
            }
        }
        let mut defect_flags = vec![0u64; n_nodes.div_ceil(64)];
        for &d in defects {
            let idx = d.index();
            defect_flags[idx >> 6] |= 1u64 << (idx & 63);
        }
        let warm = WarmState {
            topology: self.grid.topology(),
            weight_mode: self.weight_mode,
            node_duals_2x: cert.node_duals_2x,
            mate_node,
            blossom_duals: cert.blossom_duals,
            defect_flags,
        };
        Ok((sol, warm))
    }

    pub fn re_solve_shifted_window(
        &mut self,
        warm_state: &WarmState,
        _shift: &SeamShift,
        new_defects: &[NodeId],
        new_edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(MatchingSolution, WarmState), WarpError> {
        if warm_state.topology != self.grid.topology()
            || warm_state.weight_mode != self.weight_mode
        {
            return Err(WarpError::TopologyMismatch);
        }
        self.solve_with_warm_state(new_defects, new_edge_weights)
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
