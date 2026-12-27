use crate::warm_start::WarmArenaSnapshot;
use std::fmt;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BlossomId(pub u32);

impl BlossomId {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TreeId(pub u32);

impl TreeId {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DualCoord {
    pub x: u32,
    pub y: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundaryMode {
    Free,
    OpenBoundaryVirtualNodes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Topology {
    PlanarGrid2D {
        width: u32,
        height: u32,
        boundary_mode: BoundaryMode,
    },
    TorusGrid2D {
        width: u32,
        height: u32,
    },
}

impl Topology {
    #[inline]
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Topology::PlanarGrid2D { width, height, .. }
            | Topology::TorusGrid2D { width, height } => (width, height),
        }
    }

    #[inline]
    pub const fn is_torus(self) -> bool {
        matches!(self, Topology::TorusGrid2D { .. })
    }

    #[inline]
    pub const fn has_open_boundary(self) -> bool {
        matches!(
            self,
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            }
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightMode {
    UnitWeight,
    SmallIntegerWeight { max_edge_weight: u16 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GridEdgeWeights {
    pub horizontal: Vec<u16>,
    pub vertical: Vec<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SolverConfig {
    pub parallel_threads: usize,
    pub tile_grid: Option<(u32, u32)>,
    pub enable_dist1_prematch: bool,
    pub verify_certificate_debug: bool,
    pub bucket_queue_radix: usize,
    pub warm_start_retain_blossoms: bool,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            parallel_threads: 1,
            tile_grid: None,
            enable_dist1_prematch: true,
            verify_certificate_debug: true,
            bucket_queue_radix: 64,
            warm_start_retain_blossoms: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeamAxis {
    HorizontalY,
    VerticalX,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SeamShift {
    pub axis: SeamAxis,
    pub old_seam_index: u32,
    pub new_seam_index: u32,
    pub dirty_margin: u32,
    pub dirty_nodes: Vec<NodeId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatchedPair {
    pub u: NodeId,
    pub v: Option<NodeId>,
    pub weight: u32,
    pub torus_crossing: [bool; 2],
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SolveStats {
    pub num_nodes: u32,
    pub num_defects: u32,
    pub dist1_prematched_pairs: u32,
    pub blossoms_created: u32,
    pub blossoms_expanded: u32,
    pub augmentations: u32,
    pub warm_start_unmatched_paths: u32,
    pub tile_merge_rounds: u32,
    pub elapsed_ns: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatchingSolution {
    pub total_weight: u64,
    pub dual_objective_2x: i64,
    pub pairs: Vec<MatchedPair>,
    pub homology_winding: Option<[bool; 2]>,
    pub stats: SolveStats,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlossomDualEntry {
    pub blossom_id: BlossomId,
    pub z_2x: u32,
    pub parent: BlossomId,
    pub member_nodes: Vec<NodeId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DualCertificate {
    pub node_duals_2x: Vec<i32>,
    pub blossom_duals: Vec<BlossomDualEntry>,
    pub primal_weight: u64,
    pub dual_objective_2x: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowPlacement {
    pub torus_width: u32,
    pub torus_height: u32,
    pub origin_x: u32,
    pub origin_y: u32,
}

impl WindowPlacement {
    #[inline]
    pub const fn from_origin(
        torus_width: u32,
        torus_height: u32,
        origin_x: u32,
        origin_y: u32,
    ) -> Self {
        Self {
            torus_width,
            torus_height,
            origin_x: origin_x % torus_width,
            origin_y: origin_y % torus_height,
        }
    }

    #[inline]
    pub const fn from_kw_anchor(
        torus_width: u32,
        torus_height: u32,
        anchor_x: u32,
        anchor_y: u32,
    ) -> Self {
        Self {
            torus_width,
            torus_height,
            origin_x: (anchor_x + 1) % torus_width,
            origin_y: (anchor_y + 1) % torus_height,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WarmState {
    pub(crate) topology: Topology,
    pub(crate) weight_mode: WeightMode,
    pub(crate) node_duals_2x: Vec<i32>,
    pub(crate) mate_node: Vec<NodeId>,
    pub(crate) blossom_duals: Vec<BlossomDualEntry>,
    pub(crate) defect_flags: Vec<u64>,
    pub(crate) placement: Option<WindowPlacement>,
    pub(crate) snapshot: WarmArenaSnapshot,
    pub(crate) last_retained_pairs: u32,
    pub(crate) last_dissolved_pairs: u32,
    pub(crate) last_retained_defects: u32,
    pub(crate) last_released_defects: u32,
}

impl WarmState {
    #[inline]
    pub fn topology(&self) -> Topology {
        self.topology
    }

    #[inline]
    pub fn weight_mode(&self) -> WeightMode {
        self.weight_mode
    }

    #[inline]
    pub fn node_duals_2x(&self) -> &[i32] {
        &self.node_duals_2x
    }

    #[inline]
    pub fn mate_node(&self) -> &[NodeId] {
        &self.mate_node
    }

    #[inline]
    pub fn blossom_duals(&self) -> &[BlossomDualEntry] {
        &self.blossom_duals
    }

    #[inline]
    pub fn defect_flags(&self) -> &[u64] {
        &self.defect_flags
    }

    #[inline]
    pub fn placement(&self) -> Option<WindowPlacement> {
        self.placement
    }

    #[inline]
    pub fn with_placement(mut self, placement: WindowPlacement) -> Self {
        self.placement = Some(placement);
        self
    }

    #[inline]
    pub fn retained_pairs(&self) -> u32 {
        self.last_retained_pairs
    }

    #[inline]
    pub fn dissolved_pairs(&self) -> u32 {
        self.last_dissolved_pairs
    }

    #[inline]
    pub fn retained_defects(&self) -> u32 {
        self.last_retained_defects
    }

    #[inline]
    pub fn released_defects(&self) -> u32 {
        self.last_released_defects
    }

    #[inline]
    pub fn retained_pair_fraction(&self) -> f64 {
        let total = u64::from(self.last_retained_pairs) + u64::from(self.last_dissolved_pairs);
        if total == 0 {
            1.0
        } else {
            (self.last_retained_pairs as f64) / (total as f64)
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WarpError {
    InvalidDimensions,
    OddDefectCount,
    OutOfBoundsNode,
    DuplicateDefect,
    TopologyMismatch,
    WeightLengthMismatch,
    WeightExceedsBound,
    WeightOverflow,
    CertificateInvalid,
}

impl fmt::Display for WarpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WarpError::InvalidDimensions => write!(f, "invalid grid dimensions"),
            WarpError::OddDefectCount => write!(f, "odd defect count on closed topology"),
            WarpError::OutOfBoundsNode => write!(f, "defect node id out of bounds"),
            WarpError::DuplicateDefect => write!(f, "duplicate defect node id"),
            WarpError::TopologyMismatch => write!(f, "topology mismatch"),
            WarpError::WeightLengthMismatch => write!(f, "edge weight array length mismatch"),
            WarpError::WeightExceedsBound => write!(f, "edge weight exceeds configured bound"),
            WarpError::WeightOverflow => write!(f, "integer weight overflow"),
            WarpError::CertificateInvalid => write!(f, "primal-dual certificate invalid"),
        }
    }
}

impl std::error::Error for WarpError {}
