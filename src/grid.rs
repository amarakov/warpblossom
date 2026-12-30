use crate::traits::DualGridMetric;
use crate::types::{
    BoundaryMode, DualCoord, GridEdgeWeights, NodeId, Topology, WarpError, WeightMode,
};

pub const DIR_LEFT: u8 = 0;
pub const DIR_RIGHT: u8 = 1;
pub const DIR_UP: u8 = 2;
pub const DIR_DOWN: u8 = 3;
pub const DIR_BOUNDARY: u8 = 4;
pub(crate) const MAX_EDGE_EVENT_NODES: u32 = 1u32 << 29;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MagicDiv {
    mul: u64,
    d: u32,
}

impl MagicDiv {
    #[inline]
    pub const fn new(d: u32) -> Self {
        debug_assert!(d >= 1);
        let mul = if d == 1 {
            0
        } else {
            (u64::MAX / (d as u64)) + 1
        };
        Self { mul, d }
    }

    #[inline]
    pub const fn divisor(self) -> u32 {
        self.d
    }

    #[inline]
    pub const fn div(self, u: u32) -> u32 {
        if self.d == 1 {
            u
        } else {
            (((u as u128) * (self.mul as u128)) >> 64) as u32
        }
    }

    #[inline]
    pub const fn divmod(self, u: u32) -> (u32, u32) {
        let q = self.div(u);
        (q, u - q * self.d)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImplicitGrid {
    topology: Topology,
    width: u32,
    height: u32,
    num_nodes: u32,
    width_div: MagicDiv,
}

impl ImplicitGrid {
    pub fn new(topology: Topology) -> Result<Self, WarpError> {
        let (width, height) = topology.dimensions();
        let valid_dims = match topology {
            Topology::PlanarGrid2D { .. } => width >= 1 && height >= 1,
            Topology::TorusGrid2D { .. } => width >= 2 && height >= 2,
        };
        if !valid_dims {
            return Err(WarpError::InvalidDimensions);
        }
        let num_nodes_u64 = u64::from(width) * u64::from(height);
        if num_nodes_u64 > u64::from(MAX_EDGE_EVENT_NODES) {
            return Err(WarpError::InvalidDimensions);
        }
        Ok(Self {
            topology,
            width,
            height,
            num_nodes: num_nodes_u64 as u32,
            width_div: MagicDiv::new(width),
        })
    }

    #[inline]
    pub const fn width_div(&self) -> MagicDiv {
        self.width_div
    }

    #[inline]
    pub const fn divmod_width(&self, u: u32) -> (u32, u32) {
        self.width_div.divmod(u)
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub const fn is_torus(&self) -> bool {
        self.topology.is_torus()
    }

    #[inline]
    pub const fn has_open_boundary(&self) -> bool {
        self.topology.has_open_boundary()
    }

    #[inline]
    pub const fn is_perimeter(&self, u: u32) -> bool {
        let (y, x) = self.width_div.divmod(u);
        x == 0 || x + 1 == self.width || y == 0 || y + 1 == self.height
    }

    #[inline]
    pub const fn boundary_distance(&self, u: u32) -> u32 {
        let (y, x) = self.width_div.divmod(u);
        let dx = if x + 1 < self.width - x {
            x + 1
        } else {
            self.width - x
        };
        let dy = if y + 1 < self.height - y {
            y + 1
        } else {
            self.height - y
        };
        if dx < dy {
            dx
        } else {
            dy
        }
    }

    #[inline]
    pub fn neighbor_unchecked_torus(&self, u: u32, dir: u8) -> u32 {
        let w = self.width;
        let h = self.height;
        let (y, x) = self.width_div.divmod(u);
        match dir {
            DIR_LEFT => {
                let nx = if x == 0 { w - 1 } else { x - 1 };
                y * w + nx
            }
            DIR_RIGHT => {
                let nx = if x + 1 == w { 0 } else { x + 1 };
                y * w + nx
            }
            DIR_UP => {
                let ny = if y == 0 { h - 1 } else { y - 1 };
                ny * w + x
            }
            _ => {
                let ny = if y + 1 == h { 0 } else { y + 1 };
                ny * w + x
            }
        }
    }

    #[inline]
    pub fn neighbor_planar(&self, u: u32, dir: u8) -> Option<u32> {
        let w = self.width;
        let h = self.height;
        let (y, x) = self.width_div.divmod(u);
        match dir {
            DIR_LEFT => {
                if x > 0 {
                    Some(u - 1)
                } else {
                    None
                }
            }
            DIR_RIGHT => {
                if x + 1 < w {
                    Some(u + 1)
                } else {
                    None
                }
            }
            DIR_UP => {
                if y > 0 {
                    Some(u - w)
                } else {
                    None
                }
            }
            DIR_DOWN => {
                if y + 1 < h {
                    Some(u + w)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn neighbor_dir<const IS_TORUS: bool>(&self, u: u32, dir: u8) -> Option<u32> {
        if IS_TORUS {
            Some(self.neighbor_unchecked_torus(u, dir))
        } else {
            self.neighbor_planar(u, dir)
        }
    }

    pub fn validate_edge_weights(
        &self,
        weight_mode: WeightMode,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<(), WarpError> {
        match weight_mode {
            WeightMode::UnitWeight => Ok(()),
            WeightMode::SmallIntegerWeight { max_edge_weight } => {
                let ew = edge_weights.ok_or(WarpError::WeightLengthMismatch)?;
                let w = self.width as usize;
                let h = self.height as usize;
                let (exp_h, exp_v) = if self.is_torus() {
                    (h * w, h * w)
                } else {
                    (h * w.saturating_sub(1), h.saturating_sub(1) * w)
                };
                if ew.horizontal.len() != exp_h || ew.vertical.len() != exp_v {
                    return Err(WarpError::WeightLengthMismatch);
                }
                for &val in &ew.horizontal {
                    if val == 0 || val > max_edge_weight {
                        return Err(WarpError::WeightExceedsBound);
                    }
                }
                for &val in &ew.vertical {
                    if val == 0 || val > max_edge_weight {
                        return Err(WarpError::WeightExceedsBound);
                    }
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub fn dir_weight_2x_xy<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
        &self,
        gx: u32,
        gy: u32,
        dir: u8,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> i32 {
        if UNIT_WEIGHT || dir == DIR_BOUNDARY {
            return 2;
        }
        let ew = edge_weights.expect("validated edge weights");
        let w = self.width as usize;
        let h = self.height as usize;
        let x = gx as usize;
        let y = gy as usize;
        let raw = if IS_TORUS {
            match dir {
                DIR_LEFT => {
                    let lx = if x == 0 { w - 1 } else { x - 1 };
                    ew.horizontal[y * w + lx]
                }
                DIR_RIGHT => ew.horizontal[y * w + x],
                DIR_UP => {
                    let uy = if y == 0 { h - 1 } else { y - 1 };
                    ew.vertical[uy * w + x]
                }
                _ => ew.vertical[y * w + x],
            }
        } else {
            match dir {
                DIR_LEFT => ew.horizontal[y * (w - 1) + (x - 1)],
                DIR_RIGHT => ew.horizontal[y * (w - 1) + x],
                DIR_UP => ew.vertical[(y - 1) * w + x],
                _ => ew.vertical[y * w + x],
            }
        };
        i32::from(raw) * 2
    }

    #[inline]
    pub fn dir_weight_2x<const IS_TORUS: bool, const UNIT_WEIGHT: bool>(
        &self,
        u: u32,
        dir: u8,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> i32 {
        if UNIT_WEIGHT || dir == DIR_BOUNDARY {
            return 2;
        }
        let (y, x) = self.width_div.divmod(u);
        self.dir_weight_2x_xy::<IS_TORUS, false>(x, y, dir, edge_weights)
    }
}

impl DualGridMetric for ImplicitGrid {
    #[inline]
    fn topology(&self) -> Topology {
        self.topology
    }

    #[inline]
    fn num_nodes(&self) -> u32 {
        self.num_nodes
    }

    #[inline]
    fn coord(&self, id: NodeId) -> DualCoord {
        let (y, x) = self.width_div.divmod(id.0);
        DualCoord { x, y }
    }

    #[inline]
    fn node_id(&self, x: u32, y: u32) -> NodeId {
        NodeId(y * self.width + x)
    }

    #[inline]
    fn neighbors_4(&self, id: NodeId) -> [Option<NodeId>; 4] {
        let u = id.0;
        if self.is_torus() {
            [
                Some(NodeId(self.neighbor_unchecked_torus(u, DIR_LEFT))),
                Some(NodeId(self.neighbor_unchecked_torus(u, DIR_RIGHT))),
                Some(NodeId(self.neighbor_unchecked_torus(u, DIR_UP))),
                Some(NodeId(self.neighbor_unchecked_torus(u, DIR_DOWN))),
            ]
        } else {
            [
                self.neighbor_planar(u, DIR_LEFT).map(NodeId),
                self.neighbor_planar(u, DIR_RIGHT).map(NodeId),
                self.neighbor_planar(u, DIR_UP).map(NodeId),
                self.neighbor_planar(u, DIR_DOWN).map(NodeId),
            ]
        }
    }

    #[inline]
    fn manhattan_distance(&self, a: NodeId, b: NodeId) -> (u32, [bool; 2]) {
        let (ay, ax) = self.width_div.divmod(a.0);
        let (by, bx) = self.width_div.divmod(b.0);
        let dx = ax.abs_diff(bx);
        let dy = ay.abs_diff(by);
        match self.topology {
            Topology::PlanarGrid2D {
                boundary_mode: BoundaryMode::Free | BoundaryMode::OpenBoundaryVirtualNodes,
                ..
            } => (dx + dy, [false, false]),
            Topology::TorusGrid2D { width, height } => {
                let wrap_x = width - dx;
                let (best_x, cross_x) = if wrap_x < dx {
                    (wrap_x, true)
                } else {
                    (dx, false)
                };
                let wrap_y = height - dy;
                let (best_y, cross_y) = if wrap_y < dy {
                    (wrap_y, true)
                } else {
                    (dy, false)
                };
                (best_x + best_y, [cross_x, cross_y])
            }
        }
    }

    #[inline]
    fn edge_weight(&self, _a: NodeId, _b: NodeId) -> u16 {
        1
    }
}
