use crate::radix_heap::RadixHeap;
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
    fn neighbors_4_with_weights(
        &self,
        id: NodeId,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> [Option<(NodeId, u16)>; 4] {
        let u = id.0;
        let (gy, gx) = self.width_div.divmod(u);
        let dirs = [DIR_LEFT, DIR_RIGHT, DIR_UP, DIR_DOWN];
        if self.is_torus() {
            std::array::from_fn(|i| {
                let dir = dirs[i];
                let nbr = NodeId(self.neighbor_unchecked_torus(u, dir));
                let w = if edge_weights.is_some() {
                    (self.dir_weight_2x_xy::<true, false>(gx, gy, dir, edge_weights) / 2) as u16
                } else {
                    1
                };
                Some((nbr, w))
            })
        } else {
            std::array::from_fn(|i| {
                let dir = dirs[i];
                self.neighbor_planar(u, dir).map(|nbr_u| {
                    let w = if edge_weights.is_some() {
                        (self.dir_weight_2x_xy::<false, false>(gx, gy, dir, edge_weights) / 2)
                            as u16
                    } else {
                        1
                    };
                    (NodeId(nbr_u), w)
                })
            })
        }
    }
}

#[inline]
pub(crate) fn manhattan_torus_xy(ax: u32, ay: u32, bx: u32, by: u32, w: u32, h: u32) -> u32 {
    let dx = ax.abs_diff(bx);
    let dy = ay.abs_diff(by);
    dx.min(w - dx) + dy.min(h - dy)
}

#[inline]
pub(crate) fn direct_weighted_torus_crossing(
    grid: &ImplicitGrid,
    ew: &GridEdgeWeights,
    u: NodeId,
    v: NodeId,
    target_weight: u32,
) -> Option<[bool; 2]> {
    if u == v {
        return (target_weight == 0).then_some([false, false]);
    }
    let w = grid.width();
    let h = grid.height();
    let w_usize = w as usize;
    let (ay, ax) = grid.divmod_width(u.0);
    let (by, bx) = grid.divmod_width(v.0);
    let dx = ax.abs_diff(bx);
    let dy = ay.abs_diff(by);
    if dy == 0 && dx == 1 {
        let min_x = ax.min(bx) as usize;
        if u32::from(ew.horizontal[(ay as usize) * w_usize + min_x]) == target_weight {
            return Some([false, false]);
        }
        if w == 2
            && target_weight < 3
            && u32::from(ew.horizontal[(ay as usize) * w_usize + 1]) == target_weight
        {
            return Some([true, false]);
        }
    } else if dy == 0
        && dx == w - 1
        && target_weight < w - 1
        && u32::from(ew.horizontal[(ay as usize) * w_usize + (w_usize - 1)]) == target_weight
    {
        return Some([true, false]);
    } else if dx == 0 && dy == 1 {
        let min_y = ay.min(by) as usize;
        if u32::from(ew.vertical[min_y * w_usize + (ax as usize)]) == target_weight {
            return Some([false, false]);
        }
        if h == 2
            && target_weight < 3
            && u32::from(ew.vertical[w_usize + (ax as usize)]) == target_weight
        {
            return Some([false, true]);
        }
    } else if dx == 0
        && dy == h - 1
        && target_weight < h - 1
        && u32::from(ew.vertical[((h as usize) - 1) * w_usize + (ax as usize)]) == target_weight
    {
        return Some([false, true]);
    }
    None
}

pub(crate) struct WeightedTorusPathFinder {
    seen_epoch: Vec<u32>,
    dist: Vec<u32>,
    cross: Vec<u8>,
    epoch: u32,
    heap: RadixHeap<u32>,
}

impl WeightedTorusPathFinder {
    pub(crate) fn new(num_nodes: usize) -> Self {
        Self {
            seen_epoch: vec![0u32; num_nodes],
            dist: vec![0u32; num_nodes],
            cross: vec![0u8; num_nodes],
            epoch: 0,
            heap: RadixHeap::new(),
        }
    }

    pub(crate) fn crossing_after_direct(
        &mut self,
        grid: &ImplicitGrid,
        ew: &GridEdgeWeights,
        u: NodeId,
        v: NodeId,
        target_weight: u32,
    ) -> Result<[bool; 2], WarpError> {
        let w = grid.width();
        let h = grid.height();
        let w_usize = w as usize;
        let (ay, ax) = grid.divmod_width(u.0);
        let (by, bx) = grid.divmod_width(v.0);
        let h0 = manhattan_torus_xy(ax, ay, bx, by, w, h);
        if h0 > target_weight {
            return Err(WarpError::CertificateInvalid);
        }

        let epoch = if self.epoch == u32::MAX {
            self.seen_epoch.fill(0);
            1
        } else {
            self.epoch + 1
        };
        self.epoch = epoch;
        self.heap.clear();

        let ui = u.0 as usize;
        self.seen_epoch[ui] = epoch;
        self.dist[ui] = 0;
        self.cross[ui] = 1u8;
        self.heap.push(h0, u.0 << 2);

        let mut best_cross: Option<u8> = None;

        while let Some((f, packed)) = self.heap.pop_min() {
            if f > target_weight {
                break;
            }
            let cur = packed >> 2;
            let p = (packed & 3) as u8;
            let ci = cur as usize;
            if self.seen_epoch[ci] != epoch {
                continue;
            }
            let (cy, cx) = grid.divmod_width(cur);
            let g = self.dist[ci];
            let hc = manhattan_torus_xy(cx, cy, bx, by, w, h);
            if f != g + hc {
                continue;
            }
            let settled_bit = 1u8 << (4 + p);
            if (self.cross[ci] & settled_bit) != 0 {
                continue;
            }
            self.cross[ci] |= settled_bit;
            if cur == v.0 {
                let is_better = match best_cross {
                    None => true,
                    Some(b) => p < b,
                };
                if g == target_weight && is_better {
                    best_cross = Some(p);
                    if p == 0 {
                        return Ok([false, false]);
                    }
                }
                continue;
            }
            let cy_u = cy as usize;
            let cx_u = cx as usize;
            let lx = if cx == 0 { w - 1 } else { cx - 1 };
            let rx = if cx + 1 == w { 0 } else { cx + 1 };
            let uy = if cy == 0 { h - 1 } else { cy - 1 };
            let dy_n = if cy + 1 == h { 0 } else { cy + 1 };
            let nbrs = [
                (
                    lx,
                    cy,
                    cy * w + lx,
                    u32::from(ew.horizontal[cy_u * w_usize + (lx as usize)]),
                    u8::from(cx == 0),
                ),
                (
                    rx,
                    cy,
                    cy * w + rx,
                    u32::from(ew.horizontal[cy_u * w_usize + cx_u]),
                    u8::from(cx + 1 == w),
                ),
                (
                    cx,
                    uy,
                    uy * w + cx,
                    u32::from(ew.vertical[(uy as usize) * w_usize + cx_u]),
                    if cy == 0 { 2u8 } else { 0u8 },
                ),
                (
                    cx,
                    dy_n,
                    dy_n * w + cx,
                    u32::from(ew.vertical[cy_u * w_usize + cx_u]),
                    if cy + 1 == h { 2u8 } else { 0u8 },
                ),
            ];
            for (nx, ny, next, w_e, step_cross) in nbrs {
                let Some(new_g) = g.checked_add(w_e) else {
                    continue;
                };
                if new_g > target_weight {
                    continue;
                }
                let hn = manhattan_torus_xy(nx, ny, bx, by, w, h);
                if hn > target_weight - new_g {
                    continue;
                }
                let new_p = p ^ step_cross;
                let disc_bit = 1u8 << new_p;
                let ni = next as usize;
                if self.seen_epoch[ni] != epoch || new_g < self.dist[ni] {
                    self.seen_epoch[ni] = epoch;
                    self.dist[ni] = new_g;
                    self.cross[ni] = disc_bit;
                    self.heap.push(new_g + hn, (next << 2) | u32::from(new_p));
                } else if new_g == self.dist[ni] && (self.cross[ni] & disc_bit) == 0 {
                    self.cross[ni] |= disc_bit;
                    self.heap.push(new_g + hn, (next << 2) | u32::from(new_p));
                }
            }
        }

        best_cross
            .map(|p| [(p & 1) != 0, (p & 2) != 0])
            .ok_or(WarpError::CertificateInvalid)
    }

    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.seen_epoch.len() * std::mem::size_of::<u32>()
            + self.dist.len() * std::mem::size_of::<u32>()
            + self.cross.len() * std::mem::size_of::<u8>()
    }
}

#[inline]
pub(crate) fn weighted_torus_crossing_lazy(
    grid: &ImplicitGrid,
    ew: &GridEdgeWeights,
    finder: &mut Option<WeightedTorusPathFinder>,
    u: NodeId,
    v: NodeId,
    target_weight: u32,
) -> Result<[bool; 2], WarpError> {
    if let Some(cross) = direct_weighted_torus_crossing(grid, ew, u, v, target_weight) {
        return Ok(cross);
    }
    finder
        .get_or_insert_with(|| WeightedTorusPathFinder::new(grid.num_nodes() as usize))
        .crossing_after_direct(grid, ew, u, v, target_weight)
}
