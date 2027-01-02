use crate::types::{
    DualCoord, GridEdgeWeights, MatchingSolution, NodeId, Topology, WarpError, WeightMode,
};

pub trait DualGridMetric {
    fn topology(&self) -> Topology;
    fn num_nodes(&self) -> u32;
    fn coord(&self, id: NodeId) -> DualCoord;
    fn node_id(&self, x: u32, y: u32) -> NodeId;
    fn neighbors_4(&self, id: NodeId) -> [Option<NodeId>; 4];
    fn manhattan_distance(&self, a: NodeId, b: NodeId) -> (u32, [bool; 2]);
    fn neighbors_4_with_weights(
        &self,
        id: NodeId,
        edge_weights: Option<&GridEdgeWeights>,
    ) -> [Option<(NodeId, u16)>; 4];
}

pub trait MwpmBackend {
    fn name(&self) -> &'static str;
    fn solve(
        &mut self,
        topology: Topology,
        weights: WeightMode,
        defects: &[NodeId],
        edge_weights: Option<&GridEdgeWeights>,
    ) -> Result<MatchingSolution, WarpError>;
}
