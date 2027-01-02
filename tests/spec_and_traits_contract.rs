use std::fs;
use std::path::PathBuf;
use warpblossom::{
    BoundaryMode, DualGridMetric, GridEdgeWeights, GridMetric2D, NodeId, Topology, WeightMode,
};

#[test]
fn spec_json_matches_current_contract_and_dependencies() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let raw = fs::read_to_string(manifest_dir.join("spec.json")).expect("read spec.json");
    let spec: serde_json::Value = serde_json::from_str(&raw).expect("valid spec json");

    assert_eq!(spec["schema"].as_str(), Some("warpblossom-spec-v1"));
    assert_eq!(
        spec["weight_modes"]["SmallIntegerWeight"]["requires_positive_weights"].as_bool(),
        Some(true)
    );
    assert_eq!(
        spec["weight_modes"]["SmallIntegerWeight"]["min_edge_weight"].as_u64(),
        Some(1)
    );
    assert_eq!(
        spec["weight_modes"]["SmallIntegerWeight"]["csr_non_negative_weights_allowed"].as_bool(),
        Some(true)
    );
    assert!(spec["public_rust_api_contract"]["csr_general_graph_api"].is_object());
    let runtime_rayon = spec["dependencies_policy"]["runtime"]["rayon"]
        .as_str()
        .expect("rayon policy");
    assert!(runtime_rayon.contains("unconditional"));
    let trait_methods = spec["public_rust_api_contract"]["traits"][0]["methods"]
        .as_array()
        .expect("DualGridMetric methods");
    assert!(trait_methods
        .iter()
        .any(|m| m.as_str().is_some_and(|s| s.contains("neighbors_4_with_weights"))));
    assert!(!trait_methods
        .iter()
        .any(|m| m.as_str().is_some_and(|s| s.contains("fn edge_weight"))));
    let prematch_pillar = spec["core_architectural_pillars"]
        .as_array()
        .expect("pillars")
        .iter()
        .find(|p| p["id"].as_str() == Some("pillar-4-dense-50pct-distance1-prematch"))
        .expect("prematch pillar");
    assert_eq!(prematch_pillar["initial_radius_offset_2x_unit"].as_u64(), Some(1));
    let cert_complexity = spec["verification_and_oracle_contract"]["primal_dual_certificate_self_check"]
        ["complexity"]
        .as_str()
        .expect("cert complexity");
    assert!(cert_complexity.contains("superlinear"));
}

#[test]
fn dual_grid_metric_neighbors_4_with_weights_planar_free_and_open() {
    for boundary_mode in [BoundaryMode::Free, BoundaryMode::OpenBoundaryVirtualNodes] {
        let topo = Topology::PlanarGrid2D {
            width: 3,
            height: 2,
            boundary_mode,
        };
        let grid = GridMetric2D::new(topo).expect("planar grid");
        let ew = GridEdgeWeights {
            horizontal: vec![2, 3, 4, 5],
            vertical: vec![6, 7, 8],
        };
        grid.validate_edge_weights(WeightMode::SmallIntegerWeight { max_edge_weight: 8 }, Some(&ew))
            .expect("valid planar weights");

        let unit_0 = grid.neighbors_4_with_weights(NodeId(0), None);
        assert_eq!(
            unit_0,
            [None, Some((NodeId(1), 1)), None, Some((NodeId(3), 1))]
        );

        let w_0 = grid.neighbors_4_with_weights(NodeId(0), Some(&ew));
        assert_eq!(
            w_0,
            [None, Some((NodeId(1), 2)), None, Some((NodeId(3), 6))]
        );

        let w_4 = grid.neighbors_4_with_weights(NodeId(4), Some(&ew));
        assert_eq!(
            w_4,
            [
                Some((NodeId(3), 4)),
                Some((NodeId(5), 5)),
                Some((NodeId(1), 7)),
                None,
            ]
        );
    }
}

#[test]
fn dual_grid_metric_neighbors_4_with_weights_torus_2x2_distinguishes_parallel_edges() {
    let topo = Topology::TorusGrid2D {
        width: 2,
        height: 2,
    };
    let grid = GridMetric2D::new(topo).expect("2x2 torus");
    let ew = GridEdgeWeights {
        horizontal: vec![3, 11, 5, 13],
        vertical: vec![7, 17, 19, 23],
    };
    grid.validate_edge_weights(
        WeightMode::SmallIntegerWeight {
            max_edge_weight: 25,
        },
        Some(&ew),
    )
    .expect("valid 2x2 torus weights");

    let unit_0 = grid.neighbors_4_with_weights(NodeId(0), None);
    assert_eq!(
        unit_0,
        [
            Some((NodeId(1), 1)),
            Some((NodeId(1), 1)),
            Some((NodeId(2), 1)),
            Some((NodeId(2), 1)),
        ]
    );

    let w_0 = grid.neighbors_4_with_weights(NodeId(0), Some(&ew));
    assert_eq!(
        w_0,
        [
            Some((NodeId(1), 11)),
            Some((NodeId(1), 3)),
            Some((NodeId(2), 19)),
            Some((NodeId(2), 7)),
        ]
    );

    let w_1 = grid.neighbors_4_with_weights(NodeId(1), Some(&ew));
    assert_eq!(
        w_1,
        [
            Some((NodeId(0), 3)),
            Some((NodeId(0), 11)),
            Some((NodeId(3), 23)),
            Some((NodeId(3), 17)),
        ]
    );

    let w_3 = grid.neighbors_4_with_weights(NodeId(3), Some(&ew));
    assert_eq!(
        w_3,
        [
            Some((NodeId(2), 5)),
            Some((NodeId(2), 13)),
            Some((NodeId(1), 17)),
            Some((NodeId(1), 23)),
        ]
    );
}
