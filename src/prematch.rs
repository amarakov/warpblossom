use crate::arena::{SolverArena, NONE_U32, STATE_FROZEN};
use crate::grid::ImplicitGrid;

pub fn prematch_distance_1<const IS_TORUS: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
) -> u32 {
    let n_def = arena.num_defects as usize;
    let mut paired = 0u32;

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        let mut deg = 0u32;
        let mut last_nbr_r = NONE_U32;
        for dir in 0..4u8 {
            if let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                let vr = arena.defect_region[v as usize];
                if vr != NONE_U32 && vr != (r as u32) && arena.match_region[vr as usize] == NONE_U32
                {
                    deg += 1;
                    last_nbr_r = vr;
                }
            }
        }
        if deg == 1 && last_nbr_r != NONE_U32 {
            pair_dist1(arena, r as u32, last_nbr_r);
            paired += 1;
        }
    }

    for r in 0..n_def {
        if arena.match_region[r] != NONE_U32 {
            continue;
        }
        let u = arena.leaf_node[r];
        for dir in 0..4u8 {
            if let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir) {
                let vr = arena.defect_region[v as usize];
                if vr != NONE_U32 && vr != (r as u32) && arena.match_region[vr as usize] == NONE_U32
                {
                    pair_dist1(arena, r as u32, vr);
                    paired += 1;
                    break;
                }
            }
        }
    }

    paired
}

#[inline]
fn pair_dist1(arena: &mut SolverArena, r1: u32, r2: u32) {
    let i1 = r1 as usize;
    let i2 = r2 as usize;
    arena.state[i1] = STATE_FROZEN;
    arena.state[i2] = STATE_FROZEN;
    arena.radius_offset[i1] = 1;
    arena.radius_offset[i2] = 1;
    arena.match_region[i1] = r2;
    arena.match_my_leaf[i1] = r1;
    arena.match_peer_leaf[i1] = r2;
    arena.match_region[i2] = r1;
    arena.match_my_leaf[i2] = r2;
    arena.match_peer_leaf[i2] = r1;
    arena.tree_id[i1] = NONE_U32;
    arena.tree_id[i2] = NONE_U32;
}
