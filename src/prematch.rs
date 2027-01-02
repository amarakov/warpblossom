use crate::arena::{SolverArena, NONE_U32, STATE_FROZEN};
use crate::grid::ImplicitGrid;

pub(crate) fn prematch_two_pass<Ctx, E, N, C>(
    ctx: &mut Ctx,
    start_r: u32,
    end_r: u32,
    mut is_eligible: E,
    mut candidate_neighbors: N,
    mut pair_commit: C,
) -> u32
where
    E: FnMut(&Ctx, u32) -> bool,
    N: FnMut(&Ctx, u32) -> [u32; 4],
    C: FnMut(&mut Ctx, u32, u32),
{
    let mut paired = 0u32;

    for r in start_r..end_r {
        if !is_eligible(ctx, r) {
            continue;
        }
        let mut deg = 0u8;
        let mut last_nbr_r = NONE_U32;
        for vr in candidate_neighbors(ctx, r) {
            if vr != NONE_U32 && vr != r && is_eligible(ctx, vr) {
                if deg == 0 {
                    deg = 1;
                    last_nbr_r = vr;
                } else {
                    deg = 2;
                    break;
                }
            }
        }
        if deg == 1 {
            pair_commit(ctx, r, last_nbr_r);
            paired += 1;
        }
    }

    for r in start_r..end_r {
        if !is_eligible(ctx, r) {
            continue;
        }
        let mut found = NONE_U32;
        for vr in candidate_neighbors(ctx, r) {
            if vr != NONE_U32 && vr != r && is_eligible(ctx, vr) {
                found = vr;
                break;
            }
        }
        if found != NONE_U32 {
            pair_commit(ctx, r, found);
            paired += 1;
        }
    }

    paired
}

pub fn prematch_distance_1<const IS_TORUS: bool>(
    grid: &ImplicitGrid,
    arena: &mut SolverArena,
) -> u32 {
    let n_def = arena.num_defects;
    prematch_two_pass(
        arena,
        0,
        n_def,
        |a, r| a.match_region[r as usize] == NONE_U32,
        |a, r| {
            let u = a.leaf_node[r as usize];
            let mut out = [NONE_U32; 4];
            for (dir, slot) in out.iter_mut().enumerate() {
                if let Some(v) = grid.neighbor_dir::<IS_TORUS>(u, dir as u8) {
                    *slot = a.defect_region[v as usize];
                }
            }
            out
        },
        pair_dist1,
    )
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
