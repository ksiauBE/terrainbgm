"""Column construction: straight-z blocks per column (SPEC 4.3, M2).

M2 keeps vertical (straight-z) column edges — the smoothed-surface ladder of
M3 (surfaces.py) replaces this.  Per plan node n with ground height
g_n = z_ground(x_n, y_n), the interfaces are

    B_0(n) = g_n
    B_k(n) = g_n + z_ladder[k-1]        k = 1..K-1   (nominal heights above
                                                local terrain, SPEC 3)
    B_K(n) = z_top                      (flat lid, absolute)

so block k of the column spans [B_k, B_{k+1}] and its 8 corners sit on the
two (possibly warped) interface surfaces; cells are trilinear in between.
Monotonicity invariant (asserted): B_{k+1}(n) - B_k(n) > 0 everywhere and the
lid clears the terrain: max(B_{K-1}) < z_top.  (The min_thickness ~ 2 x
near-ground cell size bound of SPEC 4.3.5 is enforced by M3's adapt.py.)
"""

from __future__ import annotations

import numpy as np

from .config import Config, ConfigError
from .lattice import MeshData, PlanLattice, build_plan_lattice
from .surfaces import SurfaceLadder
from .terrain import TerrainError, TerrainField, sample_terrain


def z_interfaces(cfg: Config, z_ground: np.ndarray) -> np.ndarray:
    """Per-node interface heights B, shape (K+1, P).  Asserts the monotonicity
    invariant and lid clearance (never build a mesh that violates them)."""
    z_ground = np.asarray(z_ground, dtype=np.float64)
    n_plan = z_ground.shape[0]
    n_z = cfg.n_z
    B = np.empty((n_z + 1, n_plan), dtype=np.float64)
    B[0] = z_ground
    for k in range(1, n_z):
        B[k] = z_ground + cfg.z_ladder[k - 1]
    B[n_z] = cfg.z_top
    if float(B[n_z - 1].max()) >= cfg.z_top:
        raise TerrainError(
            f"z_top ({cfg.z_top}) does not clear the terrain: last interface reaches "
            f"{float(B[n_z - 1].max()):.6g} (max z_ground {float(z_ground.max()):.6g} + "
            f"z_ladder[-1] {cfg.z_ladder[-1]:.6g}); raise z_top"
        )
    thick = np.diff(B, axis=0)
    if float(thick.min()) <= 0.0:
        raise TerrainError(
            f"monotonicity invariant violated: min block thickness {float(thick.min()):.6g} <= 0"
        )
    return B


def build_mesh(
    cfg: Config,
    plan: PlanLattice | None = None,
    terrain: TerrainField | None = None,
    ladder: SurfaceLadder | None = None,
) -> MeshData:
    """Plan lattice + terrain -> hex mesh.

    Interfaces B come from `ladder` (M3 smoothed-surface ladder) when given,
    else straight-z columns: B_k = z_ground + z_ladder[k-1] (M2), flat when
    terrain mode is 'flat'.
    """
    if plan is None:
        plan = build_plan_lattice(cfg)
    n_plan = plan.n_plan_points
    n_plan_cells = plan.n_plan_cells
    n_z = cfg.n_z

    if terrain is None and cfg.terrain.mode == "stl":
        if cfg.terrain.stl is None:
            raise ConfigError("terrain.mode 'stl' requires terrain.stl")
        terrain = sample_terrain(cfg.terrain.stl, plan)
    if terrain is not None:
        z_ground = terrain.z_ground
    else:
        z_ground = np.full(n_plan, cfg.terrain.z, dtype=np.float64)
    if z_ground.shape[0] != n_plan:
        raise TerrainError("terrain field size does not match the plan lattice")
    B = ladder.B if ladder is not None else z_interfaces(cfg, z_ground)

    # points: level-major, point id = level * n_plan + plan_id; z per point
    # comes from the per-node interface B[level, plan_id]
    xy = np.tile(plan.points2d, (n_z + 1, 1))
    blend = cfg.mesh.normal_blend
    if blend > 0.0:
        # tilt the columns toward the ground-surface normal near the ground,
        # blending back to vertical at the lid: xy offset at level k is
        # -blend * (1 - h/H) * h * grad(z_ground), with h = B_k - B_0 and
        # H = z_top - B_0.  Level 0 (h=0) and the lid (w=0) never move, and
        # outer-boundary nodes stay fixed so the domain bounds are preserved.
        from .lattice import outer_boundary_nodes
        from .terrain import gradient, local_spacing

        g = gradient(plan.points2d, z_ground, plan.cells)  # (P, 2)
        sp_loc = local_spacing(plan.points2d, plan.cells)  # (P,)
        H = (cfg.z_top - B[0])[None, :]  # (1, P)
        h = B - B[0][None, :]  # (K+1, P)
        w = blend * np.clip(1.0 - h / H, 0.0, 1.0)  # (K+1, P)
        off = -w[:, :, None] * h[:, :, None] * g[None, :, :]  # (K+1, P, 2)
        # cap the xy shift at half a local cell so cells can never fold over
        mag = np.linalg.norm(off, axis=2)  # (K+1, P)
        cap = 0.5 * sp_loc[None, :]
        scale = np.where(mag > cap, cap / np.maximum(mag, 1e-300), 1.0)
        off = off * scale[:, :, None]
        off[:, outer_boundary_nodes(plan), :] = 0.0
        xy = xy + off.reshape(-1, 2)
    points = np.column_stack([xy, B.reshape(-1)]).astype(np.float64)

    # cells: column-major by lattice position; cell = plan_cell * n_z + zblock
    cells = np.empty((n_plan_cells * n_z, 8), dtype=np.int64)
    zb = np.tile(np.arange(n_z, dtype=np.int64), n_plan_cells)
    pc = np.repeat(np.arange(n_plan_cells, dtype=np.int64), n_z)
    corners = plan.cells[pc]  # (C, 4) plan ids, CCW
    base = zb * n_plan
    cells[:, 0:4] = base[:, None] + corners
    cells[:, 4:8] = (zb + 1)[:, None] * n_plan + corners

    return MeshData(
        points=points,
        cells=cells,
        cell_region=plan.cell_region[pc],
        cell_sector=plan.cell_sector[pc],
        cell_ring=plan.cell_ring[pc],
        cell_zblock=zb.astype(np.int16),
        z_interfaces=B,
    )
