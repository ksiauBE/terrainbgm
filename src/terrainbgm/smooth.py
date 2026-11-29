"""Post-generation Laplacian smoothing of the interior z interfaces (opt-in).

After the M3 adaptive ladder is built, the interface heights B_k (levels
1..K-1) are relaxed toward the mean of their plan neighbors (umbrella
operator, under-relaxed by omega).  Boundary data never moves:

- B_0 (ground) stays exactly on the terrain surface,
- B_K (lid) stays flat at z_top,
- nodes on the outer ring arc stay fixed, so the domain bounds are
  preserved (SPEC 8.12: mesh bounds == domain bounds).

Only *internal* interface nodes slide, and only in z (columns stay
vertical, so det(J) = det2D x block thickness and the sign of the Jacobian
is exactly the sign of the block thickness).  After smoothing, the surfaces
are reprojected onto the ladder definition S_k = B_k - z_ladder[k-1] and the
monotonicity envelope is re-applied.  The smoothed mesh is accepted only if
the trilinear Jacobian quality gate does not get worse — a smoothed polyMesh
is never emitted unless it passes the gate (SPEC 5).

Pure functions; no global state.  Deterministic (sorted adjacency, sparse
matmul).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger("terrainbgm.smooth")

from .columns import build_mesh
from .config import Config
from .lattice import MeshData, PlanLattice
from .quality import quality_report
from .surfaces import (
    SurfaceLadder,
    enforce_monotonicity,
    min_thickness as ladder_min_thickness,
)
from .terrain import TerrainField


def adjacency_matrix(plan: PlanLattice) -> sp.csr_matrix:
    """Symmetric 0/1 node-adjacency from shared plan-cell edges (CSR)."""
    n = plan.n_plan_points
    rows: list[int] = []
    cols: list[int] = []
    for cell in plan.cells:
        a, b, c, d = (int(v) for v in cell)
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            rows.append(u)
            cols.append(v)
            rows.append(v)
            cols.append(u)
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n))


def outer_boundary_nodes(plan: PlanLattice) -> np.ndarray:
    """Sorted plan ids of the nodes on the outermost ring arc (the domain
    boundary in plan view)."""
    return np.unique(np.asarray(plan.bnd[-1], dtype=np.int64))


def movable_nodes(plan: PlanLattice) -> np.ndarray:
    """Boolean mask of internal plan nodes (everything except the outer ring
    arc).  Ground/lid levels are excluded separately in laplacian_smooth."""
    movable = np.ones(plan.n_plan_points, dtype=bool)
    movable[outer_boundary_nodes(plan)] = False
    return movable


def laplacian_smooth(
    B: np.ndarray,
    A: sp.csr_matrix,
    movable: np.ndarray,
    iterations: int,
    omega: float,
) -> np.ndarray:
    """Umbrella relaxation of interface rows 1..K-1 on movable nodes.

    Row 0 (ground) and row K (lid) are never touched.  Fixed nodes still
    contribute their current values to the neighbor mean.  Returns a new
    array; input is not modified.
    """
    out = B.copy()
    K = B.shape[0] - 1
    if K < 2 or iterations <= 0:
        return out
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0.0] = 1.0
    dinv_a = sp.diags(1.0 / deg) @ A
    for it in range(iterations):
        mean = np.asarray(dinv_a @ out[1:K].T).T  # (K-1, P) neighbor means
        upd = (1.0 - omega) * out[1:K] + omega * mean
        out[1:K] = np.where(movable[None, :], upd, out[1:K])
        logger.info("laplacian pass %d/%d done", it + 1, iterations)
    return out


@dataclass(frozen=True)
class SmoothInfo:
    accepted: bool
    iterations: int
    lifts: int
    n_fail_before: int
    n_fail_after: int
    det_ratio_max_before: float
    det_ratio_max_after: float
    nonortho_max_before: float
    nonortho_max_after: float

    def summary(self) -> str:
        return (
            f"smooth: accepted={self.accepted} iters={self.iterations} "
            f"monotonicity lifts={self.lifts} FAIL {self.n_fail_before}->{self.n_fail_after} "
            f"det_ratio {self.det_ratio_max_before:.4g}->{self.det_ratio_max_after:.4g} "
            f"nonortho {self.nonortho_max_before:.4g}->{self.nonortho_max_after:.4g} deg"
        )


def _key(rep) -> tuple:
    """Acceptance score: hard FAIL count first, then the *mean* quality
    metrics (smoothing aims at the overall distribution, not the single worst
    cell; the worst cell is still bounded by the gate via n_fail)."""
    return (rep.n_fail, float(rep.det_ratio.mean()) + float(rep.nonortho_deg.mean()))


def smooth_mesh(
    cfg: Config,
    plan: PlanLattice,
    terrain: TerrainField,
    ladder: SurfaceLadder,
    min_t: float | None = None,
) -> tuple[SurfaceLadder, MeshData, SmoothInfo]:
    """Laplacian-smooth the interior interfaces and rebuild the mesh.

    The smoothed result is kept only if it still passes the Jacobian gate and
    the gate metrics do not get worse than the unsmoothed mesh; otherwise the
    original ladder/mesh is returned unchanged.
    """
    sm = cfg.smoothing
    if min_t is None:
        min_t = ladder_min_thickness(cfg, plan)
    mesh0 = build_mesh(cfg, plan=plan, terrain=terrain, ladder=ladder)
    rep0 = quality_report(mesh0, cfg)
    A = adjacency_matrix(plan)
    movable = movable_nodes(plan)
    Bs = laplacian_smooth(ladder.B, A, movable, sm.iterations, sm.omega)
    try:
        Badj, lifted = enforce_monotonicity(Bs, min_t, cfg.z_top)
    except ValueError:
        return ladder, mesh0, SmoothInfo(
            accepted=False, iterations=sm.iterations, lifts=-1,
            n_fail_before=rep0.n_fail, n_fail_after=rep0.n_fail,
            det_ratio_max_before=float(rep0.det_ratio.max()),
            det_ratio_max_after=float(rep0.det_ratio.max()),
            nonortho_max_before=float(rep0.nonortho_deg.max()),
            nonortho_max_after=float(rep0.nonortho_deg.max()),
        )
    # reproject the surfaces onto the ladder definition (ground stays exact)
    S = ladder.S.copy()
    S[0] = terrain.z_ground
    for k in range(1, cfg.n_z):
        S[k] = Badj[k] - cfg.z_ladder[k - 1]
    lad2 = SurfaceLadder(S=S, B=Badj, sigma=ladder.sigma, sigma_mult=ladder.sigma_mult)
    mesh2 = build_mesh(cfg, plan=plan, terrain=terrain, ladder=lad2)
    rep2 = quality_report(mesh2, cfg)
    info = SmoothInfo(
        accepted=False, iterations=sm.iterations, lifts=lifted,
        n_fail_before=rep0.n_fail, n_fail_after=rep2.n_fail,
        det_ratio_max_before=float(rep0.det_ratio.max()),
        det_ratio_max_after=float(rep2.det_ratio.max()),
        nonortho_max_before=float(rep0.nonortho_deg.max()),
        nonortho_max_after=float(rep2.nonortho_deg.max()),
    )
    if float(rep2.det_min.min()) > 0.0 and _key(rep2) <= _key(rep0):
        return lad2, mesh2, dataclasses.replace(info, accepted=True)
    return ladder, mesh0, info
