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
from .lattice import (
    MeshData,
    PlanLattice,
    adjacency_matrix,
    movable_nodes,
    outer_boundary_nodes,
)
from .quality import quality_report
from .surfaces import (
    SurfaceLadder,
    enforce_monotonicity,
    min_thickness as ladder_min_thickness,
)
from .terrain import TerrainField


def smooth_plan_xy(
    plan: PlanLattice,
    iterations: int,
    omega: float,
) -> PlanLattice:
    """Laplacian-smooth the interior plan nodes in xy (organic, turbomachinery-
    style core->annulus transition instead of straight grid lines at the
    square seam).  Outer-boundary nodes never move (domain bounds preserved);
    topology is unchanged, so the mesh stays fully hexahedral, just
    unstructured.  Callers must re-sample the terrain at the moved nodes
    (reprojection onto the surface).  Returns a new PlanLattice."""
    import dataclasses as dc

    if iterations <= 0:
        return plan
    A = adjacency_matrix(plan)
    movable = movable_nodes(plan)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0.0] = 1.0
    dinv_a = sp.diags(1.0 / deg) @ A
    pts = plan.points2d.copy()
    for it in range(iterations):
        mean = np.asarray(dinv_a @ pts).copy()
        upd = (1.0 - omega) * pts + omega * mean
        pts = np.where(movable[:, None], upd, pts)
        logger.info("plan laplacian pass %d/%d done", it + 1, iterations)
    return dc.replace(plan, points2d=pts)


def _cells_positive(pts2d: np.ndarray, cells: np.ndarray) -> bool:
    """All plan quads keep CCW orientation (no folded cells)."""
    p = pts2d[cells]
    v01 = p[:, 1] - p[:, 0]
    v03 = p[:, 3] - p[:, 0]
    cross = v01[:, 0] * v03[:, 1] - v01[:, 1] * v03[:, 0]
    return bool(np.all(cross > 0.0))


def smooth_plan_to_streets(
    plan: PlanLattice,
    street_p1: np.ndarray,
    street_p2: np.ndarray,
    capture: float,
    iterations: int,
    omega: float,
) -> PlanLattice:
    """Seed quad strips on streets and expand outward to the core boundary.

    Each pass Laplacian-relaxes the movable internal nodes, then attracts
    nodes within `capture` of a street segment toward their exact projection
    onto it (soft constraint, so the strip is pulled onto the street without
    collapsing: hard-pinning a whole swath of nodes onto a line folds cells).
    The alignment thus propagates outward from the street seeds until the
    fixed outer boundary / core-seam frame.  The mesh stays all-hex: every
    pass is accepted only if all plan quads keep positive orientation.
    Returns a new PlanLattice; callers re-sample the terrain at moved nodes."""
    import dataclasses as dc

    from .streets import project_onto_streets

    if iterations <= 0 or capture <= 0.0:
        return plan
    from .terrain import local_spacing

    A = adjacency_matrix(plan)
    movable = movable_nodes(plan)  # outer boundary never moves
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0.0] = 1.0
    dinv_a = sp.diags(1.0 / deg) @ A
    spacing = local_spacing(plan.points2d, plan.cells)
    pts = plan.points2d.copy()
    om = omega

    def attract(cand: np.ndarray) -> np.ndarray:
        proj, near = project_onto_streets(cand, street_p1, street_p2, capture)
        near = near & movable
        if not near.any():
            return cand
        disp = om * (proj - cand)
        # cap the attraction step at 0.4 x local spacing so neighbouring rows
        # are not collapsed onto the street (keeps the strip cells healthy)
        mag = np.linalg.norm(disp, axis=1)
        cap = 0.4 * spacing
        scale = np.where(near & (mag > cap), cap / np.maximum(mag, 1e-300), 1.0)
        return np.where(near[:, None], cand + disp * scale[:, None], cand)

    for it in range(iterations):
        mean = np.asarray(dinv_a @ pts)
        cand = np.where(movable[:, None], (1.0 - om) * pts + om * mean, pts)
        cand = attract(cand)
        if _cells_positive(cand, plan.cells):
            pts = cand
            logger.info("street-snap pass %d/%d accepted", it + 1, iterations)
        else:
            om *= 0.5
            if om < 1e-3:
                logger.info("street-snap pass %d rejected (folding), stopping", it + 1)
                break
            cand = np.where(movable[:, None], (1.0 - om) * pts + om * mean, pts)
            cand = attract(cand)
            if _cells_positive(cand, plan.cells):
                pts = cand
            else:
                break
    n_moved = int((~np.all(pts == plan.points2d, axis=1)).sum())
    logger.info("street-snap done: %d/%d plan nodes moved (capture=%.3g m)", n_moved, plan.n_plan_points, capture)
    return dc.replace(plan, points2d=pts)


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
    # smooth levels 2..K-1 only: level 0 is the ground (exact terrain) and
    # level 1 is the first z layer, whose thickness must not be changed by
    # smoothing (SPEC-invariant near-ground layer)
    if K < 3 or iterations <= 0:
        return out
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0.0] = 1.0
    dinv_a = sp.diags(1.0 / deg) @ A
    for it in range(iterations):
        mean = np.asarray(dinv_a @ out[2:K].T).T  # (K-2, P) neighbor means
        upd = (1.0 - omega) * out[2:K] + omega * mean
        out[2:K] = np.where(movable[None, :], upd, out[2:K])
        logger.info("laplacian pass %d/%d done (levels 2..%d)", it + 1, iterations, K - 1)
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


def ladder_off(cfg: Config, k: int) -> float:
    """Nominal offset of level k (level 1 = z_ladder[0]; slope_lift applies
    from level 2 up — reprojection here uses the flat nominal, the per-node
    slope lift stays inside B)."""
    return cfg.z_ladder[k - 1]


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
        S[k] = Badj[k] - ladder_off(cfg, k)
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
