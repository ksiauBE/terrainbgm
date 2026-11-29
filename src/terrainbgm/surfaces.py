"""Smoothed-surface ladder S_k (SPEC 4.3) — M3.

Replaces straight-z extrusion (M2) with an injective-by-construction ladder:

    S_0 = z_ground                       (exact terrain)
    S_k = gaussian_lowpass(z_ground, sigma_k)     k = 1..K-1
    B_0 = S_0
    B_k = S_k + z_ladder[k-1]            (cumulative nominal heights above the
                                          smoothed surface)
    B_K = z_top                          (flat lid, sigma = infinity)

sigma_k(n) = max(1.5 * sigma_growth^k * spacing(n),
                thickness_k / tan(theta_max_allowed))

with per-node local spacing (node spacing grows with radius, so the far field
is smoothed harder — the same scaling idea as the SPEC 4.2 anti-alias rule;
a single global sigma of 1.5 x max spacing would flatten core-scale terrain).
sigma_0 = 0 (S_0 exact); the lid is flat.

Monotonicity invariant (asserted in check_monotonicity, adapted in adapt.py):
    B_{k+1}(n) - B_k(n) >= min_thickness  everywhere,
min_thickness ~ 2 x near-ground (smallest plan) cell size.

Because columns stay vertical (x,y fixed per node), det(J) of every cell equals
det2D(plan) x (B_{k+1} - B_k), so positive block thickness ⟹ positive Jacobian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .lattice import PlanLattice
from .terrain import gaussian_lowpass

THETA_MAX_ALLOWED_DEG = 45.0  # SPEC 4.3 "theta_max_allowed" (not given numerically)
SIGMA_0_FACTOR = 1.5  # sigma_0 ~ 1.5 x node spacing (per node)


def min_thickness(cfg: Config, plan: PlanLattice) -> float:
    """min_thickness ~ 2 x near-ground cell size: 2 x the smallest plan-cell
    edge (the core is the finest region), but never above the requested first
    z-layer thickness t_1 — otherwise the monotonicity invariant would be
    unsatisfiable by construction (SPEC 4.3.5 "~" covers this)."""
    edges = np.linalg.norm(
        plan.points2d[plan.cells[:, 1]] - plan.points2d[plan.cells[:, 0]], axis=1
    )
    for a in range(1, 4):
        b = (a + 1) % 4
        edges = np.minimum(
            edges, np.linalg.norm(plan.points2d[plan.cells[:, b]] - plan.points2d[plan.cells[:, a]], axis=1)
        )
    t1 = float(nominal_thicknesses(cfg)[0])
    return min(2.0 * float(edges.min()), t1)


def nominal_thicknesses(cfg: Config) -> np.ndarray:
    """Nominal block thicknesses t_0..t_{K-1} from the z ladder (flat nominal)."""
    z = [0.0] + list(cfg.z_ladder) + [cfg.z_top]
    return np.diff(np.array(z, dtype=np.float64))


def base_sigma(cfg: Config, spacing: np.ndarray) -> np.ndarray:
    """Base per-node sigma per level, shape (K+1, P).  sigma[0] = 0 (exact),
    sigma[K] = inf (flat lid, unused)."""
    n_plan = spacing.shape[0]
    n_z = cfg.n_z
    thick = nominal_thicknesses(cfg)
    sigma = np.empty((n_z + 1, n_plan), dtype=np.float64)
    sigma[0] = 0.0
    tan_max = math.tan(math.radians(THETA_MAX_ALLOWED_DEG))
    for k in range(1, n_z):
        lower = thick[k - 1] / tan_max  # thickness of block k-1 drives sigma_k
        sigma[k] = np.maximum(SIGMA_0_FACTOR * cfg.sigma_growth ** k * spacing, lower)
    sigma[n_z] = np.inf
    return sigma


@dataclass(frozen=True)
class SurfaceLadder:
    """The ladder: surfaces S and interfaces B, shape (K+1, P) each."""

    S: np.ndarray  # (K+1, P) surfaces; S[0] = z_ground, S[K] unused (flat lid)
    B: np.ndarray  # (K+1, P) block interfaces; B[K] = z_top
    sigma: np.ndarray  # (K+1, P) realized per-node sigma
    sigma_mult: np.ndarray  # (K+1, P) adaptive multipliers (1.0 = base)

    @property
    def n_levels(self) -> int:
        return int(self.B.shape[0])


def interface_offsets(cfg: Config, slope: np.ndarray) -> np.ndarray:
    """Per-node interface offsets h_k(n), shape (n_z-1, P), for levels k=1..K-1.

    Level 1 keeps the nominal first-layer thickness z_ladder[0] (the first
    z layer is never lifted); higher levels are pushed up in steep terrain:
    h_k(n) = z_ladder[k-1] * (1 + slope_lift * slope(n)) for k >= 2.
    """
    n_z = cfg.n_z
    P = slope.shape[0]
    off = np.empty((n_z - 1, P))
    off[0] = cfg.z_ladder[0]
    lift = cfg.mesh.slope_lift
    for k in range(2, n_z):
        off[k - 1] = cfg.z_ladder[k - 1] * (1.0 + lift * slope)
    return off


def build_ladder(
    cfg: Config,
    plan: PlanLattice,
    z_ground: np.ndarray,
    spacing: np.ndarray,
    sigma_mult: np.ndarray | None = None,
) -> SurfaceLadder:
    """Smooth z_ground into S_k with sigma_k (x adaptive multipliers) and form
    the interfaces B.  No monotonicity enforcement here (see adapt.py)."""
    xy = plan.points2d
    n_plan = xy.shape[0]
    n_z = cfg.n_z
    base = base_sigma(cfg, spacing)
    if sigma_mult is None:
        sigma_mult = np.ones_like(base)
    sigma = base * sigma_mult
    S = np.empty((n_z + 1, n_plan), dtype=np.float64)
    S[0] = z_ground
    for k in range(1, n_z):
        S[k] = gaussian_lowpass(xy, z_ground, sigma[k])
    S[n_z] = cfg.z_top  # placeholder; lid handled via B
    from .terrain import slope_magnitude

    off = interface_offsets(cfg, slope_magnitude(xy, z_ground, plan.cells))
    B = np.empty((n_z + 1, n_plan), dtype=np.float64)
    B[0] = S[0]
    for k in range(1, n_z):
        B[k] = S[k] + off[k - 1]
    B[n_z] = cfg.z_top
    return SurfaceLadder(S=S, B=B, sigma=sigma, sigma_mult=sigma_mult)


def monotonicity_violations(B: np.ndarray, min_t: float) -> np.ndarray:
    """(K, P) bool: True where B_{k+1} - B_k < min_t (float-tolerant)."""
    return np.diff(B, axis=0) < min_t * (1.0 - 1e-9)


def check_monotonicity(B: np.ndarray, min_t: float) -> tuple[bool, np.ndarray]:
    v = monotonicity_violations(B, min_t)
    return (not v.any()), v


def enforce_monotonicity(B: np.ndarray, min_t: float, z_top: float) -> tuple[np.ndarray, int]:
    """Forward envelope enforcing B_{k+1} >= B_k + min_t everywhere.

    Geometrically this is what local sigma adaptation achieves at terrain
    peaks (where the smoothed surfaces converge): the upper interface is
    lifted locally, i.e. smoothed less there.  Returns (adjusted B, number of
    lifted (level, node) entries).  Raises ValueError if the lid block cannot
    satisfy the invariant (raise z_top).
    """
    Badj = B.copy()
    lifted = 0
    K = B.shape[0] - 1  # number of blocks; B[K] = z_top is the flat lid
    for k in range(K - 1):  # lift interfaces 1..K-1; the lid B[K] stays flat
        need = Badj[k] + min_t * (1.0 + 1e-9)  # epsilon: survive float rounding
        mask = Badj[k + 1] < need
        if mask.any():
            lifted += int(mask.sum())
            Badj[k + 1] = np.where(mask, need, Badj[k + 1])
    lid_thick = B[K] - Badj[K - 1]
    if float(lid_thick.min()) < min_t:
        raise ValueError(
            f"lid block cannot satisfy monotonicity: min lid thickness "
            f"{float(lid_thick.min()):.6g} < min_thickness {min_t:.6g}; raise z_top"
        )
    return Badj, lifted
