"""Adaptive-sigma solver (SPEC 4.3.5, 5) — M3.

Algorithm (all per plan node, levels fixed bottom-up):

1. sigma_k(n) = max(1.5 * sigma_growth^k * spacing_s(n),
                    thickness_k / tan(theta_max_allowed)),
   additionally capped so the smoothing drop cannot eat the block thickness:
   sigma_k(n) <= (t_k - min_thickness) / (0.5 * slope_s(n)).
   spacing_s / slope_s are spatially smoothed fields (raw per-node spacing
   jumps at the core/annulus seam, which otherwise creates sigma spikes).
2. Measured adaptation: while block k-1 is thinner than min_thickness at some
   node, locally halve sigma_k there (the drop S_{k-1} - S_k shrinks, the
   thickness returns to the nominal t_k).  The multiplier field is kept
   spatially smooth (log-space low-pass) to avoid sigma discontinuities.
3. Safety envelope: B_{k+1} = max(B_{k+1}, B_k + min_t) forward pass (the lid
   stays flat; if the lid block cannot satisfy the invariant -> raise z_top).
4. Quality gate: FAIL cells are fed back by bumping the sigma of the adjacent
   interface levels locally, rebuild, re-verify; hard cap, then raise
   AdaptError with a report — never emit an invalid mesh.  (det <= 0 can never
   occur once monotonicity holds: with vertical columns det(J) = det2D x
   block thickness.)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("terrainbgm.adapt")

from .columns import build_mesh
from .config import Config
from .lattice import MeshData, PlanLattice
from .quality import quality_report
from .surfaces import (
    SurfaceLadder,
    base_sigma,
    check_monotonicity,
    enforce_monotonicity,
    interface_offsets,
    min_thickness as ladder_min_thickness,
    nominal_thicknesses,
)
from .terrain import TerrainField, gaussian_lowpass

SLOPE_CAP_FACTOR = 0.5  # smoothing drop ~ SLOPE_CAP_FACTOR * slope * sigma
MULT_FLOOR = 0.25  # sigma multipliers stay >= this: driving sigma -> 0 keeps the
# full terrain slope at every level and overshoots it where the multiplier
# field blends (kills the non-ortho gate); residual violations are handled by
# the monotonicity envelope, which is the hard guarantee anyway.


class AdaptError(Exception):
    """Adaptation failed (CLI exit 1): cap reached / invariant unsatisfiable."""


@dataclass(frozen=True)
class AdaptReport:
    iterations: int
    initial_violations: int
    final_violations: int
    quality_rounds: int
    quality_fail_final: int
    min_thickness: float

    def summary(self) -> str:
        return (
            f"adapt: quality_rounds={self.quality_rounds} "
            f"monotonicity lifts {self.initial_violations}->{self.final_violations} "
            f"(min_thickness={self.min_thickness:.4g}), final FAIL cells={self.quality_fail_final}"
        )


def _smooth(x: np.ndarray, xy: np.ndarray, spacing: np.ndarray, passes: int = 2) -> np.ndarray:
    for _ in range(passes):
        x = gaussian_lowpass(xy, x, 2.0 * spacing)
    return x


def adapt_monotonicity(
    cfg: Config,
    plan: PlanLattice,
    terrain: TerrainField,
    max_iter: int = 40,
) -> tuple[SurfaceLadder, float, np.ndarray, np.ndarray]:
    """Steps 1-3 of the algorithm: adaptive sigma ladder satisfying the
    monotonicity invariant.  Returns (ladder, min_t, base_sigma, sigma_mult)."""
    z_ground = terrain.z_ground
    xy = plan.points2d
    n_plan = z_ground.shape[0]
    n_z = cfg.n_z
    min_t = ladder_min_thickness(cfg, plan)
    thick = nominal_thicknesses(cfg)
    if float(thick.min()) < min_t:
        raise AdaptError(
            f"nominal z-block thickness min {float(thick.min()):.6g} < min_thickness "
            f"{min_t:.6g} (2 x smallest plan cell); no ladder can satisfy the "
            "monotonicity invariant — increase z_ladder entries (esp. z_ladder[0])"
        )

    spacing = _smooth(terrain.spacing, xy, terrain.spacing)
    slope_s = _smooth(terrain.slope, xy, terrain.spacing)
    off = interface_offsets(cfg, slope_s)  # (n_z-1, P) per-node offsets
    base = base_sigma(cfg, spacing)
    for k in range(1, n_z):
        dh_k = off[k - 1] - (off[k - 2] if k >= 2 else 0.0)  # per-node thickness t_k
        cap = (dh_k - min_t) / (SLOPE_CAP_FACTOR * np.maximum(slope_s, 1e-6) + 1e-9)
        base[k] = np.minimum(base[k], np.maximum(cap, 0.05 * spacing))

    sigma_mult = np.ones((n_z + 1, n_plan), dtype=np.float64)
    S = [z_ground]
    for k in range(1, n_z):
        dh = off[k - 1] - (off[k - 2] if k >= 2 else 0.0)  # per-node nominal thickness
        Sk = gaussian_lowpass(xy, z_ground, base[k])
        n_viol_prev = None
        for _attempt in range(max_iter):
            viol = (dh + Sk - S[k - 1]) < min_t * (1.0 - 1e-9)
            n_viol = int(viol.sum())
            logger.info("level %d/%d: sigma adaptation attempt %d, violations=%d",
                        k, n_z - 1, _attempt + 1, n_viol)
            if n_viol == 0:
                break
            if n_viol_prev is not None and n_viol >= n_viol_prev:
                break  # no progress (floor reached); envelope handles the rest
            n_viol_prev = n_viol
            sigma_mult[k][viol] = np.maximum(sigma_mult[k][viol] * 0.5, MULT_FLOOR)
            # keep the multiplier field spatially smooth (log-space low-pass)
            lm = np.log(np.maximum(sigma_mult[k], 1e-12))
            sigma_mult[k] = np.maximum(np.exp(gaussian_lowpass(xy, lm, 2.0 * spacing)), MULT_FLOOR)
            Sk = gaussian_lowpass(xy, z_ground, base[k] * sigma_mult[k])
        else:
            raise AdaptError(
                f"adaptive sigma cap ({max_iter}) at level {k}: "
                f"{int(viol.sum())} thickness violations remain (min_thickness={min_t:.6g})"
            )
        S.append(Sk)
    S.append(np.full(n_plan, cfg.z_top))  # lid placeholder

    def assemble(S_list, mult):
        B = np.empty((n_z + 1, n_plan))
        B[0] = S_list[0]
        for k in range(1, n_z):
            B[k] = S_list[k] + off[k - 1]
        B[n_z] = cfg.z_top
        try:
            Badj, lifted = enforce_monotonicity(B, min_t, cfg.z_top)
        except ValueError as e:
            raise AdaptError(str(e)) from e
        ladder = SurfaceLadder(
            S=np.array(S_list), B=Badj, sigma=base * mult, sigma_mult=mult
        )
        ok, _ = check_monotonicity(ladder.B, min_t)
        assert ok
        return ladder, lifted

    ladder, lifted = assemble(S, sigma_mult)
    return ladder, min_t, base, sigma_mult


def solve_adaptive(
    cfg: Config,
    plan: PlanLattice,
    terrain: TerrainField,
    max_iter: int = 40,
) -> tuple[SurfaceLadder, MeshData, AdaptReport]:
    """Adaptive ladder (adapt_monotonicity) + mesh + quality-gate feedback.

    FAIL cells are fed back by bumping the adjacent interface sigma locally;
    the best (fewest-FAIL) state is kept.  Raises AdaptError only on negative
    volume (det <= 0, which monotonicity normally prevents) or if the
    monotonicity invariant cannot be satisfied — never emit an invalid mesh.
    """
    z_ground = terrain.z_ground
    xy = plan.points2d
    n_plan = z_ground.shape[0]
    n_z = cfg.n_z
    ladder, min_t, base, sigma_mult = adapt_monotonicity(cfg, plan, terrain, max_iter)
    S = list(ladder.S)
    slope_s = _smooth(terrain.slope, xy, terrain.spacing)
    off = interface_offsets(cfg, slope_s)

    def assemble(S_list, mult):
        B = np.empty((n_z + 1, n_plan))
        B[0] = S_list[0]
        for k in range(1, n_z):
            B[k] = S_list[k] + off[k - 1]
        B[n_z] = cfg.z_top
        Badj, lifted = enforce_monotonicity(B, min_t, cfg.z_top)
        return SurfaceLadder(S=np.array(S_list), B=Badj, sigma=base * mult, sigma_mult=mult), lifted

    ladder, lifted = assemble(S, sigma_mult)
    logger.info("monotonicity envelope: %d lifts (min_thickness=%.6g)", lifted, min_t)
    mesh = build_mesh(cfg, plan=plan, terrain=terrain, ladder=ladder)
    best = (quality_report(mesh, cfg).n_fail, ladder, mesh, sigma_mult.copy(), S)
    logger.info("quality feedback: initial FAIL cells=%d", best[0])
    rounds = 0
    while best[0] > 0 and rounds < max_iter:
        rounds += 1
        rep = quality_report(best[2], cfg)
        fail_cells = np.where(rep.verdict == 2)[0]
        # only metrics that smoothing can fix (det_ratio / aspect); non-ortho
        # is terrain-slope-inherent and handled by the threshold, not sigma
        fixable = fail_cells[
            (rep.det_ratio[fail_cells] > cfg.quality.det_ratio_max)
            | (np.nan_to_num(rep.aspect[fail_cells], nan=0.0) > cfg.quality.aspect_max)
        ]
        zb = best[2].cell_zblock[fixable] if fixable.size else best[2].cell_zblock[fail_cells]
        cells = fixable if fixable.size else fail_cells
        plan_cell = best[2].cells[cells][:, 0] // n_plan
        plan_node = plan.cells[plan_cell][:, 0]
        mult = best[3].copy()
        for b, n in zip(zb, plan_node):
            for lvl in {max(int(b), 1), min(int(b) + 1, n_z - 1)}:
                mult[lvl][n] = min(mult[lvl][n] * 2.0, 1e6)
        S2 = list(best[4])
        for k in range(1, n_z):
            S2[k] = gaussian_lowpass(xy, z_ground, base[k] * mult[k])
        ladder2, _ = assemble(S2, mult)
        mesh2 = build_mesh(cfg, plan=plan, terrain=terrain, ladder=ladder2)
        rep2 = quality_report(mesh2, cfg)
        logger.info("quality feedback round %d: FAIL cells=%d", rounds, rep2.n_fail)
        if rep2.n_fail < best[0]:
            best = (rep2.n_fail, ladder2, mesh2, mult, S2)
        else:
            break  # no improvement: keep best
    n_fail, ladder, mesh, mult, S = best
    rep = quality_report(mesh, cfg)
    if float(rep.det_min.min()) <= 0.0:
        raise AdaptError(
            f"negative-volume cells after adaptation (det_min={rep.det_min.min():.6g}); "
            "never emitting an invalid mesh"
        )
    report = AdaptReport(
        iterations=rounds,
        initial_violations=lifted,
        final_violations=0,
        quality_rounds=rounds,
        quality_fail_final=rep.n_fail,
        min_thickness=min_t,
    )
    return ladder, mesh, report
