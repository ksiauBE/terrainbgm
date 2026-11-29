"""Property tests for smooth.py (post-generation Laplacian smoothing).

Synthetic wavy terrain on the small plan lattice: smoothing must reduce
interface roughness, never move boundary data (ground / lid / outer ring
arc), keep the monotonicity invariant, keep the Jacobian gate green, and
be deterministic.
"""

from __future__ import annotations

import numpy as np
import pytest

from terrainbgm.columns import build_mesh
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.quality import quality_report
from terrainbgm.smooth import (
    adjacency_matrix,
    laplacian_smooth,
    movable_nodes,
    outer_boundary_nodes,
    smooth_mesh,
)
from terrainbgm.surfaces import (
    SurfaceLadder,
    build_ladder,
    check_monotonicity,
    enforce_monotonicity,
    min_thickness,
)
from terrainbgm.terrain import TerrainField, local_spacing, slope_magnitude
from tests.conftest import small_config


def _synthetic(tmp_path):
    cfg = small_config(smoothing={"enabled": True, "iterations": 8, "omega": 0.5})
    plan = build_plan_lattice(cfg)
    xy = plan.points2d
    z = 1.5 * np.sin(xy[:, 0] / 3.0) * np.cos(xy[:, 1] / 4.0)  # stays below z_top
    spacing = local_spacing(xy, plan.cells)
    tf = TerrainField(
        z_ground=z,
        z_raw=z.copy(),
        slope=slope_magnitude(xy, z, plan.cells),
        spacing=spacing,
        stl="synthetic",
        n_triangles=0,
    )
    base = build_ladder(cfg, plan, tf.z_ground, spacing)
    min_t = min_thickness(cfg, plan)
    B, _lifted = enforce_monotonicity(base.B, min_t, cfg.z_top)
    ladder = SurfaceLadder(S=base.S, B=B, sigma=base.sigma, sigma_mult=base.sigma_mult)
    return cfg, plan, tf, ladder, min_t


def _roughness(B: np.ndarray, A) -> float:
    """Mean |Laplacian| of interface rows 1..K-1 (0 for a linear/flat field)."""
    K = B.shape[0] - 1
    lap = (A @ B[1:K].T).T - np.asarray(A.sum(axis=1)).ravel()[None, :] * B[1:K]
    return float(np.abs(lap).mean())


def test_adjacency_symmetric_and_deterministic():
    _, plan, *_ = _synthetic(None)
    A1 = adjacency_matrix(plan)
    A2 = adjacency_matrix(plan)
    assert (A1 != A2).nnz == 0
    D = (A1 - A1.T).tocoo()
    assert D.nnz == 0  # symmetric
    assert np.all(np.asarray(A1.sum(axis=1)).ravel() > 0)  # no isolated nodes


def test_laplacian_preserves_constant_and_boundaries():
    cfg, plan, tf, ladder, min_t = _synthetic(None)
    A = adjacency_matrix(plan)
    movable = movable_nodes(plan)
    B = ladder.B
    out = laplacian_smooth(B, A, movable, iterations=8, omega=0.5)
    # ground and lid rows untouched
    assert np.array_equal(out[0], B[0])
    assert np.array_equal(out[-1], B[-1])
    # outer ring arc nodes untouched on every level
    outer = outer_boundary_nodes(plan)
    assert np.array_equal(out[:, outer], B[:, outer])
    # constant field is a fixed point
    C = np.tile(np.linspace(0.0, 10.0, B.shape[0])[:, None], (1, B.shape[1]))
    outc = laplacian_smooth(C, A, movable, iterations=5, omega=0.7)
    assert np.allclose(outc, C)
    # determinism
    out2 = laplacian_smooth(B, A, movable, iterations=8, omega=0.5)
    assert np.array_equal(out, out2)


def test_laplacian_reduces_roughness():
    cfg, plan, tf, ladder, min_t = _synthetic(None)
    A = adjacency_matrix(plan)
    movable = movable_nodes(plan)
    out = laplacian_smooth(ladder.B, A, movable, iterations=8, omega=0.5)
    assert _roughness(out, A) < _roughness(ladder.B, A)


def test_smooth_mesh_accepts_and_keeps_invariants():
    cfg, plan, tf, ladder, min_t = _synthetic(None)
    lad2, mesh2, info = smooth_mesh(cfg, plan, tf, ladder, min_t)
    assert info.accepted
    assert info.n_fail_after <= info.n_fail_before
    # monotonicity invariant still holds
    ok, _ = check_monotonicity(lad2.B, min_t)
    assert ok
    # ground exactly on terrain, lid flat
    assert np.array_equal(lad2.B[0], tf.z_ground)
    assert np.all(lad2.B[-1] == cfg.z_top)
    # outer boundary interfaces unchanged
    outer = outer_boundary_nodes(plan)
    assert np.array_equal(lad2.B[:, outer], ladder.B[:, outer])
    # surfaces reprojected onto the ladder definition
    for k in range(1, cfg.n_z):
        assert np.allclose(lad2.S[k], lad2.B[k] - cfg.z_ladder[k - 1])
    # Jacobian gate green on the smoothed mesh
    rep = quality_report(mesh2, cfg)
    assert float(rep.det_min.min()) > 0.0
    assert rep.n_fail == 0
    # mesh structure unchanged (same counts)
    mesh0 = build_mesh(cfg, plan=plan, terrain=tf, ladder=ladder)
    assert mesh2.n_cells == mesh0.n_cells
    assert mesh2.points.shape == mesh0.points.shape


def test_smooth_mesh_deterministic():
    cfg, plan, tf, ladder, min_t = _synthetic(None)
    lad_a, mesh_a, _ = smooth_mesh(cfg, plan, tf, ladder, min_t)
    lad_b, mesh_b, _ = smooth_mesh(cfg, plan, tf, ladder, min_t)
    assert np.array_equal(lad_a.B, lad_b.B)
    assert np.array_equal(mesh_a.points, mesh_b.points)
