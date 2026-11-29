"""SPEC 8 test 4: surfaces — sigma ladder monotonicity on a Gaussian hill
and on a step; ladder unit properties."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from terrainbgm.adapt import adapt_monotonicity
from terrainbgm.terrain import local_spacing
from terrainbgm.config import config_from_dict
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.surfaces import (
    base_sigma,
    build_ladder,
    check_monotonicity,
    enforce_monotonicity,
    min_thickness,
    nominal_thicknesses,
)
from terrainbgm.terrain import sample_terrain
from tests.test_terrain import heightfield_triangles, write_ascii_stl


def _cfg(stl: Path, **over) -> dict:
    d = {
        "center": [0.0, 0.0],
        "core_half": 18.0,
        "n_sectors": 24,
        "n_azim": 3,
        "rings": [30.0, 37.5, 46.875],
        "n_radial_k": [2, 2, 1],
        "z_ladder": [8.0, 17.6, 29.12, 42.944],
        "z_top": 150.0,
        "terrain": {"mode": "stl", "stl": str(stl)},
    }
    d.update(over)
    return d


def _stl(tmp_path: Path, name: str, f) -> Path:
    tris = heightfield_triangles(f, -70, 70, -70, 70, 281)
    p = tmp_path / name
    write_ascii_stl(p, tris)
    return p


def _surface_slope(plan, S_row) -> float:
    """max |grad S| via least squares over plan-cell neighborhoods (reuse)."""
    from terrainbgm.terrain import slope_magnitude

    return float(slope_magnitude(plan.points2d, S_row, plan.cells).max())


def test_ladder_monotonicity_gaussian_hill(tmp_path):
    hill = lambda X, Y: 40.0 * np.exp(-((X ** 2 + Y ** 2) / 25.0 ** 2))
    stl = _stl(tmp_path, "hill.stl", hill)
    cfg = config_from_dict(_cfg(stl))
    plan = build_plan_lattice(cfg)
    tf = sample_terrain(stl, plan)
    # base sigma ladder (no adaptation): surfaces get progressively smoother
    spacing = local_spacing(plan.points2d, plan.cells)
    base_ladder = build_ladder(cfg, plan, tf.z_ground, spacing)
    slopes = [_surface_slope(plan, base_ladder.S[k]) for k in range(cfg.n_z)]
    assert all(slopes[k] >= slopes[k + 1] - 1e-9 for k in range(cfg.n_z - 1)), slopes
    # adapted ladder: monotonicity invariant holds
    ladder, min_t, _base, _mult = adapt_monotonicity(cfg, plan, tf)  # must not raise
    ok, viol = check_monotonicity(ladder.B, min_t)
    assert ok
    # S_0 is the exact terrain
    assert np.array_equal(ladder.S[0], tf.z_ground)
    # lid flat
    assert np.all(ladder.B[-1] == cfg.z_top)


def test_ladder_monotonicity_step(tmp_path):
    step = lambda X, Y: np.where(X < 0.0, 0.0, 30.0)
    stl = _stl(tmp_path, "step.stl", step)
    cfg = config_from_dict(_cfg(stl))
    plan = build_plan_lattice(cfg)
    tf = sample_terrain(stl, plan)
    ladder, min_t, _base, _mult = adapt_monotonicity(cfg, plan, tf)
    ok, _ = check_monotonicity(ladder.B, min_t)
    assert ok
    # the step survives at the ground but is smoothed away aloft
    spacing = local_spacing(plan.points2d, plan.cells)
    base_ladder = build_ladder(cfg, plan, tf.z_ground, spacing)
    slopes = [_surface_slope(plan, base_ladder.S[k]) for k in range(cfg.n_z)]
    assert slopes[-2] < slopes[0]


def test_base_sigma_lower_bound(cfg=None):
    from tests.conftest import small_config

    c = small_config()
    spacing = np.array([2.0, 5.0, 10.0])
    sig = base_sigma(c, spacing)
    assert sig.shape == (c.n_z + 1, 3)
    assert np.all(sig[0] == 0.0)  # S_0 exact
    assert np.all(np.isinf(sig[-1]))  # lid
    thick = nominal_thicknesses(c)
    for k in range(1, c.n_z):
        assert np.all(sig[k] >= thick[k - 1] / math.tan(math.radians(45.0)) - 1e-12)
        assert np.all(sig[k] >= 1.5 * c.sigma_growth ** k * spacing - 1e-12)


def test_enforce_monotonicity_synthetic():
    B = np.array([[0.0, 10.0, 0.0], [5.0, 5.0, 5.0], [9.0, 9.0, 9.0], [40.0, 40.0, 40.0]])
    Badj, lifted = enforce_monotonicity(B, 4.0, 40.0)
    ok, _ = check_monotonicity(Badj, 4.0)
    assert ok and lifted > 0
    # lid unsatisfiable -> ValueError
    with pytest.raises(ValueError):
        enforce_monotonicity(B, 40.0, 40.0)


def test_min_thickness_is_twice_smallest_plan_cell():
    from tests.conftest import small_config

    c = small_config()
    plan = build_plan_lattice(c)
    mt = min_thickness(c, plan)
    edges = []
    for cell in plan.cells:
        for a in range(4):
            b = (a + 1) % 4
            edges.append(np.linalg.norm(plan.points2d[cell[a]] - plan.points2d[cell[b]]))
    assert mt == pytest.approx(2.0 * min(edges))
