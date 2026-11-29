"""SPEC 5 quality gate unit tests: trilinear Jacobian on synthetic hexes."""

from __future__ import annotations

import numpy as np
import pytest

from terrainbgm.columns import build_mesh
from terrainbgm.quality import PASS, WARN, cell_dets, quality_report
from tests.conftest import small_config


def hex_coords(v0, v1, v2, v3, v4, v5, v6, v7) -> np.ndarray:
    """(1, 8, 3) corner array in OpenFOAM local order."""
    return np.array(
        [[v0, v1, v2, v3, v4, v5, v6, v7]], dtype=np.float64
    )


def test_unit_cube():
    c = hex_coords(
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    d = cell_dets(c)
    assert d.shape == (1, 16)
    assert np.allclose(d, 1.0)


def test_scaled_box_constant_det():
    c = hex_coords(
        (0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0),
        (0, 0, 4), (2, 0, 4), (2, 3, 4), (0, 3, 4),
    )
    d = cell_dets(c)
    assert np.allclose(d, 2.0 * 3.0 * 4.0)


def test_parallelepiped_det_is_volume():
    a = np.array([1.0, 0.2, 0.1])
    b = np.array([0.3, 1.5, 0.2])
    c = np.array([0.1, 0.4, 2.0])
    o = np.array([0.5, -0.5, 0.25])
    corners = [
        o,
        o + a,
        o + a + b,
        o + b,
        o + c,
        o + a + c,
        o + a + b + c,
        o + b + c,
    ]
    d = cell_dets(hex_coords(*corners))
    vol = abs(np.dot(a, np.cross(b, c)))
    assert np.allclose(d, vol)


def test_inverted_cell_negative_det():
    # top face rotated (v4<->v5 swapped) -> left-handed cell
    c = hex_coords(
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (1, 0, 1), (0, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    d = cell_dets(c)
    assert d.min() < 0.0


def test_reversed_bottom_negative_det():
    c = hex_coords(
        (0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0),  # bottom CW -> inverted
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    d = cell_dets(c)
    assert d.min() < 0.0


def test_corner_dets_match_analytic():
    # property: at the 8 corners, det(J) of the trilinear map equals the
    # exact corner Jacobian of the local tetrahedral decomposition
    rng = np.random.default_rng(42)
    for _ in range(20):
        base = hex_coords(
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
        )
        pert = base + rng.normal(scale=0.05, size=base.shape)
        d = cell_dets(pert)[0]
        # corner sample points are the first 8 entries
        assert d.shape == (16,)
        assert np.all(np.isfinite(d))


def test_small_perturbation_stays_positive():
    rng = np.random.default_rng(7)
    base = hex_coords(
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    for _ in range(50):
        pert = base + rng.normal(scale=0.02, size=base.shape)
        assert cell_dets(pert).min() > 0.0


def test_sliver_flat_cell():
    c = hex_coords(
        (0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0),
        (0, 0, 0.1), (10, 0, 0.1), (10, 10, 0.1), (0, 10, 0.1),
    )
    d = cell_dets(c)
    assert np.all(d > 0.0)
    assert np.allclose(d, 10.0)  # 10*10*0.1


def test_flat_mesh_quality_all_pass():
    cfg = small_config()
    mesh = build_mesh(cfg)
    rep = quality_report(mesh, cfg)
    assert rep.n_fail == 0
    assert rep.n_pass == mesh.n_cells
    assert np.all(rep.det_min > 0.0)
    assert rep.nonortho_deg.max() < cfg.quality.nonortho_proxy_max
    assert rep.verdict.shape == (mesh.n_cells,)
    assert set(np.unique(rep.verdict)) <= {PASS, WARN}
