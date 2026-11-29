"""SPEC 8 test 1: lattice conformality + geometric helper property tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from terrainbgm.config import ConfigError, config_from_dict
from terrainbgm.lattice import (
    build_plan_lattice,
    radial_radius,
    ray_angles,
    ray_square_hit,
)
from terrainbgm.polywriter import build_faces
from tests.conftest import CORE_NX, CORE_NY, N_PLAN_CELLS, N_PLAN_POINTS, N_Z, small_config


# ---------------------------------------------------------------------------
# geometric helper property tests (AGENTS.md: every helper gets one)
# ---------------------------------------------------------------------------


def test_ray_square_hit_property():
    center = (3.0, -2.0)
    h = 5.0
    for deg in range(0, 360, 7):
        a = math.radians(deg)
        p = ray_square_hit(a, center, h)
        x, y = p
        # on the square boundary
        assert max(abs(x - center[0]), abs(y - center[1])) == pytest.approx(h, abs=1e-12)
        # on the ray from the center
        u, v = math.cos(a), math.sin(a)
        cross = (x - center[0]) * v - (y - center[1]) * u
        assert abs(cross) < 1e-9
        # forward (t > 0)
        assert (x - center[0]) * u + (y - center[1]) * v > 0
    # exact axis / diagonal cases (on-ray coordinate within float rounding)
    assert ray_square_hit(math.radians(0), center, h) == pytest.approx((center[0] + h, center[1]))
    assert ray_square_hit(math.radians(90), center, h) == pytest.approx((center[0], center[1] + h))
    assert ray_square_hit(math.radians(180), center, h) == pytest.approx((center[0] - h, center[1]))
    assert ray_square_hit(math.radians(270), center, h) == pytest.approx((center[0], center[1] - h))
    assert ray_square_hit(math.radians(45), center, h) == pytest.approx((center[0] + h, center[1] + h))
    # hit-edge coordinate is exact
    p = ray_square_hit(math.radians(90), center, h)
    assert p[1] == center[1] + h
    p = ray_square_hit(math.radians(0), center, h)
    assert p[0] == center[0] + h


def test_ray_angles_property():
    for n_sectors, n_azim in ((24, 3), (24, 4), (36, 3)):
        ang = ray_angles(n_sectors, n_azim)
        n = n_sectors * n_azim
        assert ang.shape == (n,)
        assert ang[0] == pytest.approx(math.pi / 4)
        d = np.diff(ang)
        assert np.allclose(d, 2 * math.pi / n, rtol=0, atol=1e-14)
        # diagonals included at l = n/4, n/2, 3n/4
        for k in (1, 2, 3):
            assert ang[k * n // 4] == pytest.approx(math.pi / 4 + k * math.pi / 2, abs=1e-14)


def test_radial_radius_property():
    for inner, outer, n in ((10.0, 20.0, 1), (10.0, 20.0, 4), (141.4, 250.0, 3)):
        rs = [radial_radius(inner, outer, n, m) for m in range(n + 1)]
        assert rs[0] == inner and rs[-1] == outer  # exact endpoints
        assert all(rs[m + 1] > rs[m] for m in range(n))  # strictly increasing
        if n == 1:
            continue
        # constant geometric ratio between consecutive cells
        sizes = [rs[m + 1] - rs[m] for m in range(n)]
        ratios = [sizes[m + 1] / sizes[m] for m in range(n - 1)]
        assert all(r == pytest.approx(ratios[0], rel=1e-12) for r in ratios)
        assert ratios[0] == pytest.approx((outer / inner) ** (1.0 / n), rel=1e-12)


# ---------------------------------------------------------------------------
# SPEC 8 test 1: lattice conformality
# ---------------------------------------------------------------------------


def test_sector_angles(cfg):
    plan = build_plan_lattice(cfg)
    n = cfg.n_rays
    sector_angle = 2 * math.pi / cfg.n_sectors
    for s in range(cfg.n_sectors):
        a0 = plan.ray_angles[s * cfg.n_azim]
        a1 = plan.ray_angles[(s + 1) * cfg.n_azim % n]
        span = (a1 - a0) % (2 * math.pi)
        assert span == pytest.approx(sector_angle, abs=1e-15)
    assert cfg.sector_angle_deg == pytest.approx(360.0 / cfg.n_sectors)
    assert cfg.sector_angle_deg <= 15.0


def test_ring_growth_bound(cfg):
    plan = build_plan_lattice(cfg)
    for k in range(cfg.n_rings - 1):
        assert cfg.rings[k + 1] / cfg.rings[k] <= 1.25 + 1e-12
    assert plan.ring_radii[1:] == pytest.approx(np.array(cfg.rings))


def test_core_subdivision_conformal(cfg):
    plan = build_plan_lattice(cfg)
    # core edge subdivision == azimuthal cells of the sectors spanning the edge
    assert plan.x_nodes.shape[0] - 1 == cfg.core_nx == cfg.n_azim * (cfg.n_sectors // 4)
    assert plan.y_nodes.shape[0] - 1 == cfg.core_ny == cfg.n_azim * (cfg.n_sectors // 4)


def test_vertex_dedup(mesh, cfg):
    plan = build_plan_lattice(cfg)
    keys = [tuple(p) for p in plan.points2d]
    assert len(set(keys)) == len(keys) == N_PLAN_POINTS
    keys3 = [tuple(p) for p in mesh.points]
    assert len(set(keys3)) == len(keys3) == mesh.n_points
    # point id = level * n_plan + plan_id (level-major)
    assert mesh.n_points == N_PLAN_POINTS * (N_Z + 1)
    for level in range(N_Z + 1):
        assert np.allclose(
            mesh.points[level * N_PLAN_POINTS : (level + 1) * N_PLAN_POINTS, 2],
            mesh.z_interfaces[level],
        )


def test_seam_face_matching(mesh, cfg):
    """Core/annulus seam: face-matched 1:1, verified by face-matching counts."""
    plan = build_plan_lattice(cfg)
    fd = build_faces(mesh.cells)
    region = mesh.cell_region
    ring = mesh.cell_ring
    seam = 0
    for row in fd.internal:
        o, n = int(row[0]), int(row[1])
        ro, rn = int(region[o]), int(region[n])
        if (ro == 0 and rn == 1 and ring[n] == 1) or (rn == 0 and ro == 1 and ring[o] == 1):
            seam += 1
    perimeter_edges = 2 * cfg.core_nx + 2 * cfg.core_ny  # boundary edges of the core grid
    expected = perimeter_edges * cfg.n_z
    assert seam == expected  # 72 * 5 = 360
    # ring-1 inner faces must equal the core perimeter faces 1:1 (same count,
    # and build_faces guarantees each internal face has exactly 2 cells)
    assert fd.n_internal + fd.n_boundary > 0
    assert mesh.n_cells == N_PLAN_CELLS * N_Z


def test_plan_cell_count(cfg):
    plan = build_plan_lattice(cfg)
    assert plan.n_plan_cells == N_PLAN_CELLS
    core = int((plan.cell_region == 0).sum())
    ann = int((plan.cell_region == 1).sum())
    assert core == cfg.core_nx * cfg.core_ny
    assert ann == cfg.n_sectors * cfg.n_azim * sum(cfg.n_radial_k)


# ---------------------------------------------------------------------------
# config validation (SPEC 3 ranges + SPEC 4.3 conformality)
# ---------------------------------------------------------------------------


def test_config_validation_errors():
    base = dict(
        center=[0, 0],
        core_half=10.0,
        n_sectors=24,
        n_azim=3,
        rings=[20.0, 25.0],
        n_radial_k=[1, 1],
        z_ladder=[2.0, 4.4],
        z_top=7.28,
    )
    with pytest.raises(ConfigError):
        config_from_dict({**base, "n_sectors": 10})  # not multiple of 12
    with pytest.raises(ConfigError):
        config_from_dict({**base, "n_sectors": 12})  # sector angle 30 deg > 15 deg
    with pytest.raises(ConfigError):
        config_from_dict({**base, "n_azim": 2})  # core grading bound violated (48 rays)
    with pytest.raises(ConfigError):
        config_from_dict({**base, "core_nx": 5})  # conformality violation
    with pytest.raises(ConfigError):
        config_from_dict({**base, "rings": [20.0, 30.0]})  # ratio 1.5 > 1.25
    with pytest.raises(ConfigError):
        config_from_dict({**base, "rings": [10.0, 20.0]})  # r_1 < sqrt(2)*core_half
    with pytest.raises(ConfigError):
        config_from_dict({**base, "n_radial_k": [1]})  # length mismatch
    with pytest.raises(ConfigError):
        config_from_dict({**base, "z_ladder": [40.0, 44.0]})  # first interface > 30 m
    with pytest.raises(ConfigError):
        config_from_dict({**base, "z_ladder": [2.0, 10.0], "z_top": 20.0})  # z expansion > 1.2
    with pytest.raises(ConfigError):
        config_from_dict({**base, "z_top": 4.0})  # z_top below last interface
    with pytest.raises(ConfigError):
        config_from_dict({**base, "quality": {"det_min": 0.0}})
    with pytest.raises(ConfigError):
        config_from_dict({**base, "quality": {"nonortho_proxy_max": 95.0}})
    with pytest.raises(ConfigError):
        config_from_dict({**base, "terrain": {"mode": "banana"}})  # unknown mode
    with pytest.raises(ConfigError):
        config_from_dict({**base, "terrain": {"mode": "stl"}})  # stl without path
    # stl mode is valid at dict level; the file-existence check happens in
    # load_config (tested in test_terrain.py)
    # derived core_nx/core_ny when omitted
    cfg = config_from_dict(base)
    assert cfg.core_nx == cfg.core_ny == 18
