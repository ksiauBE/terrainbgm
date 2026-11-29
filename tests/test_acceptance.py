"""SPEC 8 acceptance tests (M3): 8 CLIFF-60, 9 VALLEY, 10 OVERHANG-CLIFF,
plus the M2 CLIFF-lite (30 deg).  Synthetic tanh scarps: max slope = tan(deg),
a C^1 "scarp" of the stated angle crossing the domain."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from terrainbgm import cli
from terrainbgm.adapt import solve_adaptive
from terrainbgm.columns import build_mesh
from terrainbgm.config import config_from_dict
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.polywriter import load_polymesh
from terrainbgm.quality import quality_report
from terrainbgm.terrain import sample_terrain
from tests.test_terrain import heightfield_triangles, write_ascii_stl

# documented relaxation margin for OVERHANG-CLIFF (SPEC 8.10): >70 deg local
# steps may degrade cells in a band; non-ortho threshold relaxed 65 -> 85 deg.
OVERHANG_NONORTHO_MAX = 85.0


def _base_config(stl_path: Path, z_top: float, core_half: float = 9.0, **over) -> dict:
    d = {
        "center": [0.0, 0.0],
        "core_half": core_half,     # 18x18 core cells over 2*core_half
        "n_sectors": 24,
        "n_azim": 3,                # core_nx = core_ny = 18
        "rings": [30.0, 37.5, 46.875],
        "n_radial_k": [2, 2, 1],    # outer radial cell 9.375 m >= 8 m
        "z_ladder": [8.0, 17.6, 29.12, 42.944],  # thicknesses 8, 9.6, 11.52, 13.824
        "z_top": z_top,
        "terrain": {"mode": "stl", "stl": str(stl_path)},
    }
    d.update(over)
    return d


def tanh_scarp(deg: float, H: float = 60.0, x0: float = 0.0):
    s = math.tan(math.radians(deg))
    w = H / (2.0 * s)  # max slope of H/2*(1+tanh(x/w)) is H/(2w) = tan(deg)
    return lambda X, Y: 0.5 * H * (1.0 + np.tanh((X - x0) / w))


def _stl(tmp_path: Path, name: str, f) -> Path:
    tris = heightfield_triangles(f, -70, 70, -70, 70, 281)
    p = tmp_path / name
    write_ascii_stl(p, tris)
    return p


def _run(cfg_dict):
    cfg = config_from_dict(cfg_dict)
    plan = build_plan_lattice(cfg)
    tf = sample_terrain(cfg.terrain.stl, plan)
    ladder, mesh, rep = solve_adaptive(cfg, plan, tf)  # raises AdaptError on failure
    qr = quality_report(mesh, cfg)
    return cfg, plan, tf, ladder, mesh, rep, qr


# ---------------------------------------------------------------------------
# M2: CLIFF-lite 30 deg (sharp ramp)
# ---------------------------------------------------------------------------


def _cliff_lite_config(stl_path: Path) -> dict:
    return {
        "center": [0.0, 0.0],
        "core_half": 20.0,
        "n_sectors": 24,
        "n_azim": 3,
        "rings": [30.0, 37.5, 46.875],
        "n_radial_k": [2, 2, 2],
        "z_ladder": [4.0, 8.8, 14.56, 21.46],
        "z_top": 70.0,
        "terrain": {"mode": "stl", "stl": str(stl_path)},
    }


@pytest.fixture(scope="module")
def cliff_lite_stl(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("clifflite")
    slope = math.tan(math.radians(30))
    f = lambda X, Y: slope * np.maximum(X + 10.0, 0.0)
    return _stl(d, "cliff30.stl", f)


def test_cliff_lite_quality_gate(cliff_lite_stl):
    cfg = config_from_dict(_cliff_lite_config(cliff_lite_stl))
    plan = build_plan_lattice(cfg)
    mesh = build_mesh(cfg, plan=plan)  # M2 straight-z path
    n_plan_cells = cfg.core_nx * cfg.core_ny + cfg.n_sectors * cfg.n_azim * sum(cfg.n_radial_k)
    assert mesh.n_cells == n_plan_cells * cfg.n_z
    rep = quality_report(mesh, cfg)
    assert rep.n_fail == 0, rep.summary()
    assert np.all(rep.det_min > 0.0)
    assert rep.nonortho_deg.max() < cfg.quality.nonortho_proxy_max
    zb0 = mesh.cell_zblock == 0
    n_plan = mesh.z_interfaces.shape[1]
    bottom_ids = mesh.cells[zb0][:, :4] % n_plan
    ground_z = mesh.points[mesh.cells[zb0][:, :4], 2]
    assert np.allclose(ground_z, mesh.z_interfaces[0][bottom_ids])


def test_cliff_lite_cli_gen(tmp_path, cliff_lite_stl):
    d = _cliff_lite_config(cliff_lite_stl)
    cfgp = tmp_path / "cliff.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    out = tmp_path / "case" / "constant" / "polyMesh"
    rc = cli.main(["gen", str(cfgp), "-o", str(out)])
    assert rc == 0
    pm = load_polymesh(out)
    assert pm["points"].shape[0] > 0
    assert (tmp_path / "case" / "system" / "controlDict").exists()
    assert cli.main(["check", str(cfgp)]) == 0


# ---------------------------------------------------------------------------
# SPEC 8 test 8: CLIFF-60
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cliff60_stl(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cliff60")
    return _stl(d, "cliff60.stl", tanh_scarp(60.0))


def test_cliff_60(cliff60_stl):
    H = 60.0
    d = _base_config(cliff60_stl, z_top=H + 42.944 + 30.0, core_half=18.0)
    cfg, plan, tf, ladder, mesh, rep, qr = _run(d)
    # zero negative-volume cells, non-ortho proxy max < 65 deg, no adapt failure
    assert qr.n_fail == 0, qr.summary()
    assert np.all(qr.det_min > 0.0)
    assert qr.nonortho_deg.max() < 65.0
    # cell count within 20% of the analytic estimate (product of subdivisions)
    n_plan_cells = cfg.core_nx * cfg.core_ny + cfg.n_sectors * cfg.n_azim * sum(cfg.n_radial_k)
    analytic = n_plan_cells * cfg.n_z
    assert abs(mesh.n_cells - analytic) <= 0.2 * analytic
    assert mesh.n_cells == analytic
    # 2 m core cells: mean core plan edge == 2*core_half/core_nx == 2 m
    core_cells = np.where(plan.cell_region == 0)[0]
    pc = plan.cells[core_cells]
    edges = np.concatenate([
        np.linalg.norm(plan.points2d[pc[:, 1]] - plan.points2d[pc[:, 0]], axis=1),
        np.linalg.norm(plan.points2d[pc[:, 2]] - plan.points2d[pc[:, 1]], axis=1),
    ])
    assert edges.mean() == pytest.approx(2.0, rel=0.05)
    assert edges.min() <= 2.0 + 1e-9


# ---------------------------------------------------------------------------
# SPEC 8 test 9: VALLEY (Gaussian bowl + ridge at inlet sector)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def valley_stl(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("valley")

    def f(X, Y):
        bowl = -25.0 * np.exp(-((X ** 2 + Y ** 2) / 30.0 ** 2))
        ridge = 15.0 * np.exp(-((Y / 5.0) ** 2) - (((X - 25.0) / 10.0) ** 2))  # ridge at inlet (+x) sector
        return bowl + ridge

    return _stl(d, "valley.stl", f)


def test_valley(valley_stl):
    z_max = 15.0
    d = _base_config(valley_stl, z_top=z_max + 42.944 + 25.0)  # lid cell >= 20 m
    cfg, plan, tf, ladder, mesh, rep, qr = _run(d)
    assert qr.n_fail == 0, qr.summary()
    assert np.all(qr.det_min > 0.0)
    assert qr.nonortho_deg.max() < 65.0
    # far-ring cells >= 8 m (outer radial cell = (46.875-37.5)/1 = 9.375 m)
    outer = mesh.cell_ring == cfg.n_rings
    pts = mesh.points[mesh.cells[outer]]
    radial_edges = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
    assert radial_edges.min() >= 8.0
    # core cells <= 2 m
    core_cells = np.where(plan.cell_region == 0)[0]
    pc = plan.cells[core_cells]
    edges = np.concatenate([
        np.linalg.norm(plan.points2d[pc[:, a]] - plan.points2d[pc[:, (a + 1) % 4]], axis=1)
        for a in range(4)
    ])
    assert edges.max() <= 2.0 + 1e-9
    # z cell at the lid >= 20 m
    lid_cells = mesh.cell_zblock == cfg.n_z - 1
    thick = mesh.points[mesh.cells[lid_cells][:, 4:], 2] - mesh.points[mesh.cells[lid_cells][:, :4], 2]
    assert thick.min() >= 20.0


# ---------------------------------------------------------------------------
# SPEC 8 test 10: OVERHANG-CLIFF (>70 deg local, overhang-free near-vertical)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def overhang_stl(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("overhang")
    return _stl(d, "overhang.stl", tanh_scarp(78.0, H=40.0, x0=-5.0))  # max slope 78 deg > 70


def test_overhang_cliff_no_raise(overhang_stl):
    H = 40.0
    d = _base_config(
        overhang_stl,
        z_top=H + 42.944 + 30.0,
        quality={"nonortho_proxy_max": OVERHANG_NONORTHO_MAX},  # documented margin
    )
    cfg, plan, tf, ladder, mesh, rep, qr = _run(d)  # must not raise
    assert np.all(qr.det_min > 0.0)  # still zero negative-volume cells
    assert qr.nonortho_deg.max() < OVERHANG_NONORTHO_MAX
    assert qr.n_fail == 0
