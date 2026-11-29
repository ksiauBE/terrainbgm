"""Street alignment (option B): dominant-angle derivation from synthetic
street polylines, core rotation in the lattice, and an end-to-end rotated
generation that still passes the quality gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from terrainbgm.config import ConfigError, config_from_dict, load_config
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.polywriter import build_faces
from terrainbgm.streets import (
    StreetsError,
    dominant_street_angle,
    load_street_segments,
    streets_angle_from_file,
)
from tests.conftest import N_PLAN_CELLS, N_PLAN_POINTS, N_Z, small_config


def _synthetic_streets(center, angle_deg: float, n_lines: int = 6, spacing: float = 25.0,
                       length: float = 400.0, cross: bool = True) -> list:
    """Polylines on a grid rotated by angle_deg around center (plus the
    perpendicular set if cross=True)."""
    th = math.radians(angle_deg)
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-math.sin(th), math.cos(th)])
    c = np.array(center, dtype=float)
    lines = []
    for k in range(-n_lines, n_lines + 1):
        off = k * spacing
        lines.append([list(c + off * v - length / 2 * u), list(c + off * v + length / 2 * u)])
    if cross:
        for k in range(-n_lines, n_lines + 1):
            off = k * spacing
            lines.append([list(c + off * u - length / 2 * v), list(c + off * u + length / 2 * v)])
    return lines


def test_dominant_angle_from_synthetic_polylines():
    for ang in (0.0, 17.0, 30.0, 63.5):
        segs_src = _synthetic_streets((100.0, -50.0), ang)
        segs = []
        for line in segs_src:
            for a, b in zip(line[:-1], line[1:]):
                segs.append((tuple(a), tuple(b)))
        got = dominant_street_angle(segs)
        d = (got - ang + 45.0) % 90.0 - 45.0
        assert abs(d) < 1.0, f"angle {ang}: got {got}"


def test_streets_file_formats(tmp_path):
    lines = _synthetic_streets((0.0, 0.0), 30.0)
    # plain JSON list of polylines
    p1 = tmp_path / "streets.json"
    p1.write_text(json.dumps(lines))
    assert abs(streets_angle_from_file(p1) - 30.0) < 1.0
    # GeoJSON FeatureCollection
    feats = [
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": line}}
        for line in lines
    ]
    p2 = tmp_path / "streets.geojson"
    p2.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    assert abs(streets_angle_from_file(p2) - 30.0) < 1.0
    assert len(load_street_segments(p2)) > 0
    with pytest.raises(StreetsError):
        load_street_segments(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    with pytest.raises(StreetsError):
        streets_angle_from_file(bad)


def test_config_derives_angle_from_streets_file(tmp_path):
    lines = _synthetic_streets((0.0, 0.0), 30.0)
    sf = tmp_path / "streets.geojson"
    sf.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": ln}}
        for ln in lines]}))
    base = {k: (list(v) if isinstance(v, list) else v) for k, v in small_config().__dict__.items()}
    # rebuild a raw dict from SMALL_DICT
    from tests.conftest import SMALL_DICT

    d = {k: (list(v) if isinstance(v, list) else v) for k, v in SMALL_DICT.items()}
    d["streets_file"] = str(sf)
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    cfg = load_config(cfgp)
    assert abs(cfg.core_angle_deg - 30.0) < 1.0
    assert cfg.streets_file == str(sf)
    # explicit angle overrides the file
    d["core_angle_deg"] = 12.0
    cfgp.write_text(yaml.safe_dump(d))
    assert load_config(cfgp).core_angle_deg == 12.0
    # config_from_dict normalizes mod 90
    assert config_from_dict({**d, "core_angle_deg": 95.0}).core_angle_deg == 5.0
    with pytest.raises(ConfigError):
        d2 = {k: (list(v) if isinstance(v, list) else v) for k, v in SMALL_DICT.items()}
        d2["streets_file"] = str(tmp_path / "nope.json")
        cfgp.write_text(yaml.safe_dump(d2))
        load_config(cfgp)


@pytest.mark.parametrize("ang", [0.0, 30.0, 37.5, 89.0])
def test_rotated_core_conformal(ang):
    cfg = small_config(core_angle_deg=ang)
    plan = build_plan_lattice(cfg)
    # same counts as unrotated (rotation must not change topology)
    assert plan.n_plan_points == N_PLAN_POINTS
    assert plan.n_plan_cells == N_PLAN_CELLS
    # vertex dedup by exact key
    keys = [tuple(p) for p in plan.points2d]
    assert len(set(keys)) == len(keys)
    # core cell edges run along the rotated frame (mod 90 deg)
    core = np.where(plan.cell_region == 0)[0]
    e = plan.points2d[plan.cells[core][:, 1]] - plan.points2d[plan.cells[core][:, 0]]
    dirs = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90.0
    assert np.all(np.abs(((dirs - ang + 45.0) % 90.0) - 45.0) < 1e-6)
    # seam face matching 1:1
    from terrainbgm.columns import build_mesh

    mesh = build_mesh(cfg, plan=plan)
    fd = build_faces(mesh.cells)
    seam = 0
    for row in fd.internal:
        o, n = int(row[0]), int(row[1])
        ro, rn = int(mesh.cell_region[o]), int(mesh.cell_region[n])
        if (ro == 0 and rn == 1 and mesh.cell_ring[n] == 1) or (
            rn == 0 and ro == 1 and mesh.cell_ring[o] == 1
        ):
            seam += 1
    assert seam == (2 * cfg.core_nx + 2 * cfg.core_ny) * N_Z


def test_rotated_end_to_end_passes_gate(tmp_path):
    from terrainbgm.adapt import solve_adaptive
    from terrainbgm.columns import build_mesh
    from terrainbgm.quality import quality_report
    from terrainbgm.terrain import sample_terrain
    from tests.test_acceptance import _base_config, _stl, tanh_scarp

    stl = _stl(Path(tmp_path), "c30.stl", tanh_scarp(30.0, H=40.0))
    d = _base_config(stl, z_top=40.0 + 42.944 + 30.0, core_half=18.0)
    d["core_angle_deg"] = 37.0
    d["mesh"] = {"plan_smooth": 3, "normal_blend": 0.5}
    cfg = config_from_dict(d)
    plan = build_plan_lattice(cfg)
    tf = sample_terrain(stl, plan)
    ladder, mesh, rep = solve_adaptive(cfg, plan, tf)
    qr = quality_report(mesh, cfg)
    assert qr.n_fail == 0 and float(qr.det_min.min()) > 0
    # ground still exactly on terrain
    n_plan = plan.n_plan_points
    assert np.allclose(mesh.points[:n_plan, 2], tf.z_ground)


# ---------------------------------------------------------------------------
# street-seeded quad strips: smooth_plan_to_streets
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402

from terrainbgm.smooth import smooth_plan_to_streets  # noqa: E402
from terrainbgm.streets import project_onto_streets, street_segments_array  # noqa: E402
from terrainbgm.lattice import movable_nodes, outer_boundary_nodes  # noqa: E402


def _street_file(tmp_path, lines) -> Path:
    import json as _json

    p = tmp_path / "streets.geojson"
    p.write_text(_json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"highway": "residential"},
         "geometry": {"type": "LineString", "coordinates": ln}} for ln in lines]}))
    return p


def test_project_onto_streets_exact():
    p1 = np.array([[0.0, 0.0], [10.0, 0.0]])
    p2 = np.array([[10.0, 0.0], [10.0, 8.0]])
    xy = np.array([[5.0, 3.0], [5.0, -1.0], [50.0, 50.0]])
    snapped, fixed = project_onto_streets(xy, p1, p2, capture=5.0)
    assert fixed.tolist() == [True, True, False]
    assert np.allclose(snapped[0], [5.0, 0.0])  # onto first segment
    assert np.allclose(snapped[1], [5.0, 0.0])  # nearer to segment 1 than the corner
    assert np.allclose(snapped[2], xy[2])  # too far: untouched


def test_street_seeded_strips(tmp_path):
    # two parallel streets along the (rotated) core x direction
    ang = 30.0
    th = math.radians(ang)
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-math.sin(th), math.cos(th)])
    lines = []
    for off in (-8.0, 8.0):
        c = off * v
        lines.append([list(c - 40 * u), list(c + 40 * u)])
    sf = _street_file(tmp_path, lines)
    p1, p2 = street_segments_array(sf)

    cfg = small_config(core_angle_deg=ang)
    plan = build_plan_lattice(cfg)

    def seg_dist(pts):
        out = np.full(len(pts), np.inf)
        for a, b in zip(p1, p2):
            ab = b - a
            L2 = float(ab @ ab)
            t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0)
            proj = a + t[:, None] * ab
            out = np.minimum(out, np.linalg.norm(pts - proj, axis=1))
        return out

    mov = movable_nodes(plan)
    d0 = seg_dist(plan.points2d[mov])
    snapped_plan = smooth_plan_to_streets(plan, p1, p2, capture=6.0, iterations=8, omega=0.7)
    # topology and outer boundary unchanged
    assert np.array_equal(snapped_plan.cells, plan.cells)
    outer = outer_boundary_nodes(plan)
    assert np.array_equal(snapped_plan.points2d[outer], plan.points2d[outer])
    # nodes near streets got pulled onto them (strips seeded on streets)
    d1 = seg_dist(snapped_plan.points2d[mov])
    near = d0 < 6.0
    assert near.any()
    assert d1[near].mean() < d0[near].mean()
    assert d1[near].min() < 0.2  # some nodes essentially on the street
    # no folded cells, deterministic
    from terrainbgm.smooth import _cells_positive

    assert _cells_positive(snapped_plan.points2d, snapped_plan.cells)
    again = smooth_plan_to_streets(plan, p1, p2, capture=6.0, iterations=8, omega=0.7)
    assert np.array_equal(snapped_plan.points2d, again.points2d)


def test_street_snap_requires_streets_file():
    from terrainbgm.config import config_from_dict as cfd
    from tests.conftest import SMALL_DICT

    d = {k: (list(v) if isinstance(v, list) else v) for k, v in SMALL_DICT.items()}
    d["mesh"] = {"street_snap": 10.0}
    with pytest.raises(ConfigError):
        cfd(d)
    d["streets_file"] = "x.geojson"  # parse-level ok (load_config checks existence)
    assert cfd(d).mesh.street_snap == 10.0


def test_street_snap_end_to_end(tmp_path):
    from terrainbgm.adapt import solve_adaptive
    from terrainbgm.config import config_from_dict
    from terrainbgm.quality import quality_report
    from terrainbgm.terrain import sample_terrain
    from tests.test_acceptance import _base_config, _stl, tanh_scarp

    # synthetic street along +x through the domain
    sf = _street_file(tmp_path, [[[-70.0, 0.0], [70.0, 0.0]]])
    stl = _stl(Path(tmp_path), "c30b.stl", tanh_scarp(30.0, H=40.0))
    d = _base_config(stl, z_top=40.0 + 42.944 + 30.0, core_half=18.0)
    d["streets_file"] = str(sf)
    d["mesh"] = {"street_snap": 6.0, "plan_smooth": 4}
    d["quality"] = {"nonortho_proxy_max": 80.0, "det_ratio_max": 30.0}  # snap distorts a few cells by design
    cfg = config_from_dict(d)
    plan = build_plan_lattice(cfg)
    p1, p2 = street_segments_array(cfg.streets_file)
    plan = smooth_plan_to_streets(plan, p1, p2, cfg.mesh.street_snap, 4, 0.7)
    tf = sample_terrain(stl, plan)
    ladder, mesh, rep = solve_adaptive(cfg, plan, tf)
    qr = quality_report(mesh, cfg)
    assert qr.n_fail == 0 and float(qr.det_min.min()) > 0
    # nodes near the y=0 street inside the core got pulled onto it
    assert (np.abs(plan.points2d[:, 1]) < 0.2).any()
