"""SPEC 8 test 5: terrain sampler — ray-cast correctness on synthetic STLs
(flat plane, affine tilt, Gaussian hill, step), low-pass strength vs ring
spacing, height-field assertion rejecting an overhang STL, parser parity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from terrainbgm.config import ConfigError, config_from_dict, load_config
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.terrain import (
    TerrainError,
    _load_stl_numpy,
    assert_height_field,
    load_stl_triangles,
    local_spacing,
    lowpass_heights,
    ray_cast_all,
    sample_terrain,
)
from tests.conftest import small_config


# ---------------------------------------------------------------------------
# synthetic STL helpers
# ---------------------------------------------------------------------------


def heightfield_triangles(f, x0, x1, y0, y1, n):
    """Triangulate z = f(x, y) on an n x n grid over [x0,x1] x [y0,y1]."""
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = f(X, Y)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            p00 = (X[i, j], Y[i, j], Z[i, j])
            p10 = (X[i + 1, j], Y[i + 1, j], Z[i + 1, j])
            p01 = (X[i, j + 1], Y[i, j + 1], Z[i, j + 1])
            p11 = (X[i + 1, j + 1], Y[i + 1, j + 1], Z[i + 1, j + 1])
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))
    return np.array(tris, dtype=np.float64)


def write_ascii_stl(path: Path, tris: np.ndarray) -> None:
    with path.open("w") as fh:
        fh.write("solid test\n")
        for t in tris:
            fh.write(" facet normal 0 0 1\n  outer loop\n")
            for v in t:
                fh.write(f"   vertex {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
            fh.write("  endloop\n endfacet\n")
        fh.write("endsolid test\n")


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    n = len(tris)
    with path.open("wb") as fh:
        fh.write(b"\0" * 80)
        fh.write(np.uint32(n).tobytes())
        for t in tris:
            rec = np.zeros(1, dtype=[("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
            rec["vertices"][0] = t.astype(np.float32)
            fh.write(rec.tobytes())


@pytest.fixture(scope="module")
def stl_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("stl")


def make_surface(stl_dir, name, f, x0=-40.0, x1=40.0, y0=-40.0, y1=40.0, n=161) -> Path:
    tris = heightfield_triangles(f, x0, x1, y0, y1, n)
    p = stl_dir / name
    write_ascii_stl(p, tris)
    return p


# ---------------------------------------------------------------------------
# ray-cast correctness (SPEC 8.5: flat plane, affine tilt, Gaussian hill, step)
# ---------------------------------------------------------------------------


def test_ray_cast_flat_plane(stl_dir):
    p = make_surface(stl_dir, "flat.stl", lambda X, Y: 5.0 * np.ones_like(X))
    tri = load_stl_triangles(p)
    xy = np.array([[0.0, 0.0], [10.3, -7.7], [-33.1, 22.2], [39.5, 39.5]])
    hits = ray_cast_all(tri, xy)
    z = assert_height_field(hits, xy)
    assert np.allclose(z, 5.0, atol=1e-9)


def test_ray_cast_affine_tilt(stl_dir):
    f = lambda X, Y: 0.3 * X - 0.2 * Y + 7.0
    p = make_surface(stl_dir, "tilt.stl", f)
    tri = load_stl_triangles(p)
    rng = np.random.default_rng(3)
    xy = rng.uniform(-38, 38, size=(50, 2))
    z = assert_height_field(ray_cast_all(tri, xy), xy)
    assert np.allclose(z, f(xy[:, 0], xy[:, 1]), atol=1e-9)


def test_ray_cast_gaussian_hill(stl_dir):
    f = lambda X, Y: 20.0 * np.exp(-((X ** 2 + Y ** 2) / 50.0 ** 2))
    p = make_surface(stl_dir, "hill.stl", f, n=321)  # 0.25 m grid
    tri = load_stl_triangles(p)
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, -25.0], [30.0, 30.0]])
    z = assert_height_field(ray_cast_all(tri, xy), xy)
    # piecewise-linear surface vs analytic hill: O(h^2 * curvature) error
    assert np.allclose(z, f(xy[:, 0], xy[:, 1]), atol=0.02)


def test_ray_cast_step(stl_dir):
    f = lambda X, Y: np.where(X < 0.0, 0.0, 8.0)
    p = make_surface(stl_dir, "step.stl", f, n=321)
    tri = load_stl_triangles(p)
    xy = np.array([[-10.0, 3.0], [10.0, -4.0], [-0.4, 0.0], [0.4, 5.0]])
    z = assert_height_field(ray_cast_all(tri, xy), xy)
    assert np.allclose(z, [0.0, 8.0, 0.0, 8.0], atol=1e-9)


def test_trimesh_vs_numpy_caster_parity(stl_dir):
    """Bundled numpy caster must agree with trimesh's intersector (rtree)."""
    trimesh = pytest.importorskip("trimesh")
    p = make_surface(stl_dir, "hill2.stl", lambda X, Y: 20.0 * np.exp(-((X ** 2 + Y ** 2) / 50.0 ** 2)))
    tri = load_stl_triangles(p)
    m = trimesh.load(str(p), force="mesh", process=False)
    rng = np.random.default_rng(5)
    xy = rng.uniform(-35, 35, size=(100, 2))
    hits_np = ray_cast_all(tri, xy)
    oz = float(m.vertices[:, 2].max()) + 1.0
    loc, ridx, _ = m.ray.intersects_location(
        np.column_stack([xy, np.full(100, oz)]), np.tile([0.0, 0.0, -1.0], (100, 1)), multiple_hits=True
    )
    zt = {}
    for zz, r in zip(loc[:, 2], ridx):
        zt.setdefault(int(r), []).append(zz)
    for i in range(100):
        assert hits_np[i].size >= 1
        assert abs(np.mean(zt[i]) - hits_np[i][0]) < 1e-9


def test_parser_parity_ascii_binary(stl_dir, tmp_path):
    tris = heightfield_triangles(lambda X, Y: 2.0 + 0.1 * X, -5, 5, -5, 5, 21)
    pa = stl_dir / "a.stl"
    pb = tmp_path / "b.stl"
    write_ascii_stl(pa, tris)
    write_binary_stl(pb, tris)
    ta = _load_stl_numpy(pa)
    tb = _load_stl_numpy(pb)
    assert np.allclose(ta, tris, atol=1e-6)
    assert np.allclose(tb, tris, atol=1e-6)
    trimesh = pytest.importorskip("trimesh")
    tm = trimesh.load(str(pa), force="mesh", process=False)
    assert np.allclose(np.sort(np.asarray(tm.triangles).reshape(-1, 9)), np.sort(tris.reshape(-1, 9)), atol=1e-6)


# ---------------------------------------------------------------------------
# height-field assertion (SPEC 4.2): overhang and uncovered nodes are hard errors
# ---------------------------------------------------------------------------


def test_overhang_stl_rejected(stl_dir):
    # mushroom: lower plane z=0 over [0,10]^2 plus upper plane z=5 over [3,7]^2
    tris = list(heightfield_triangles(lambda X, Y: np.zeros_like(X), 0, 10, 0, 10, 21))
    tris += list(heightfield_triangles(lambda X, Y: 5.0 * np.ones_like(X), 3, 7, 3, 7, 9))
    p = stl_dir / "overhang.stl"
    write_ascii_stl(p, np.array(tris))
    tri = load_stl_triangles(p)
    xy = np.array([[5.0, 5.0], [1.0, 1.0]])  # inside and outside the mushroom cap
    hits = ray_cast_all(tri, xy)
    with pytest.raises(TerrainError, match="overhang|multi-valued"):
        assert_height_field(hits, xy)


def test_uncovered_node_rejected(stl_dir):
    p = make_surface(stl_dir, "small.stl", lambda X, Y: np.zeros_like(X), 0, 10, 0, 10, 11)
    tri = load_stl_triangles(p)
    xy = np.array([[50.0, 50.0]])
    hits = ray_cast_all(tri, xy)
    with pytest.raises(TerrainError, match="misses the STL"):
        assert_height_field(hits, xy)


def test_sample_terrain_rejects_overhang(stl_dir):
    tris = list(heightfield_triangles(lambda X, Y: np.zeros_like(X), -40, 40, -40, 40, 21))
    tris += list(heightfield_triangles(lambda X, Y: 5.0 * np.ones_like(X), -5, 5, -5, 5, 9))
    p = stl_dir / "overhang2.stl"
    write_ascii_stl(p, np.array(tris))
    cfg = small_config()
    plan = build_plan_lattice(cfg)
    with pytest.raises(TerrainError):
        sample_terrain(p, plan)


# ---------------------------------------------------------------------------
# low-pass strength vs ring spacing (SPEC 8.5)
# ---------------------------------------------------------------------------


def test_lowpass_attenuation_grows_with_spacing():
    """Same physical wavelength, coarser node spacing -> stronger attenuation
    (sigma = 0.5 x local spacing, so far rings are decimated more)."""
    lam = 40.0  # > 2 * max spacing (Nyquist ok for both grids)
    amps = {}
    for s in (1.0, 10.0):
        n = 81
        xs = np.arange(n) * s
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        z = np.sin(2 * np.pi * X / lam) + 3.0
        xy = np.column_stack([X.ravel(), Y.ravel()])
        zs = lowpass_heights(xy, z.ravel(), sigma_factor=0.5)
        interior = zs.reshape(n, n)[10:-10, 10:-10]
        amps[s] = float(interior.max() - interior.min())
    assert amps[10.0] < amps[1.0]  # coarser ring attenuates the same wave more
    # analytic Gaussian attenuation exp(-2 pi^2 sigma^2 / lam^2), sigma = 0.5 s
    for s in (1.0, 10.0):
        theory = 2.0 * math.exp(-2 * math.pi**2 * (0.5 * s) ** 2 / lam**2)
        assert amps[s] == pytest.approx(theory, rel=0.25)


def test_lowpass_preserves_mean_and_flattens_peak(stl_dir):
    f = lambda X, Y: 20.0 * np.exp(-((X ** 2 + Y ** 2) / 10.0 ** 2))
    p = make_surface(stl_dir, "hill3.stl", f, n=161)
    cfg = small_config()
    plan = build_plan_lattice(cfg)
    tf = sample_terrain(p, plan)
    assert tf.z_ground.shape == (plan.n_plan_points,)
    assert tf.slope.shape == (plan.n_plan_points,)
    # low-passed peak is below the raw peak, mean roughly preserved
    assert tf.z_ground.max() < tf.z_raw.max()
    assert abs(tf.z_ground.mean() - tf.z_raw.mean()) < 0.5
    # far from the narrow hill the surface is flat at 0
    r = np.hypot(plan.points2d[:, 0], plan.points2d[:, 1])
    far = r > 31.0  # outer ring
    assert np.allclose(tf.z_ground[far], 0.0, atol=0.01)
    # slope is largest near the hill flanks, ~zero on the flat far field
    assert tf.slope[far].max() < 0.01
    assert tf.slope.max() > 0.5


# ---------------------------------------------------------------------------
# config: stl mode + path resolution (load_config)
# ---------------------------------------------------------------------------


def test_stl_config_path_resolution(stl_dir, tmp_path):
    p = make_surface(stl_dir, "cfg.stl", lambda X, Y: np.zeros_like(X))
    d = {"center": [0, 0], "core_half": 10.0, "n_sectors": 24, "n_azim": 3,
         "rings": [20.0, 25.0], "n_radial_k": [1, 1], "z_ladder": [2.0, 4.4], "z_top": 7.28,
         "terrain": {"mode": "stl", "stl": "cfg.stl"}}
    cfgp = stl_dir / "config.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    cfg = load_config(cfgp)
    assert cfg.terrain.mode == "stl"
    assert Path(cfg.terrain.stl).is_absolute() and Path(cfg.terrain.stl).exists()
    # missing STL -> ConfigError at load time
    d["terrain"]["stl"] = "nope.stl"
    cfgp.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match="STL not found"):
        load_config(cfgp)
