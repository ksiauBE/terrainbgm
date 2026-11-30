"""Property tests for strips.py (2-D street-seeded quad core mesher)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from terrainbgm.strips import (
    clip_segment_square,
    mesh_core_strips,
    street_strips,
    FrontMesh,
    _edge_components,
)
from terrainbgm.streets import simplify_extreme_points


def _quads_positive(pts, quads) -> bool:
    q = pts[quads]
    return bool(np.all(
        (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 0, 1])
        - (q[:, 3, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]) > 0
    ))


def test_clip_segment_square():
    a = np.array([-20.0, 0.0])
    b = np.array([20.0, 0.0])
    c = clip_segment_square(a, b, 10.0)
    assert c is not None
    assert np.allclose(c[0], [-10.0, 0.0]) and np.allclose(c[1], [10.0, 0.0])
    assert clip_segment_square(np.array([20.0, 20.0]), np.array([30.0, 30.0]), 10.0) is None
    # fully inside
    c = clip_segment_square(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 10.0)
    assert np.allclose(c[0], [-1.0, 0.0])


def test_simplify_extreme_points():
    polys = [[[0, 0], [1, 1], [2, 0], [5, 5]], [[0, 0], [3, 4]]]
    segs = simplify_extreme_points(polys)
    assert segs == [((0.0, 0.0), (5.0, 5.0)), ((0.0, 0.0), (3.0, 4.0))]


def test_strips_on_streets():
    # square core 40x40, one street along x through the middle
    segs = [(np.array([-30.0, 0.0]), np.array([30.0, 0.0]))]
    mesh, clipped = street_strips(segs, (0.0, 0.0), 20.0, 0.0, cell=5.0, strip_width=6.0)
    assert len(clipped) == 1
    assert len(mesh.quads) > 0
    # strip quads straddle the street (y in +/-3)
    q = np.asarray(mesh.points)[np.asarray(mesh.quads)]
    assert q[:, :, 1].min() < 0 < q[:, :, 1].max()
    # front edges exist on both sides of the street
    assert len(mesh.front) >= 2


def test_mesh_core_strips_synthetic():
    segs = [
        (np.array([-30.0, -5.0]), np.array([30.0, -5.0])),
        (np.array([-30.0, 8.0]), np.array([30.0, 8.0])),
        (np.array([-5.0, -30.0]), np.array([-5.0, 30.0])),
    ]
    pts, quads = mesh_core_strips((0.0, 0.0), 20.0, 30.0, 6, segs, cell=5.0, strip_width=6.0)
    assert len(quads) > 0
    assert _quads_positive(pts, quads)
    # determinism
    pts2, quads2 = mesh_core_strips((0.0, 0.0), 20.0, 30.0, 6, segs, cell=5.0, strip_width=6.0)
    assert np.array_equal(pts, pts2) and np.array_equal(quads, quads2)
    # boundary nodes lie on the rotated square (core frame coords at +/-20)
    th = math.radians(30.0)
    cu, su = math.cos(th), math.sin(th)
    core = pts @ np.array([[cu, -su], [su, cu]])
    # some nodes on each square edge
    for val in (-20.0, 20.0):
        assert np.any(np.abs(core[:, 0] - val) < 1e-6) or np.any(np.abs(core[:, 1] - val) < 1e-6)
    # strips: quads straddle the street at y=-5 in world (strip half-width 3)
    q = pts[quads]
    straddle = (q[:, :, 1].min(axis=1) < -5.0) & (q[:, :, 1].max(axis=1) > -5.0)
    assert straddle.any()
    # fully edge-connected mesh
    assert _edge_components(quads).max() == 0


def test_mesh_core_strips_real_data(tmp_path):
    from terrainbgm.streets import load_street_polylines, clip_segments_disc

    polys = load_street_polylines("examples/streets_charleroi_simple.geojson")
    segs_all = [(np.array(a), np.array(b)) for a, b in simplify_extreme_points(polys)]
    # subset inside a 100 m radius disc around the mesh center (keeps the
    # test fast while exercising the real street geometry)
    center = np.array([-28.14535, 119.6424])
    segs = clip_segments_disc(segs_all, center, 250.0)[:200]
    assert len(segs) > 20
    pts, quads = mesh_core_strips(
        (center[0], center[1]), 80.0, 57.14, 10, segs, cell=8.0, strip_width=8.0
    )
    assert len(quads) > 100
    assert _quads_positive(pts, quads)
    q = pts[quads]
    # proper quad area via diagonals
    area = 0.5 * np.abs(
        (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 1, 1])
        - (q[:, 2, 1] - q[:, 0, 1]) * (q[:, 3, 0] - q[:, 1, 0])
    )
    assert area.min() > 1.0
    # fully edge-connected single component
    assert _edge_components(quads).max() == 0
    # no overlapping (edge-crossing) quads remain
    fixed = np.zeros(len(pts), dtype=bool)
    from terrainbgm.strips import drop_crossing_quads
    _, _, _, n_drop = drop_crossing_quads(pts, quads, fixed, 8.0)
    assert n_drop == 0
    # determinism
    pts2, quads2 = mesh_core_strips(
        (center[0], center[1]), 80.0, 57.14, 10, segs, cell=8.0, strip_width=8.0
    )
    assert np.array_equal(pts, pts2) and np.array_equal(quads, quads2)
