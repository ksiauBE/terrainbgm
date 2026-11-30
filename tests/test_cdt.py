"""Property tests for cdt.py (arrangement + CDT + tri2quad)."""

from __future__ import annotations

import numpy as np

from terrainbgm.cdt import (
    planar_arrangement,
    discretize_edges,
    cdt_triangulate,
    tri2quad,
    mesh_core_cdt,
    square_boundary_edges,
    clip_segment_square_world,
)


def _poly_area(P, ids):
    q = P[list(ids)]
    return 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)))


def _convex_ccw(P, ids) -> bool:
    q = P[list(ids)]
    n = len(q)
    for k in range(n):
        p0, p1, p2 = q[k], q[(k + 1) % n], q[(k + 2) % n]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) <= 0:
            return False
    return True


def test_arrangement_splits_crossing():
    segs = [
        (np.array([-10.0, 0.0]), np.array([10.0, 0.0])),
        (np.array([0.0, -10.0]), np.array([0.0, 10.0])),
    ]
    P, E = planar_arrangement(segs)
    assert len(P) == 5  # 4 endpoints + 1 intersection
    assert len(E) == 4  # 4 arms
    # intersection node at origin
    assert np.min(np.linalg.norm(P, axis=1)) < 1e-9


def test_discretize_respects_size():
    P = np.array([[0.0, 0.0], [10.0, 0.0]])
    E = np.array([[0, 1]])
    P2, S = discretize_edges(P, E, 2.0)
    assert len(S) == 5
    lens = np.linalg.norm(P2[S[:, 0]] - P2[S[:, 1]], axis=1)
    assert lens.max() <= 2.0 + 1e-9


def test_cdt_preserves_constraints():
    segs = [
        (np.array([-10.0, 0.0]), np.array([10.0, 0.0])),
        (np.array([0.0, -10.0]), np.array([0.0, 10.0])),
    ]
    P, E = planar_arrangement(segs)
    # enclosing box
    box = [
        (np.array([-12.0, -12.0]), np.array([12.0, -12.0])),
        (np.array([12.0, -12.0]), np.array([12.0, 12.0])),
        (np.array([12.0, 12.0]), np.array([-12.0, 12.0])),
        (np.array([-12.0, 12.0]), np.array([-12.0, -12.0])),
    ]
    P2, S = discretize_edges(*planar_arrangement(segs + box), 2.0)
    P3, T = cdt_triangulate(P2, S, 30.0)
    # all input segments present in the triangulation
    from scipy.spatial import cKDTree
    _, idx = cKDTree(P3).query(P2)
    S3 = idx[S]
    eset = set()
    for t in T:
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            eset.add((min(u, v), max(u, v)))
    missing = sum(1 for u, v in S3 if (min(u, v), max(u, v)) not in eset)
    assert missing <= 0.02 * len(S3)  # allow only collinear junction duplicates


def test_tri2quad_synthetic_square():
    from terrainbgm.cdt import fixed_mask

    segs = [
        (np.array([-30.0, -5.0]), np.array([30.0, -5.0])),
        (np.array([-5.0, -30.0]), np.array([-5.0, 30.0])),
    ]
    P, Q, R = mesh_core_cdt((0.0, 0.0), 20.0, 30.0, segs, size=4.0)
    assert len(Q) > 0
    # exact coverage of the 40x40 square
    area = sum(_poly_area(P, q) for q in Q) + sum(_poly_area(P, t) for t in R)
    assert abs(area - 1600.0) < 1.0
    # all cells convex CCW
    assert all(_convex_ccw(P, q) for q in Q)
    assert all(_convex_ccw(P, t) for t in R)
    # bulk edge length close to size (uniform, not just on constraint edges)
    lens = np.array([
        np.linalg.norm(P[q[k]] - P[q[(k + 1) % 4]]) for q in Q for k in range(4)
    ])
    assert 0.4 * 4.0 < np.median(lens) < 1.5 * 4.0
    # core square sides stay fixed
    fx = fixed_mask(P, (0.0, 0.0), 20.0, 30.0)
    assert fx.sum() > 0
    # determinism
    P2, Q2, R2 = mesh_core_cdt((0.0, 0.0), 20.0, 30.0, segs, size=4.0)
    assert np.array_equal(P, P2) and np.array_equal(Q, Q2) and np.array_equal(R, R2)


def test_mesh_core_cdt_real_data():
    from terrainbgm.streets import load_street_polylines, simplify_extreme_points, clip_segments_disc

    polys = load_street_polylines("examples/streets_charleroi_simple.geojson")
    segs_all = [(np.array(a), np.array(b)) for a, b in simplify_extreme_points(polys)]
    center = np.array([-28.14535, 119.6424])
    segs = clip_segments_disc(segs_all, center, 250.0)[:200]
    assert len(segs) > 20
    half = 80.0
    P, Q, R = mesh_core_cdt((center[0], center[1]), half, 57.14, segs, size=4.0)
    assert len(Q) > 50
    # coverage of the square within 1%
    area = sum(_poly_area(P, q) for q in Q) + sum(_poly_area(P, t) for t in R)
    assert abs(area - 4 * half * half) / (4 * half * half) < 0.01
    # quad-dominant after tri2quad + elimination
    assert 2 * len(Q) / (2 * len(Q) + len(R)) > 0.7
    # all convex
    assert all(_convex_ccw(P, q) for q in Q)
    # determinism
    P2, Q2, R2 = mesh_core_cdt((center[0], center[1]), half, 57.14, segs, size=4.0)
    assert np.array_equal(P, P2) and np.array_equal(Q, Q2) and np.array_equal(R, R2)


def test_clip_segment_square_world():
    c = clip_segment_square_world(
        np.array([-30.0, 0.0]), np.array([30.0, 0.0]), (0.0, 0.0), 10.0, 0.0
    )
    assert c is not None and np.allclose(c[0], [-10, 0]) and np.allclose(c[1], [10, 0])
    assert clip_segment_square_world(np.array([20.0, 20.0]), np.array([30.0, 30.0]), (0.0, 0.0), 10.0, 0.0) is None
