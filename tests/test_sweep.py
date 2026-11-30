"""Property tests for sweep.py (sweepable-face 2-D core mesher)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

from terrainbgm.sweep import (
    prune_dangling,
    weld_nodes,
    extract_faces,
    face_corners,
    _is_convex,
    _signed_area,
    _min_angle_vertex,
    mesh_core_sweep,
)


def _poly_area(P, ids):
    q = P[list(ids)]
    return 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)))


def _convex(P, ids) -> bool:
    q = P[list(ids)]
    n = len(q)
    for k in range(n):
        p0, p1, p2 = q[k], q[(k + 1) % n], q[(k + 2) % n]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) <= 0:
            return False
    return True


def _mesh_stats(Pa, Q, R):
    cells = [tuple(int(x) for x in q) for q in Q] + [tuple(int(x) for x in t) for t in R]
    e2c = defaultdict(list)
    for ci, c in enumerate(cells):
        for k in range(len(c)):
            u, v = c[k], c[(k + 1) % len(c)]
            e2c[(min(u, v), max(u, v))].append(ci)
    bnd = sum(1 for cs in e2c.values() if len(cs) == 1)
    nonman = sum(1 for cs in e2c.values() if len(cs) > 2)
    qr, qc = [], []
    for cs in e2c.values():
        for i in cs:
            for j in cs:
                if i != j:
                    qr.append(i)
                    qc.append(j)
    M = sp.csr_matrix((np.ones(len(qr)), (qr, qc)), shape=(len(cells),) * 2)
    comps = csg.connected_components(M, directed=False)[0] if cells else 0
    area = sum(_poly_area(Pa, c) for c in cells)
    convex = all(_convex(Pa, c) for c in cells)
    minarea = min(_poly_area(Pa, c) for c in cells) if cells else 0.0
    return dict(cells=cells, bnd=bnd, nonman=nonman, comps=comps, area=area, convex=convex, minarea=minarea)


CROSS_SEGS = [
    (np.array([-30.0, -5.0]), np.array([30.0, -5.0])),
    (np.array([-5.0, -30.0]), np.array([-5.0, 30.0])),
]


def test_prune_dangling_removes_deadend():
    P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    E = np.array([[0, 1], [1, 2], [1, 3]])  # node 3 dangles off node 1... node 2 also dangles
    E2 = prune_dangling(P, E)
    deg = defaultdict(int)
    for u, v in E2:
        deg[int(u)] += 1
        deg[int(v)] += 1
    assert all(d >= 2 for d in deg.values())


def test_weld_nodes_merges_and_dedupes():
    P = np.array([[0.0, 0.0], [1e-6, 0.0], [10.0, 0.0], [10.0, 5.0]])
    E = np.array([[0, 1], [1, 2], [0, 2], [2, 3], [2, 3]])
    P2, E2 = weld_nodes(P, E, tol=1e-4)
    assert len(P2) == 3
    # [0,1] becomes a self-loop and is dropped; [0,2]/[1,2] dedupe; [2,3] dedupes
    assert len(E2) == 2
    # deterministic ordering
    P3, E3 = weld_nodes(P, E, tol=1e-4)
    assert np.array_equal(P2, P3) and np.array_equal(E2, E3)


def test_extract_faces_square_plus_cross():
    from terrainbgm.cdt import planar_arrangement

    segs = [
        (np.array([-10.0, 0.0]), np.array([10.0, 0.0])),
        (np.array([0.0, -10.0]), np.array([0.0, 10.0])),
        (np.array([-10.0, -10.0]), np.array([10.0, -10.0])),
        (np.array([10.0, -10.0]), np.array([10.0, 10.0])),
        (np.array([10.0, 10.0]), np.array([-10.0, 10.0])),
        (np.array([-10.0, 10.0]), np.array([-10.0, -10.0])),
    ]
    P, E = planar_arrangement(segs)
    faces = extract_faces(P, E)
    interior = [f for f in faces if _signed_area(P, f) > 0]
    assert len(interior) == 4  # cross splits square into 4 quads
    assert all(len(face_corners(P, f)) == 4 and _is_convex(P, f) for f in interior)


def test_min_angle_vertex_square():
    P = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    ang, k = _min_angle_vertex(P, [0, 1, 2, 3])
    assert ang == pytest.approx(90.0)
    assert k in (0, 1, 2, 3)


def test_mesh_core_sweep_square_only_exact():
    Pa, Q, R = mesh_core_sweep((0.0, 0.0), 20.0, 30.0, [], size=4.0)
    st = _mesh_stats(Pa, Q, R)
    assert len(R) == 0
    assert st["area"] == pytest.approx(1600.0, rel=1e-9)
    assert st["comps"] == 1
    assert st["nonman"] == 0
    assert st["convex"]
    assert len(Q) == 100  # 10x10 grid


def test_mesh_core_sweep_cross_streets():
    Pa, Q, R = mesh_core_sweep((0.0, 0.0), 20.0, 30.0, CROSS_SEGS, size=4.0)
    st = _mesh_stats(Pa, Q, R)
    assert len(R) == 0  # all 4 faces sweepable
    assert st["area"] == pytest.approx(1600.0, rel=1e-9)
    assert st["comps"] == 1
    assert st["nonman"] == 0
    assert st["convex"]
    assert st["minarea"] > 0


def test_mesh_core_sweep_diagonal_street():
    # a diagonal splits the square into 2 triangular faces -> CDT path
    segs = [(np.array([-30.0, -10.0]), np.array([30.0, 10.0]))]
    Pa, Q, R = mesh_core_sweep((0.0, 0.0), 20.0, 0.0, segs, size=4.0)
    st = _mesh_stats(Pa, Q, R)
    assert st["area"] == pytest.approx(1600.0, rel=1e-9)
    assert st["comps"] == 1
    assert st["nonman"] == 0
    assert st["convex"]


def test_mesh_core_sweep_deterministic():
    Pa, Q, R = mesh_core_sweep((0.0, 0.0), 20.0, 30.0, CROSS_SEGS, size=4.0)
    Pa2, Q2, R2 = mesh_core_sweep((0.0, 0.0), 20.0, 30.0, CROSS_SEGS, size=4.0)
    assert np.array_equal(Pa, Pa2)
    assert np.array_equal(Q, Q2)
    assert np.array_equal(R, R2)


def test_mesh_core_sweep_offset_center():
    c = (-28.14535, 119.6424)
    segs = [
        (np.array([c[0] - 200.0, c[1] - 20.0]), np.array([c[0] + 200.0, c[1] - 20.0])),
        (np.array([c[0] + 10.0, c[1] - 200.0]), np.array([c[0] + 10.0, c[1] + 200.0])),
    ]
    Pa, Q, R = mesh_core_sweep(c, 150.0, 57.14, segs, size=8.0)
    st = _mesh_stats(Pa, Q, R)
    assert st["area"] == pytest.approx(90000.0, rel=1e-6)
    assert st["comps"] == 1
    assert st["nonman"] == 0
    assert st["convex"]
    # mesh stays inside the (rotated) square: rotate back to the core frame
    import math

    th = math.radians(57.14)
    cu, su = math.cos(th), math.sin(th)
    d = Pa - np.asarray(c)
    a = d[:, 0] * cu + d[:, 1] * su
    b = -d[:, 0] * su + d[:, 1] * cu
    assert a.max() <= 150.0 + 1e-6 and a.min() >= -150.0 - 1e-6
    assert b.max() <= 150.0 + 1e-6 and b.min() >= -150.0 - 1e-6
