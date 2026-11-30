"""Street-seeded 2-D quad mesher for the core region (option C, 2-D stage).

Pipeline (all-quad by construction):

1. simplify each street polyline to its extreme points (straight segment),
2. clip segments to the rotated core square,
3. lay a quad strip on each street segment (the street itself is a line of
   shared cell edges — the seed strips),
4. advancing front: grow one quad layer per iteration from every front edge
   (strip boundaries and the square boundary, wound so the unfilled region is
   on the left), zipping fronts by snapping new nodes onto existing front
   nodes within merge_tol,
5. leftover front edges are closed by connecting to the nearest node,
6. every added quad must keep positive orientation, else the step is
   rejected/snapped — no folded cells; final Laplacian cleanup with strip and
   boundary nodes pinned.

Pure functions, deterministic.  Used by examples/strips2d.py for a quick 2-D
VTK; the 3-D pipeline can adopt the resulting plan lattice later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FrontMesh:
    points: list[list[float]] = field(default_factory=list)
    quads: list[tuple[int, int, int, int]] = field(default_factory=list)
    front: list[tuple[int, int]] = field(default_factory=list)  # wound CCW around unfilled region
    fixed: set[int] = field(default_factory=set)  # boundary + street-strip nodes

    def add_node(self, x: float, y: float) -> int:
        self.points.append([x, y])
        return len(self.points) - 1

    def add_quad(self, a: int, b: int, c: int, d: int) -> bool:
        p0, p1, p3 = self.points[a], self.points[b], self.points[d]
        area = 0.5 * (
            (p1[0] - p0[0]) * (p3[1] - p0[1]) - (p3[0] - p0[0]) * (p1[1] - p0[1])
        )
        if area <= 0.0:
            return False
        self.quads.append((a, b, c, d))
        return True


def left_normal(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    d = q - p
    n = np.array([-d[1], d[0]])
    L = float(np.linalg.norm(n))
    return n / L if L > 0 else n


def clip_segment_square(a: np.ndarray, b: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Liang-Barsky clip of segment to the axis-aligned square [-half, half]^2
    (in the core frame).  Returns endpoints or None."""
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] + half), (d[0], half - a[0]), (-d[1], a[1] + half), (d[1], half - a[1])):
        if abs(p) < 1e-15:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
    if t0 > t1:
        return None
    return a + t0 * d, a + t1 * d


def street_strips(
    segs_world: list[tuple[np.ndarray, np.ndarray]],
    center: tuple[float, float],
    half: float,
    angle_deg: float,
    cell: float,
    strip_width: float,
    mesh: "FrontMesh | None" = None,
) -> tuple[FrontMesh, list[tuple[np.ndarray, np.ndarray]]]:
    """Build quad strips on the (clipped) street segments inside the core
    square.  Returns the mesh with strip quads added and the strip outer
    edges on the front.  Also returns the clipped segments (for tests)."""
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center

    def to_core(p: np.ndarray) -> np.ndarray:
        d = p - np.array([cx, cy])
        return np.array([d[0] * cu + d[1] * su, -d[0] * su + d[1] * cu])

    def to_world(p: np.ndarray) -> np.ndarray:
        return np.array([cx + p[0] * cu - p[1] * su, cy + p[0] * su + p[1] * cu])

    if mesh is None:
        mesh = FrontMesh()
    clipped = []
    for a_w, b_w in segs_world:
        a, b = to_core(a_w), to_core(b_w)
        cl = clip_segment_square(a, b, half)
        if cl is None:
            continue
        a, b = cl
        clipped.append((to_world(a), to_world(b)))
        n = max(1, int(round(float(np.linalg.norm(b - a)) / cell)))
        d = (b - a) / n
        nrm = np.array([-d[1], d[0]])
        L = float(np.linalg.norm(nrm))
        nrm = nrm / L if L > 0 else nrm
        hw = strip_width / 2.0
        plus = [to_world(a + i * d + hw * nrm) for i in range(n + 1)]
        minus = [to_world(a + i * d - hw * nrm) for i in range(n + 1)]
        ip = [mesh.add_node(*p) for p in plus]
        im = [mesh.add_node(*p) for p in minus]
        for i in ip + im:
            mesh.fixed.add(i)
        for i in range(n):
            # strip quad, CCW: minus side forward, plus side back
            mesh.add_quad(im[i], im[i + 1], ip[i + 1], ip[i])
        # front edges along both sides of the strip, wound so the unfilled
        # region is on the left (verify against the strip quad centroid so
        # crossing strips never seed an outward-growing front)
        strip_cen = np.asarray(mesh.points)[np.asarray(mesh.quads)].mean(axis=1)
        for i in range(n):
            for e in ((ip[i], ip[i + 1]), (im[i + 1], im[i])):
                a, b = e
                n = left_normal(np.asarray(mesh.points[a]), np.asarray(mesh.points[b]))
                mid = (np.asarray(mesh.points[a]) + np.asarray(mesh.points[b])) / 2
                k = int(np.argmin(np.linalg.norm(strip_cen - mid, axis=1)))
                if np.dot(n, strip_cen[k] - mid) > 0:
                    e = (b, a)  # flip: hole must be on the left
                mesh.front.append(e)
    return mesh, clipped


def square_boundary_front(mesh: FrontMesh, center, half, angle_deg, q4: int) -> None:
    """Add the rotated core square boundary (q4 nodes per edge, for later
    seam conformality) as fixed nodes and an inward front."""
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center

    def to_world(a: float, b: float) -> np.ndarray:
        return np.array([cx + a * cu - b * su, cy + a * su + b * cu])

    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    ids = []
    for e in range(4):
        a = np.array(corners[e], dtype=float)
        b = np.array(corners[(e + 1) % 4], dtype=float)
        edge_ids = []
        for i in range(q4 + (1 if e < 3 else 0)):
            p = to_world(*(a + (b - a) * (i / q4)))
            edge_ids.append(mesh.add_node(float(p[0]), float(p[1])))
        ids.append(edge_ids)
    for e in range(4):
        mesh.fixed.update(ids[e])
    # front: square wound CCW, unfilled interior on the left; skip the
    # closing node of the last edge (it is the first node of edge 0)
    ring = []
    for e in range(4):
        ring.extend(ids[e][:-1] if e == 3 else ids[e])
    for i in range(len(ring)):
        mesh.front.append((ring[i], ring[(i + 1) % len(ring)]))


def advance_front(
    mesh: FrontMesh,
    cell: float,
    merge_tol: float,
    max_iter: int = 120,
    inside=None,
    centroid_check: bool = True,
    min_area_frac: float = 0.2,
) -> FrontMesh:
    """Grow one quad layer per front edge per iteration; zip fronts by
    snapping onto nearby front nodes; stop when a pass adds nothing new or
    max_iter is reached."""
    from scipy.spatial import cKDTree

    it = 0
    while mesh.front and it < max_iter:
        it += 1
        pts = np.asarray(mesh.points, dtype=np.float64)
        front_nodes = sorted({i for e in mesh.front for i in e})
        tree = cKDTree(pts[front_nodes])
        F = pts[np.asarray(mesh.front)]  # (M, 2, 2)
        if mesh.quads:
            cq = np.asarray(mesh.points, dtype=np.float64)[np.asarray(mesh.quads)].mean(axis=1)
            ctree = cKDTree(cq)
            eq = np.asarray(mesh.points, dtype=np.float64)[np.asarray(mesh.quads)]  # (M,4,2)
            e_all = np.stack([eq[:, [0, 1]], eq[:, [1, 2]], eq[:, [2, 3]], eq[:, [3, 0]]], axis=1).reshape(-1, 2, 2)
            etree = cKDTree(e_all.mean(axis=1))
            e_all_a, e_all_b = e_all[:, 0], e_all[:, 1]
        else:
            ctree = None
            etree = None
        new_front: list[tuple[int, int]] = []
        added = 0
        added_quads: list[tuple[int, int, int, int]] = []  # quads added this pass
        for (i, j) in mesh.front:
            p, q = pts[i], pts[j]
            n = left_normal(p, q)
            p2 = p + cell * n
            q2 = q + cell * n
            # proper-crossing mask against all current front edges
            a_, b_ = F[:, 0], F[:, 1]
            e1 = (b_[:, 0] - a_[:, 0]) * (p2[1] - a_[:, 1]) - (b_[:, 1] - a_[:, 1]) * (p2[0] - a_[:, 0])
            e2 = (b_[:, 0] - a_[:, 0]) * (q2[1] - a_[:, 1]) - (b_[:, 1] - a_[:, 1]) * (q2[0] - a_[:, 0])
            e3 = (q2[0] - p2[0]) * (a_[:, 1] - p2[1]) - (q2[1] - p2[1]) * (a_[:, 0] - p2[0])
            e4 = (q2[0] - p2[0]) * (b_[:, 1] - p2[1]) - (q2[1] - p2[1]) * (b_[:, 0] - p2[0])
            hit = np.where((e1 * e2 < 0) & (e3 * e4 < 0))[0]
            if len(hit) > 0:
                # zip: connect this edge to the endpoints of the crossed
                # front edge(s) instead of dying, leaving no gap
                cand = sorted({k for h in hit for k in mesh.front[int(h)]})
                cp = pts[cand]
                i2 = cand[int(np.argmin(np.linalg.norm(cp - p2, axis=1)))]
                j2 = cand[int(np.argmin(np.linalg.norm(cp - q2, axis=1)))]
                if i2 == i or j2 == j or i2 == j2:
                    continue
                # reject sliver zip quads
                pa, pb, pc, pd = pts[i], pts[j], pts[j2], pts[i2]
                zarea = 0.5 * abs(
                    (pc[0]-pa[0])*(pd[1]-pb[1]) - (pc[1]-pa[1])*(pd[0]-pb[0])
                )
                if zarea < min_area_frac * cell * cell:
                    continue
            else:
                if inside is not None and not (inside(p2) and inside(q2)):
                    continue  # would leave the core square: edge dies
                di, ii = tree.query(p2)
                dj, jj = tree.query(q2)
                i2 = front_nodes[int(ii)] if di < merge_tol else mesh.add_node(*p2)
                j2 = front_nodes[int(jj)] if dj < merge_tol else mesh.add_node(*q2)
            # reject quads whose centroid lands on an existing quad (overlap)
            P = np.asarray(mesh.points, dtype=np.float64)  # live (nodes added this pass)
            if centroid_check and ctree is not None:
                mid = (P[i] + P[j] + P[i2] + P[j2]) / 4.0
                if ctree.query(mid)[0] < 0.35 * cell:
                    continue
            # reject quads whose edges properly cross an existing edge
            if etree is not None:
                cand_e = np.stack([P[[i, j]], P[[j, j2]], P[[j2, i2]], P[[i2, i]]])
                bad = False
                idxs = cKDTree(cand_e.mean(axis=1)).query_ball_tree(etree, 2.5 * cell)
                for ci, lst in enumerate(idxs):
                    p1, p2 = cand_e[ci]
                    for ej in lst:
                        p3, p4 = e_all_a[ej], e_all_b[ej]
                        d1 = (p2[0]-p1[0])*(p3[1]-p1[1]) - (p2[1]-p1[1])*(p3[0]-p1[0])
                        d2 = (p2[0]-p1[0])*(p4[1]-p1[1]) - (p2[1]-p1[1])*(p4[0]-p1[0])
                        d3 = (p4[0]-p3[0])*(p1[1]-p3[1]) - (p4[1]-p3[1])*(p1[0]-p3[0])
                        d4 = (p4[0]-p3[0])*(p2[1]-p3[1]) - (p4[1]-p3[1])*(p2[0]-p3[0])
                        if (d1 * d2 < 0) and (d3 * d4 < 0):
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    continue
            # same-pass overlap guard: candidate vs quads added this pass
            if added_quads:
                Pq = P[np.asarray(added_quads)]  # (A,4,2)
                cq = Pq.mean(axis=1)
                mid0 = (P[i] + P[j] + P[i2] + P[j2]) / 4.0
                if float(np.linalg.norm(cq - mid0, axis=1).min()) < 0.35 * cell:
                    continue
                cand_e = np.stack([P[[i, j]], P[[j, j2]], P[[j2, i2]], P[[i2, i]]])
                pe = np.stack([Pq[:, [0, 1]], Pq[:, [1, 2]], Pq[:, [2, 3]], Pq[:, [3, 0]]], axis=1).reshape(-1, 2, 2)
                bad = False
                for p1, p2 in cand_e:
                    d1 = (p2[0]-p1[0])*(pe[:, 0, 1]-p1[1]) - (p2[1]-p1[1])*(pe[:, 0, 0]-p1[0])
                    d2 = (p2[0]-p1[0])*(pe[:, 1, 1]-p1[1]) - (p2[1]-p1[1])*(pe[:, 1, 0]-p1[0])
                    d3 = (pe[:, 1, 0]-pe[:, 0, 0])*(p1[1]-pe[:, 0, 1]) - (pe[:, 1, 1]-pe[:, 0, 1])*(p1[0]-pe[:, 0, 0])
                    d4 = (pe[:, 1, 0]-pe[:, 0, 0])*(p2[1]-pe[:, 0, 1]) - (pe[:, 1, 1]-pe[:, 0, 1])*(p2[0]-pe[:, 0, 0])
                    if np.any((d1 * d2 < 0) & (d3 * d4 < 0)):
                        bad = True
                        break
                if bad:
                    continue
            if mesh.add_quad(i, j, j2, i2):
                new_front.append((i2, j2))
                added_quads.append((i, j, j2, i2))
                added += 1
        if added == 0:
            break
        mesh.front = new_front
    return mesh


def leftover_close(mesh: FrontMesh, cell: float) -> None:
    """Close any leftover front edge (i,j) by advancing it once and snapping
    the two new endpoints to the nearest existing nodes."""
    pts = np.asarray(mesh.points, dtype=np.float64)
    if len(pts) == 0:
        mesh.front = []
        return
    for (i, j) in list(mesh.front):
        p, q = pts[i], pts[j]
        n = left_normal(p, q)
        p2, q2 = p + cell * n, q + cell * n
        cand = np.array([k for k in range(len(pts)) if k not in (i, j)])
        if len(cand) < 2:
            continue
        k = int(cand[np.argmin(np.linalg.norm(pts[cand] - p2, axis=1))])
        m = int(cand[np.argmin(np.linalg.norm(pts[cand] - q2, axis=1))])
        if k != m:
            pa, pb, pc, pd = pts[i], pts[j], pts[m], pts[k]
            zarea = 0.5 * abs(
                (pc[0] - pa[0]) * (pd[1] - pb[1]) - (pc[1] - pa[1]) * (pd[0] - pb[0])
            )
            if zarea >= 0.2 * cell * cell:
                mesh.add_quad(i, j, m, k)
    mesh.front = []


def _drop_degenerate(pts: np.ndarray, quads: np.ndarray, min_area: float) -> np.ndarray:
    q = pts[quads]
    area = 0.5 * np.abs((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 0, 1])
                        - (q[:, 3, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))
    return quads[area >= min_area]


def smooth_quads(
    points: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    iterations: int,
    omega: float,
) -> np.ndarray:
    """Laplacian cleanup with fixed nodes pinned; every pass accepted only if
    all quads keep positive orientation."""
    import scipy.sparse as sp

    n = points.shape[0]
    rows, cols = [], []
    for a, b, c, d in quads:
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            rows += [u, v]
            cols += [v, u]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    dinv = sp.diags(1.0 / deg) @ A
    mov = ~fixed
    pts = points.copy()

    def n_convex(P):
        # number of strictly convex CCW quads (all four corner crosses > 0)
        q = P[quads]
        ok = np.ones(len(quads), dtype=bool)
        for k in range(4):
            p0 = q[:, k]
            p1 = q[:, (k + 1) % 4]
            p2 = q[:, (k + 2) % 4]
            cr = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
            ok &= cr > 0
        return int(ok.sum())

    base = n_convex(pts)
    for _ in range(iterations):
        mean = np.asarray(dinv @ pts)
        cand = np.where(mov[:, None], (1 - omega) * pts + omega * mean, pts)
        nc = n_convex(cand)
        if nc >= base:  # accept only if no quad loses convexity
            pts = cand
            base = nc
        else:
            break
    return pts



def _quad_convex_ccw(pts: np.ndarray, a: int, b: int, c: int, d: int) -> bool:
    """Strictly convex CCW quad test (all four corner crosses > 0)."""
    q = pts[[a, b, c, d]]
    for k in range(4):
        p0, p1, p2 = q[k], q[(k + 1) % 4], q[(k + 2) % 4]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) <= 0:
            return False
    return True


def _quad_area(pts: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    pa, pb, pc, pd = pts[a], pts[b], pts[c], pts[d]
    return 0.5 * abs((pc[0] - pa[0]) * (pd[1] - pb[1]) - (pc[1] - pa[1]) * (pd[0] - pb[0]))


def weld_nodes(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge nodes closer than tol (union-find over KD-tree pairs); the
    representative of each cluster is a fixed node when present (keeps the
    boundary exact), else the lowest id.  Degenerate quads are dropped.
    Returns compacted (pts, quads, fixed)."""
    from scipy.spatial import cKDTree

    n = len(pts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = cKDTree(pts)
    for i, j in tree.query_pairs(tol):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    # prefer a fixed member as cluster representative
    for i in range(n):
        if fixed[i]:
            r = find(i)
            # make i the root of its cluster
            if r != i:
                parent[r] = i
                parent[i] = i
    root_of = np.array([find(i) for i in range(n)])
    uniq = sorted(set(root_of.tolist()))
    newid = {r: k for k, r in enumerate(uniq)}
    remap = np.array([newid[r] for r in root_of], dtype=np.int64)
    new_pts = pts[uniq]
    new_fixed = fixed[uniq]
    new_quads = []
    for q in quads:
        r = remap[q]
        if (r >= 0).all() and len(set(r.tolist())) == 4:
            if _quad_area(new_pts, *r) > 1e-9:  # drop only degenerate
                new_quads.append(tuple(int(x) for x in r))
    return new_pts, np.asarray(new_quads, dtype=np.int64).reshape(-1, 4), new_fixed


def _boundary_edges(quads: np.ndarray) -> np.ndarray:
    """Edges belonging to exactly one quad, as (M, 2) node pairs."""
    from collections import Counter

    cnt = Counter()
    for a, b, c, d in quads:
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            cnt[(min(u, v), max(u, v))] += 1
    return np.asarray([e for e, c in cnt.items() if c == 1], dtype=np.int64)


def _edge_components(quads: np.ndarray) -> np.ndarray:
    """Edge-adjacency connected-component label per quad."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csg
    from collections import defaultdict

    edge2q = defaultdict(list)
    for qi, (a, b, c, d) in enumerate(quads):
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            edge2q[(min(u, v), max(u, v))].append(qi)
    qr, qc = [], []
    for qs in edge2q.values():
        for i in qs:
            for j in qs:
                if i != j:
                    qr.append(i)
                    qc.append(j)
    if not qr:
        return np.zeros(len(quads), dtype=np.int64)
    Q = sp.csr_matrix((np.ones(len(qr)), (qr, qc)), shape=(len(quads), len(quads)))
    _, labels = csg.connected_components(Q, directed=False)
    return labels


def bridge_components(
    pts: np.ndarray,
    quads: np.ndarray,
    cell: float,
    inside=None,
    max_gap: float | None = None,
    max_iter: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    """Close narrow gaps: repeatedly find the closest pair of boundary edges
    that face each other (outward normals opposed, midpoint gap <= max_gap,
    different or same component) and stitch them with a convex quad.
    Stops when no valid stitch is found."""
    from scipy.spatial import cKDTree
    from collections import defaultdict

    if max_gap is None:
        max_gap = 3.5 * cell
    pts = pts.copy()
    quads = [tuple(int(x) for x in q) for q in quads]
    min_area = 0.05 * cell * cell
    it = 0
    while it < max_iter:
        it += 1
        qarr = np.asarray(quads, dtype=np.int64)
        if len(qarr) == 0:
            break
        obe = oriented_boundary_edges(qarr)
        if not obe:
            break
        cen = pts[qarr].mean(axis=1)
        # outward normal per boundary edge (away from owning quad centroid)
        edge2q = defaultdict(list)
        for qi, (a, b, c, d) in enumerate(quads):
            for u, v in ((a, b), (b, c), (c, d), (d, a)):
                edge2q[(min(u, v), max(u, v))].append(qi)
        nrm = []
        for (u, v) in obe:
            n = left_normal(pts[u], pts[v])
            mid = (pts[u] + pts[v]) / 2
            qi = edge2q[(min(u, v), max(u, v))][0]
            if np.dot(n, cen[qi] - mid) > 0:
                n = -n  # make it point away from the quad (outward)
            nrm.append(n)
        nrm = np.asarray(nrm)
        mids = np.asarray([(pts[u] + pts[v]) / 2 for (u, v) in obe])
        segs = np.asarray([(pts[u], pts[v]) for (u, v) in obe])

        def seg_seg_dist(x, y):
            p1, p2 = segs[x]
            p3, p4 = segs[y]
            def pt_seg(a, b, pp):
                d = b - a
                L2 = float(d @ d)
                t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((pp - a) @ d) / L2))
                return float(np.linalg.norm(pp - (a + t * d)))
            return min(pt_seg(p1, p2, p3), pt_seg(p1, p2, p4), pt_seg(p3, p4, p1), pt_seg(p3, p4, p2))

        # global edge tree for overlap rejection of stitch quads
        qQ = pts[qarr]
        e_all = np.stack([qQ[:, [0, 1]], qQ[:, [1, 2]], qQ[:, [2, 3]], qQ[:, [3, 0]]], axis=1).reshape(-1, 2, 2)
        etree = cKDTree(e_all.mean(axis=1))
        e_a, e_b = e_all[:, 0], e_all[:, 1]
        tree = cKDTree(mids)
        # midpoint radius must cover half the longest edge plus the gap
        pairs = tree.query_pairs(max_gap + 4.0 * cell)
        pairs = sorted(pairs, key=lambda pr: np.linalg.norm(mids[pr[0]] - mids[pr[1]]))[:4000]
        pairs = [(i, j) for (i, j) in pairs if seg_seg_dist(i, j) <= max_gap]
        pairs.sort(key=lambda pr: seg_seg_dist(*pr))
        best = None
        for i, j in pairs:
            if np.dot(nrm[i], nrm[j]) > 0.0:
                continue  # must at least oppose each other (crack sides)
            e1, e2 = obe[i], obe[j]
            i1, j1 = int(e1[0]), int(e1[1])
            i2, j2 = int(e2[0]), int(e2[1])
            for cand in ((j1, i1, i2, j2), (j1, i1, j2, i2), (i1, j1, i2, j2), (i1, j1, j2, i2)):
                a, b, c, d = cand
                if len({a, b, c, d}) < 4:
                    continue
                if not _quad_convex_ccw(pts, a, b, c, d):
                    continue
                if _quad_area(pts, a, b, c, d) < min_area:
                    continue
                mid = pts[[a, b, c, d]].mean(axis=0)
                if inside is not None and not inside(mid):
                    continue
                if len(cen) and float(np.linalg.norm(cen - mid, axis=1).min()) < 0.15 * cell:
                    continue
                # stitch quad must not cross any existing edge
                cand_e = np.stack([pts[[a, b]], pts[[b, c]], pts[[c, d]], pts[[d, a]]])
                idxs = cKDTree(cand_e.mean(axis=1)).query_ball_tree(etree, 2.5 * cell)
                bad = False
                for ci, lst in enumerate(idxs):
                    p1, p2 = cand_e[ci]
                    for ej in lst:
                        p3, p4 = e_a[ej], e_b[ej]
                        d1 = (p2[0]-p1[0])*(p3[1]-p1[1]) - (p2[1]-p1[1])*(p3[0]-p1[0])
                        d2 = (p2[0]-p1[0])*(p4[1]-p1[1]) - (p2[1]-p1[1])*(p4[0]-p1[0])
                        d3 = (p4[0]-p3[0])*(p1[1]-p3[1]) - (p4[1]-p3[1])*(p1[0]-p3[0])
                        d4 = (p4[0]-p3[0])*(p2[1]-p3[1]) - (p4[1]-p3[1])*(p2[0]-p3[0])
                        if (d1 * d2 < 0) and (d3 * d4 < 0):
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    continue
                best = cand
                break
            if best is not None:
                break
        if best is None:
            break
        quads.append(best)
    return pts, np.asarray(quads, dtype=np.int64).reshape(-1, 4)

def oriented_boundary_edges(quads: np.ndarray) -> list[tuple[int, int]]:
    """Boundary edges (belonging to exactly one quad) oriented so the owning
    quad is on the left: (u, v).  The empty side is on the right."""
    from collections import Counter

    cnt = Counter()
    for a, b, c, d in quads:
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            cnt[(min(u, v), max(u, v))] += 1
    out = []
    for a, b, c, d in quads:
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            if cnt[(min(u, v), max(u, v))] == 1:
                out.append((int(u), int(v)))
    return out


def fill_holes(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    cell: float,
    merge_tol: float,
    inside=None,
    rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill every hole / boundary gap: seed the advancing front with ALL
    oriented boundary edges reversed (empty region on the left) and advance.
    The `inside` guard kills edges that would leave the core square, so the
    outer boundary itself is never re-filled outward."""
    pts = np.asarray(pts, dtype=np.float64).copy()
    quads = [tuple(int(x) for x in q) for q in np.asarray(quads, dtype=np.int64)]
    fixed = np.asarray(fixed, dtype=bool).copy()
    for _ in range(rounds):
        obe = oriented_boundary_edges(np.asarray(quads, dtype=np.int64))
        if not obe:
            break
        mesh = FrontMesh()
        mesh.points = [list(p) for p in pts]
        mesh.quads = list(quads)
        mesh.fixed = {i for i in np.where(fixed)[0]}
        # keep only reversed edges whose advance side is empty (not inside an
        # existing quad) -- guards against mis-wound/flipped boundary edges
        from scipy.spatial import cKDTree as _KD
        qarr = np.asarray(quads, dtype=np.int64)
        qcen = pts[qarr].mean(axis=1)
        qtree = _KD(qcen)
        qQ = pts[qarr]

        def in_any_quad(x, y):
            for qi in qtree.query_ball_point([x, y], 2.5 * cell):
                q = qQ[qi]
                pos = neg = True
                for k in range(4):
                    p0, p1 = q[k], q[(k + 1) % 4]
                    cr = (p1[0]-p0[0])*(y-p0[1]) - (p1[1]-p0[1])*(x-p0[0])
                    pos &= cr > 0
                    neg &= cr < 0
                if pos or neg:
                    return True
            return False

        front = []
        for (u, v) in obe:
            pu, pv = pts[u], pts[v]
            n = left_normal(pv, pu)  # left of reversed edge (v,u)
            mx, my = (pu[0] + pv[0]) / 2 + 0.5 * cell * n[0], (pu[1] + pv[1]) / 2 + 0.5 * cell * n[1]
            if not in_any_quad(mx, my):
                front.append((v, u))
        mesh.front = front
        before = len(mesh.quads)
        # hole interiors are empty by construction: keep the edge-crossing
        # guard (catches mis-wound edges) but drop the centroid check, which
        # rejects every quad in narrow gaps
        advance_front(mesh, cell, merge_tol, 80, inside=inside, centroid_check=False, min_area_frac=0.02)
        leftover_close(mesh, cell)
        pts = np.asarray(mesh.points, dtype=np.float64)
        quads = np.asarray(mesh.quads, dtype=np.int64).reshape(-1, 4)
        fixed = np.zeros(len(pts), dtype=bool)
        fixed[list(mesh.fixed)] = True
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        if len(quads) == before:
            break
    return pts, quads, fixed


def drop_crossing_quads(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    cell: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Remove quads whose edges properly cross another quad's edge (overlap).
    Of each crossing pair, drop the quad with fewer fixed nodes; ties broken
    by smaller area.  Returns (pts, quads, fixed, n_removed); points are not
    compacted (callers weld afterwards)."""
    from scipy.spatial import cKDTree

    quads = np.asarray(quads, dtype=np.int64)
    if len(quads) == 0:
        return pts, quads, fixed, 0
    Q = pts[quads]
    E = np.stack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], axis=1)
    alledges = E.reshape(-1, 2, 2)
    ea, eb = alledges[:, 0], alledges[:, 1]
    qi_of_edge = np.repeat(np.arange(len(quads)), 4)
    tree = cKDTree(alledges.mean(axis=1))
    cand = tree.query_pairs(3.0 * cell)
    cross = set()
    for i, j in cand:
        qi, qj = qi_of_edge[i], qi_of_edge[j]
        if qi == qj:
            continue
        p1, p2, p3, p4 = ea[i], eb[i], ea[j], eb[j]
        d1 = (p2[0]-p1[0])*(p3[1]-p1[1]) - (p2[1]-p1[1])*(p3[0]-p1[0])
        d2 = (p2[0]-p1[0])*(p4[1]-p1[1]) - (p2[1]-p1[1])*(p4[0]-p1[0])
        d3 = (p4[0]-p3[0])*(p1[1]-p3[1]) - (p4[1]-p3[1])*(p1[0]-p3[0])
        d4 = (p4[0]-p3[0])*(p2[1]-p3[1]) - (p4[1]-p3[1])*(p2[0]-p3[0])
        if (d1 * d2 < 0) and (d3 * d4 < 0):
            cross.add((int(min(qi, qj)), int(max(qi, qj))))
    if not cross:
        return pts, quads, fixed, 0
    area = 0.5 * np.abs(
        (Q[:, 2, 0]-Q[:, 0, 0])*(Q[:, 3, 1]-Q[:, 1, 1])
        - (Q[:, 2, 1]-Q[:, 0, 1])*(Q[:, 3, 0]-Q[:, 1, 0])
    )
    nfix = fixed[quads].sum(axis=1)
    drop = set()
    for qi, qj in cross:
        if qi in drop or qj in drop:
            continue
        ki, kj = int(nfix[qi]), int(nfix[qj])
        if ki != kj:
            drop.add(qi if ki < kj else qj)
        else:
            drop.add(qi if area[qi] <= area[qj] else qj)
    keep = np.array([i for i in range(len(quads)) if i not in drop])
    return pts, quads[keep], fixed, len(drop)


def fix_nonconvex(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    cell: float,
    iters: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Relocate reflex vertices of non-convex quads to the mean of their
    edge-neighbors; a move is accepted only if every incident quad keeps
    positive area and the incident non-convex count strictly decreases."""
    pts = np.asarray(pts, dtype=np.float64).copy()
    quads = np.asarray(quads, dtype=np.int64)
    if len(quads) == 0:
        return pts, quads
    min_area = 0.05 * cell * cell
    node_quads: dict[int, list[int]] = {}
    node_nbrs: dict[int, set[int]] = {}
    for qi, (a, b, c, d) in enumerate(quads):
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            node_quads.setdefault(int(u), []).append(qi)
            node_nbrs.setdefault(int(u), set()).add(int(v))
            node_nbrs.setdefault(int(v), set()).add(int(u))

    def quad_ok(qi, P):
        q = P[quads[qi]]
        a = 0.5 * abs((q[2,0]-q[0,0])*(q[3,1]-q[1,1]) - (q[2,1]-q[0,1])*(q[3,0]-q[1,0]))
        return a > min_area

    def is_convex(qi, P):
        return _quad_convex_ccw(P, *quads[qi])

    for _ in range(iters):
        bad = [qi for qi in range(len(quads)) if not is_convex(qi, pts)]
        if not bad:
            break
        moved = False
        for qi in bad:
            q = pts[quads[qi]]
            reflex = None
            for k in range(4):
                p0, p1, p2 = q[k], q[(k+1) % 4], q[(k+2) % 4]
                if (p1[0]-p0[0])*(p2[1]-p0[1]) - (p1[1]-p0[1])*(p2[0]-p0[0]) <= 0:
                    reflex = int(quads[qi][k])
                    break
            if reflex is None or fixed[reflex]:
                continue
            cand = pts[list(node_nbrs[reflex])].mean(axis=0)
            incident = node_quads[reflex]
            before = sum(0 if is_convex(qj, pts) else 1 for qj in incident)
            old = pts[reflex].copy()
            pts[reflex] = cand
            after = sum(0 if is_convex(qj, pts) else 1 for qj in incident)
            if after < before and all(quad_ok(qj, pts) for qj in incident):
                moved = True
            else:
                pts[reflex] = old
        if not moved:
            break
    return pts, quads


def boundary_loops(quads: np.ndarray) -> list[list[int]]:
    """Closed loops of directed boundary edges (mesh on the left of each
    edge, so loops wind CW around holes / CCW around the outer boundary)."""
    from collections import defaultdict

    out_adj = defaultdict(list)
    for (u, v) in oriented_boundary_edges(quads):
        out_adj[u].append(v)
    seen = set()
    loops = []
    for (u, v) in oriented_boundary_edges(quads):
        if (u, v) in seen:
            continue
        loop = [u]
        prev, cur = u, v
        while cur != u:
            if (prev, cur) in seen:
                break
            loop.append(cur)
            seen.add((prev, cur))
            nxt = [w for w in out_adj[cur] if (cur, w) not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
        if cur == u and len(loop) >= 3:
            loops.append(loop)
    return loops


def collapse_small_holes(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    on_outer,
    cell: float,
    max_edges: int = 8,
    max_rounds: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eliminate small hole loops by collapsing their shortest boundary edge
    (welding the two endpoints); degenerate quads are dropped by the weld.
    `on_outer(node_id)` tells whether a node lies on the core square."""
    pts = np.asarray(pts, dtype=np.float64).copy()
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    fixed = np.asarray(fixed, dtype=bool).copy()
    for _ in range(max_rounds):
        loops = boundary_loops(quads)
        holes = [l for l in loops if not all(on_outer(i) for i in l)]
        holes = [l for l in holes if len(l) <= max_edges]
        if not holes:
            break
        holes.sort(key=len)
        l = holes[0]
        # shortest adjacent pair of the hole loop
        best = None
        m = len(l)
        for k in range(m):
            u, v = l[k], l[(k + 1) % m]
            d = float(np.linalg.norm(pts[u] - pts[v]))
            if best is None or d < best[0]:
                best = (d, u, v)
        _, u, v = best
        # weld u and v into one node (prefer fixed representative)
        keep, drop = (u, v) if (fixed[u] and not fixed[v]) or (fixed[u] == fixed[v] and u < v) else (v, u)
        remap = np.arange(len(pts))
        remap[drop] = keep
        nq = []
        for q in quads:
            r = remap[q]
            if len(set(r.tolist())) == 4:
                nq.append(tuple(int(x) for x in r))
        quads = np.asarray(nq, dtype=np.int64).reshape(-1, 4)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, 1e-9)  # compact
    return pts, quads, fixed


def fill_hole_loops(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    outer_box,
    merge_tol: float,
    rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill each hole loop individually: seed a front from that loop's
    boundary edges only (loop interior is empty by construction) and advance
    with a step of half the shortest loop edge.  No global overlap checks --
    impossible inside a hole; front-vs-front zip handles meetings."""
    cx, cy, cu, su, half = outer_box

    def on_outer(i) -> bool:
        p = pts[i]
        dx, dy = p[0] - cx, p[1] - cy
        a = dx * cu + dy * su
        b = -dx * su + dy * cu
        return abs(abs(a) - half) < 3.0 or abs(abs(b) - half) < 3.0

    pts = np.asarray(pts, dtype=np.float64).copy()
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    fixed = np.asarray(fixed, dtype=bool).copy()
    for _ in range(rounds):
        loops = [l for l in boundary_loops(quads) if not all(on_outer(i) for i in l)]
        if not loops:
            break
        loops.sort(key=len)
        before = len(quads)
        for l in loops:
            obe = oriented_boundary_edges(quads)
            inset = set(l)
            front = [(v, u) for (u, v) in obe if u in inset and v in inset]
            if not front:
                continue
            le = min(
                float(np.linalg.norm(pts[u] - pts[v])) for (u, v) in front
            )
            c = max(le / 2.0, 1e-3)
            mesh = FrontMesh()
            mesh.points = [list(p) for p in pts]
            mesh.quads = [tuple(q) for q in quads]
            mesh.fixed = {i for i in np.where(fixed)[0]}
            mesh.front = front
            advance_front(mesh, c, merge_tol, 40, inside=None, centroid_check=False, min_area_frac=0.01)
            leftover_close(mesh, c)
            pts = np.asarray(mesh.points, dtype=np.float64)
            quads = np.asarray(mesh.quads, dtype=np.int64).reshape(-1, 4)
            fixed = np.zeros(len(pts), dtype=bool)
            fixed[list(mesh.fixed)] = True
            pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        if len(quads) == before:
            break
    return pts, quads, fixed


def close_cracks(
    pts: np.ndarray,
    quads: np.ndarray,
    fixed: np.ndarray,
    on_outer,
    tol: float,
    max_rounds: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close cracks between facing boundary edges: repeatedly find the pair of
    non-outer boundary edges with minimal segment-segment distance below tol
    whose outward normals oppose (dot < -0.2), then weld their closest endpoint
    pair.  Quads spanning the welded pair degenerate and are dropped, sealing
    the crack.  Only facing cross-edge pairs are welded, so real cell edges
    are never collapsed."""
    from scipy.spatial import cKDTree
    from collections import defaultdict

    def seg_seg_dist(p1, p2, p3, p4) -> float:
        def pt_seg(a, b, p):
            d = b - a
            L2 = float(d @ d)
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, float((p - a) @ d) / L2))
            return float(np.linalg.norm(p - (a + t * d)))
        return min(pt_seg(p1, p2, p3), pt_seg(p1, p2, p4), pt_seg(p3, p4, p1), pt_seg(p3, p4, p2))

    pts = np.asarray(pts, dtype=np.float64).copy()
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    fixed = np.asarray(fixed, dtype=bool).copy()
    for _ in range(max_rounds):
        obe = [e for e in oriented_boundary_edges(quads) if not (on_outer(e[0]) and on_outer(e[1]))]
        if len(obe) < 2:
            break
        edge2q = defaultdict(list)
        for qi, (a, b, c, d) in enumerate(quads):
            for u, v in ((a, b), (b, c), (c, d), (d, a)):
                edge2q[(min(u, v), max(u, v))].append(qi)
        cen = pts[quads].mean(axis=1)
        nrm = []
        for (u, v) in obe:
            n = left_normal(pts[u], pts[v])
            mid = (pts[u] + pts[v]) / 2
            qi = edge2q[(min(u, v), max(u, v))][0]
            if np.dot(n, cen[qi] - mid) > 0:
                n = -n
            nrm.append(n)
        nrm = np.asarray(nrm)
        segs = np.asarray([(pts[u], pts[v]) for (u, v) in obe])  # (M,2,2)
        ends = sorted({int(x) for e in obe for x in e})
        etree = cKDTree(pts[ends])
        best = None
        for a, b in etree.query_pairs(tol):
            ia, ib = ends[a], ends[b]
            # candidate edge indices touching these endpoints
            cand = [k for k, e in enumerate(obe) if ia in e or ib in e]
            for x in cand:
                for y in cand:
                    if x >= y:
                        continue
                    if obe[x] == obe[y]:
                        continue
                    if ia in obe[x] and ia in obe[y] and ib in obe[x] and ib in obe[y]:
                        continue
                    if np.dot(nrm[x], nrm[y]) > -0.2:
                        continue
                    d = seg_seg_dist(segs[x, 0], segs[x, 1], segs[y, 0], segs[y, 1])
                    if d < tol and (best is None or d < best[0]):
                        best = (d, x, y)
        if best is None:
            break
        _, x, y = best
        e1, e2 = obe[x], obe[y]
        # closest endpoint pair across the two edges
        dd = [(float(np.linalg.norm(pts[a] - pts[b])), a, b) for a in e1 for b in e2]
        _, u, v = min(dd)
        keep, drop = (u, v) if (fixed[u] and not fixed[v]) or (fixed[u] == fixed[v] and u < v) else (v, u)
        remap = np.arange(len(pts))
        remap[drop] = keep
        nq = []
        for q in quads:
            r = remap[q]
            if len(set(r.tolist())) == 4:
                nq.append(tuple(int(x) for x in r))
        quads = np.asarray(nq, dtype=np.int64).reshape(-1, 4)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, 1e-9)
    return pts, quads, fixed

def mesh_core_strips(
    center: tuple[float, float],
    half: float,
    angle_deg: float,
    q4: int,
    segs: list[tuple[np.ndarray, np.ndarray]],
    cell: float = 8.0,
    strip_width: float = 8.0,
    merge_tol: float | None = None,
    smooth_iter: int = 6,
    smooth_omega: float = 0.5,
    max_iter: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Full 2-D core mesh: street strips + advancing front + cleanup.
    Returns (points2d (N,2), quads (Q,4) CCW)."""
    if merge_tol is None:
        merge_tol = 0.6 * cell
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center
    margin = strip_width / 2.0 + cell

    def inside(p) -> bool:
        dx, dy = p[0] - cx, p[1] - cy
        a = dx * cu + dy * su
        b = -dx * su + dy * cu
        return abs(a) <= half + margin and abs(b) <= half + margin

    def inside_strict(p) -> bool:
        # no margin: hole filling must never grow outside the core square
        dx, dy = p[0] - cx, p[1] - cy
        a = dx * cu + dy * su
        b = -dx * su + dy * cu
        return abs(a) <= half and abs(b) <= half

    mesh = FrontMesh()
    square_boundary_front(mesh, center, half, angle_deg, q4)
    mesh, _clipped = street_strips(segs, center, half, angle_deg, cell, strip_width, mesh=mesh)
    # boundary front was added before strips; make sure strips' front edges
    # and boundary front coexist (both wound CCW around unfilled region)
    advance_front(mesh, cell, merge_tol, max_iter, inside=inside)
    leftover_close(mesh, cell)
    pts = np.asarray(mesh.points, dtype=np.float64)
    quads = np.asarray(mesh.quads, dtype=np.int64).reshape(-1, 4)
    fixed = np.zeros(len(pts), dtype=bool)
    fixed[list(mesh.fixed)] = True
    # repair loop: weld, stitch narrow gaps, fill holes with the advancing
    # front at decreasing step, drop overlapping quads, fix non-convex quads
    outer_box = (cx, cy, cu, su, half)
    pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
    for _ in range(3):
        n0 = len(quads)
        pts, quads = bridge_components(pts, quads, cell, inside=inside_strict, max_gap=3.5 * cell)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        for c in (cell,):
            pts, quads, fixed = fill_holes(pts, quads, fixed, c, merge_tol, inside=inside_strict)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        pts, quads, fixed, n_drop = drop_crossing_quads(pts, quads, fixed, cell)
        if n_drop:
            pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        pts, quads = fix_nonconvex(pts, quads, fixed, cell)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        if len(quads) == n0 and n_drop == 0:
            break
    # converge the tail: removals first, per-loop hole fill LAST (dropping
    # quads after filling would reopen holes)
    for _ in range(2):
        n0 = len(quads)
        pts, quads, fixed, n_drop = drop_crossing_quads(pts, quads, fixed, cell)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        for c in (cell,):
            pts, quads, fixed = fill_holes(pts, quads, fixed, c, merge_tol, inside=inside_strict)
        pts, quads, fixed = fill_hole_loops(pts, quads, fixed, outer_box, merge_tol, rounds=5)
        pts, quads = bridge_components(pts, quads, cell, inside=inside_strict, max_gap=10.0 * cell)
        pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
        if len(quads) == n0 and n_drop == 0:
            break
    for c in (cell,):
        pts, quads, fixed = fill_holes(pts, quads, fixed, c, merge_tol, inside=inside_strict)
    pts, quads, fixed = fill_hole_loops(pts, quads, fixed, outer_box, merge_tol, rounds=8)
    pts, quads = bridge_components(pts, quads, cell, inside=inside_strict, max_gap=10.0 * cell)
    # drop tiny islands that could not be bridged, then refill the region
    labels = _edge_components(quads)
    if labels.max() > 0:
        sizes = np.bincount(labels)
        main = int(np.argmax(sizes))
        tiny = sizes < max(3, 0.01 * len(quads))
        tiny[main] = False
        if tiny.any():
            quads = quads[~tiny[labels]]
            pts, quads, fixed = fill_holes(pts, quads, fixed, cell, merge_tol, inside=inside_strict)
            pts, quads, fixed = fill_hole_loops(pts, quads, fixed, outer_box, merge_tol, rounds=5)
            pts, quads = bridge_components(pts, quads, cell, inside=inside_strict, max_gap=10.0 * cell)
    # final crossing cleanup: drop overlapping quads, refill, restitch;
    # the VERY LAST structural op is a drop so no crossing quad survives
    for _ in range(3):
        pts, quads, fixed, n_drop = drop_crossing_quads(pts, quads, fixed, cell)
        if n_drop == 0:
            break
        pts, quads, fixed = fill_holes(pts, quads, fixed, cell, merge_tol, inside=inside_strict)
        pts, quads, fixed = fill_hole_loops(pts, quads, fixed, outer_box, merge_tol, rounds=5)
        pts, quads = bridge_components(pts, quads, cell, inside=inside_strict, max_gap=10.0 * cell)
    pts, quads, fixed, _ = drop_crossing_quads(pts, quads, fixed, cell)
    # compaction-only weld from here on: merging nodes now would collapse
    # freshly filled quads and reopen holes
    pts, quads, fixed = weld_nodes(pts, quads, fixed, 1e-9)
    pts, quads = fix_nonconvex(pts, quads, fixed, cell)
    pts, quads, fixed = weld_nodes(pts, quads, fixed, 1e-9)
    pts = smooth_quads(pts, quads, fixed, smooth_iter, smooth_omega)
    # drop only truly degenerate quads (proper diagonal area); small fill
    # quads are legitimate and must stay or holes reopen
    q = pts[quads]
    area = 0.5 * np.abs(
        (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 1, 1])
        - (q[:, 2, 1] - q[:, 0, 1]) * (q[:, 3, 0] - q[:, 1, 0])
    )
    keep = area > 1e-6
    return pts, quads[keep]
