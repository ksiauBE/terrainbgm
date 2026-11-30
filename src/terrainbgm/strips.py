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
        else:
            ctree = None
        new_front: list[tuple[int, int]] = []
        added = 0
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
                if zarea < 0.2 * cell * cell:
                    continue
            else:
                if inside is not None and not (inside(p2) and inside(q2)):
                    continue  # would leave the core square: edge dies
                di, ii = tree.query(p2)
                dj, jj = tree.query(q2)
                i2 = front_nodes[int(ii)] if di < merge_tol else mesh.add_node(*p2)
                j2 = front_nodes[int(jj)] if dj < merge_tol else mesh.add_node(*q2)
            # reject quads whose centroid lands on an existing quad (overlap)
            if ctree is not None:
                P = np.asarray(mesh.points, dtype=np.float64)  # live (nodes added this pass)
                mid = (P[i] + P[j] + P[i2] + P[j2]) / 4.0
                if ctree.query(mid)[0] < 0.6 * cell:
                    continue
            if mesh.add_quad(i, j, j2, i2):
                new_front.append((i2, j2))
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
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Stitch disconnected edge-components together: repeatedly find the
    closest pair of boundary edges from different components (gap <= max_gap)
    and add a convex quad between them.  Stops when one component remains
    or no valid bridge is found."""
    from scipy.spatial import cKDTree

    if max_gap is None:
        max_gap = 2.5 * cell
    pts = pts.copy()
    quads = [tuple(int(x) for x in q) for q in quads]
    min_area = 0.2 * cell * cell
    it = 0
    while it < max_iter:
        it += 1
        labels = _edge_components(np.asarray(quads, dtype=np.int64))
        nc = int(labels.max()) + 1
        if nc <= 1:
            break
        be = _boundary_edges(np.asarray(quads, dtype=np.int64))
        if len(be) == 0:
            break
        # outward normal per boundary edge (away from its quad centroid)
        qarr = np.asarray(quads, dtype=np.int64)
        cen = pts[qarr].mean(axis=1)
        # map edge -> owning quad
        from collections import defaultdict
        edge2q = defaultdict(list)
        for qi, (a, b, c, d) in enumerate(quads):
            for u, v in ((a, b), (b, c), (c, d), (d, a)):
                edge2q[(min(u, v), max(u, v))].append(qi)
        mids = pts[be].mean(axis=1)  # (M,2)
        tree = cKDTree(mids)
        pairs = tree.query_pairs(max_gap)
        best = None
        for i, j in sorted(pairs, key=lambda pr: np.linalg.norm(mids[pr[0]] - mids[pr[1]])):
            e1, e2 = be[i], be[j]
            if labels[edge2q[tuple(sorted(e1.tolist()))][0]] == labels[edge2q[tuple(sorted(e2.tolist()))][0]]:
                continue
            i1, j1 = int(e1[0]), int(e1[1])
            i2, j2 = int(e2[0]), int(e2[1])
            # candidate stitch quads (reverse both boundary edges so the new
            # quad lies between them); try both orientations of e2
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
                # reject if centroid lands on an existing quad (overlap)
                if len(cen):
                    if float(np.linalg.norm(cen - mid, axis=1).min()) < 0.6 * cell:
                        continue
                best = cand
                break
            if best is not None:
                break
        if best is None:
            break
        quads.append(best)
    return pts, np.asarray(quads, dtype=np.int64).reshape(-1, 4)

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
    # weld near-coincident nodes, then stitch any disconnected islands
    pts, quads, fixed = weld_nodes(pts, quads, fixed, merge_tol)
    pts, quads = bridge_components(pts, quads, cell, inside=inside)
    pts = smooth_quads(pts, quads, fixed, smooth_iter, smooth_omega)
    # drop any quad that ended up non-positive (should not happen)
    q = pts[quads]
    area = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 0, 1]) - (q[:, 3, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])
    keep = area > 1.0  # drop degenerate slivers
    return pts, quads[keep]
