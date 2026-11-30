"""Street-aligned 2-D core mesh via constrained Delaunay + tri2quad.

Pipeline (all pure functions, deterministic):
  1. planar arrangement of the core-square boundary + street segments:
     split all segments at mutual intersections, merge duplicate nodes/edges
  2. discretize every arrangement edge at <= `size` spacing
  3. constrained Delaunay triangulation (Shewchuk `triangle`, 'p' + quality)
  4. greedy tri-to-quad pairing (best quad quality first)

Returns (points (N,2), quads (Q,4) CCW, tris (T,3) leftover CCW).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

import numpy as np

NODE_TOL = 1e-6  # node merge tolerance in metres


def square_boundary_edges(center, half: float, angle_deg: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The rotated core square as 4 directed edges (CCW)."""
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center

    def w(a, b):
        return np.array([cx + a * cu - b * su, cy + a * su + b * cu])

    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return [(w(*corners[i]), w(*corners[(i + 1) % 4])) for i in range(4)]


def clip_segment_square_world(a: np.ndarray, b: np.ndarray, center, half: float, angle_deg: float):
    """Liang-Barsky clip of a world-frame segment to the rotated square."""
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center
    da = np.array([a[0] - cx, a[1] - cy])
    db = np.array([b[0] - cx, b[1] - cy])
    a_c = np.array([da[0] * cu + da[1] * su, -da[0] * su + da[1] * cu])
    b_c = np.array([db[0] * cu + db[1] * su, -db[0] * su + db[1] * cu])
    d = b_c - a_c
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a_c[0] + half), (d[0], half - a_c[0]), (-d[1], a_c[1] + half), (d[1], half - a_c[1])):
        if abs(p) < 1e-12:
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
    pa = a + t0 * (b - a)
    pb = a + t1 * (b - a)
    if np.linalg.norm(pb - pa) < NODE_TOL:
        return None
    return pa, pb


def planar_arrangement(
    segments: list[tuple[np.ndarray, np.ndarray]],
    merge_tol: float = NODE_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Split all segments at mutual intersections and merge duplicate nodes.

    Returns (nodes (N,2), edges (M,2) int node pairs)."""
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
    segs = [(a, b) for a, b in segs if np.linalg.norm(b - a) > merge_tol]
    n = len(segs)
    A = np.asarray([s[0] for s in segs])  # (n,2)
    B = np.asarray([s[1] for s in segs])
    D = B - A

    # all-pairs intersection parameters (vectorized, n is small ~700)
    # seg i: A[i] + t*D[i]; seg j: A[j] + u*D[j]
    # solve via cross products
    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    denom = cross(D[:, None, :], D[None, :, :])  # (n,n)
    diff = A[None, :, :] - A[:, None, :]  # (n,n,2)  diff[i,j] = A[j]-A[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(diff, D[None, :, :]) / denom  # t on seg i
        u = cross(diff, D[:, None, :]) / denom  # u on seg j
    eps = 1e-12
    hit = (np.abs(denom) > eps) & (t >= -1e-9) & (t <= 1 + 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
    np.fill_diagonal(hit, False)

    # collect split parameters per segment
    splits: list[list[float]] = [[0.0, 1.0] for _ in range(n)]
    ii, jj = np.where(hit)
    tt = t[hit]
    uu = u[hit]
    for k, (i, j) in enumerate(zip(ii.tolist(), jj.tolist())):
        splits[i].append(float(tt[k]))
        splits[j].append(float(uu[k]))

    # also split at endpoints of other segments that touch (T-junctions)
    # project each segment endpoint onto every other segment
    # (cheap: only endpoints, n^2 pairs)
    for i in range(n):
        for p in (A[i], B[i]):
            # distance from p to each segment j
            d = D  # (n,2)
            L2 = np.einsum("ij,ij->i", d, d)
            L2[L2 < eps] = 1.0
            w = p - A
            tt = np.einsum("ij,ij->i", w, d) / L2
            tt = np.clip(tt, 0.0, 1.0)
            proj = A + tt[:, None] * d
            dist = np.linalg.norm(proj - p, axis=1)
            close = dist < merge_tol
            close[i] = False
            for j in np.where(close)[0].tolist():
                splits[j].append(float(tt[j]))

    # build nodes and sub-edges
    node_id: dict[tuple[int, int], int] = {}
    nodes: list[np.ndarray] = []

    def nid(p: np.ndarray) -> int:
        key = (int(round(p[0] / merge_tol)), int(round(p[1] / merge_tol)))
        if key in node_id:
            return node_id[key]
        node_id[key] = len(nodes)
        nodes.append(p.copy())
        return node_id[key]

    edges: set[tuple[int, int]] = set()
    for i, (a, b) in enumerate(segs):
        ts = sorted(set(round(min(max(t, 0.0), 1.0), 12) for t in splits[i]))
        ids = [nid(a + t * (b - a)) for t in ts]
        for k in range(len(ids) - 1):
            u, v = ids[k], ids[k + 1]
            if u != v:
                edges.add((min(u, v), max(u, v)))
    # drop zero-length / duplicate after node merge
    E = np.asarray(sorted(edges), dtype=np.int64)
    P = np.asarray(nodes, dtype=np.float64)
    return P, E


def discretize_edges(P: np.ndarray, E: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Insert points along every edge so spacing <= size.  Returns new
    (points, segments) with consecutive node pairs as segments."""
    new_pts = [p.copy() for p in P]
    segs = []
    for u, v in E:
        a, b = P[u], P[v]
        L = float(np.linalg.norm(b - a))
        m = max(1, int(math.ceil(L / size)))
        ids = [u]
        for k in range(1, m):
            ids.append(len(new_pts))
            new_pts.append(a + (b - a) * (k / m))
        ids.append(v)
        for k in range(len(ids) - 1):
            segs.append((ids[k], ids[k + 1]))
    return np.asarray(new_pts), np.asarray(segs, dtype=np.int64)


def cdt_triangulate(
    P: np.ndarray,
    S: np.ndarray,
    min_angle: float = 30.0,
    max_area: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrained Delaunay triangulation of the PSLG (P, S).  Returns
    (points incl. Steiner points, triangles (T,3) CCW).  `max_area` caps
    triangle area so the bulk is uniformly sized, not just the edges."""
    import triangle

    opts = "p" + (f"q{min_angle}" if min_angle > 0 else "")
    if max_area is not None:
        opts += f"a{max_area}"
    out = triangle.triangulate(
        {"vertices": np.asarray(P, dtype=np.float64), "segments": np.asarray(S, dtype=np.int64)},
        opts,
    )
    P = np.asarray(out["vertices"], dtype=np.float64)  # includes Steiner points
    T = np.asarray(out["triangles"], dtype=np.int64)
    # orient CCW
    q = P[T]
    cr = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])
    flip = cr < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return P, T


def _quad_quality(P: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    """Quality of quad (a,b,c,d): min interior angle in degrees (higher better)."""
    q = P[[a, b, c, d]]
    worst = 180.0
    for k in range(4):
        p0, p1, p2 = q[k], q[(k + 1) % 4], q[(k + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-12 or n2 < 1e-12:
            return -1.0
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        worst = min(worst, ang)
    return worst


def _convex_ccw(P: np.ndarray, ids) -> bool:
    q = P[list(ids)]
    for k in range(4):
        p0, p1, p2 = q[k], q[(k + 1) % 4], q[(k + 2) % 4]
        if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) <= 0:
            return False
    return True


def tri2quad(P: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy triangle pairing: repeatedly merge the two triangles sharing
    an edge into a quad if the union is a convex quad, best quality first.
    Returns (quads (Q,4) CCW, leftover tris (R,3) CCW)."""
    edge2tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(T):
        for u, v in ((a, b), (b, c), (c, a)):
            edge2tris[(min(u, v), max(u, v))].append(ti)

    alive = np.ones(len(T), dtype=bool)
    heap: list[tuple[float, int, int, int]] = []  # (-quality, tiebreak, ti, edge_key)
    tie = 0
    for ekey, tris in edge2tris.items():
        if len(tris) == 2:
            t1, t2 = tris
            # shared edge endpoints
            u, v = ekey
            # opposite vertices
            c1 = [x for x in T[t1] if x not in ekey][0]
            c2 = [x for x in T[t2] if x not in ekey][0]
            # quad (u, c1, v, c2) if convex CCW
            for quad in ((u, c1, v, c2), (u, c2, v, c1)):
                if _convex_ccw(P, quad):
                    q = _quad_quality(P, *quad)
                    heapq.heappush(heap, (-q, tie, t1, t2))
                    tie += 1
                    break

    quads: list[tuple[int, int, int, int]] = []
    while heap:
        negq, _, t1, t2 = heapq.heappop(heap)
        if not (alive[t1] and alive[t2]):
            continue
        ekey = None
        for e, tris in edge2tris.items():
            if t1 in tris and t2 in tris:
                ekey = e
                break
        if ekey is None:
            continue
        u, v = ekey
        c1 = [x for x in T[t1] if x not in ekey][0]
        c2 = [x for x in T[t2] if x not in ekey][0]
        quad = None
        for cand in ((u, c1, v, c2), (u, c2, v, c1)):
            if _convex_ccw(P, cand):
                quad = cand
                break
        if quad is None:
            continue
        alive[t1] = False
        alive[t2] = False
        quads.append(quad)
    leftover = T[alive]
    return np.asarray(quads, dtype=np.int64).reshape(-1, 4), np.asarray(leftover, dtype=np.int64).reshape(-1, 3)


def fixed_mask(P: np.ndarray, center, half: float, angle_deg: float, tol: float = 1e-6) -> np.ndarray:
    """Nodes lying on the core square boundary are fixed geometry; street
    and Steiner points may move."""
    th = math.radians(angle_deg)
    cu, su = math.cos(th), math.sin(th)
    cx, cy = center
    d = P - np.array([cx, cy])
    a = d[:, 0] * cu + d[:, 1] * su
    b = -d[:, 0] * su + d[:, 1] * cu
    return (np.abs(np.abs(a) - half) < tol) | (np.abs(np.abs(b) - half) < tol)


def eliminate_tris(
    P: np.ndarray,
    quads: np.ndarray,
    tris: np.ndarray,
    fixed: np.ndarray,
    size: float,
    max_rounds: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eliminate leftover triangles: a tri (u,v,c) adjacent to a quad across
    edge (u,v) forms a pentagon; weld c with one of the quad's far vertices
    (pentagon -> quad).  Only non-fixed nodes move; a fixed node may absorb a
    movable one.  Returns (points, quads, remaining_tris)."""
    P = P.copy()
    quads = [tuple(int(x) for x in q) for q in quads if len(set(map(int, q))) == 4]
    tris = [tuple(int(x) for x in t) for t in tris if len(set(map(int, t))) == 3]
    merge_limit = 2.0 * size
    for _ in range(max_rounds):
        if not tris:
            break
        edge2cell: dict[tuple[int, int], list] = defaultdict(list)
        for qi, q in enumerate(quads):
            for k in range(4):
                u, v = q[k], q[(k + 1) % 4]
                edge2cell[(min(u, v), max(u, v))].append(("q", qi))
        for ti, t in enumerate(tris):
            for k in range(3):
                u, v = t[k], t[(k + 1) % 3]
                edge2cell[(min(u, v), max(u, v))].append(("t", ti))
        # first: pair tri-tri into quads where the union is convex
        progress = False
        for ti, t in enumerate(list(tris)):
            if t not in tris:
                continue
            done = False
            for k in range(3):
                u, v = t[k], t[(k + 1) % 3]
                c = t[(k + 2) % 3]
                for kind, ci in edge2cell.get((min(u, v), max(u, v)), []):
                    if kind != "t" or ci == ti or tris[ci] not in tris:
                        continue
                    t2 = tris[ci]
                    rest = [x for x in t2 if x not in (u, v)]
                    if not rest:
                        continue
                    d = rest[0]
                    for quad in ((u, c, v, d), (u, d, v, c)):
                        if _convex_ccw(P, quad):
                            quads.append(quad)
                            tris.remove(t)
                            tris.remove(t2)
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                progress = True
                break
        if progress:
            continue
        edge2quad = {e: [ci for k, ci in cells if k == "q"] for e, cells in edge2cell.items()}
        for ti, t in enumerate(list(tris)):
            c = None
            done = False
            for k in range(3):
                u, v = t[k], t[(k + 1) % 3]
                c = t[(k + 2) % 3]
                ekey = (min(u, v), max(u, v))
                for qi in edge2quad.get(ekey, []):
                    q = quads[qi]
                    if len({u, v} & set(q)) != 2:
                        continue
                    # orient quad along the shared edge (either winding)
                    kk = next(
                        (i for i in range(4) if q[i] == u and q[(i + 1) % 4] == v),
                        None,
                    )
                    if kk is None:
                        kk = next(i for i in range(4) if q[i] == v and q[(i + 1) % 4] == u)
                        u, v = v, u  # swap so the pentagon is built CCW
                    f0, f1 = q[(kk + 2) % 4], q[(kk + 3) % 4]
                    # pentagon boundary (CCW): u -> c -> v -> f0 -> f1
                    pent = [u, c, v, f0, f1]
                    for f in (f0, f1):
                        if fixed[c] and fixed[f]:
                            continue
                        keep, drop = (c, f) if fixed[c] else (f, c)
                        if float(np.linalg.norm(P[drop] - P[keep])) > merge_limit:
                            continue
                        newq = []
                        for x in pent:
                            y = keep if x == drop else x
                            if not newq or newq[-1] != y:
                                newq.append(y)
                        if len(newq) == 5 and newq[0] == newq[-1]:
                            newq = newq[:-1]
                        if len(newq) != 4:
                            continue
                        if not _convex_ccw(P, newq):
                            continue
                        # apply: replace quad qi with newq, drop tri t, weld
                        remap = {drop: keep}
                        quads[qi] = tuple(newq)
                        tris.remove(t)
                        quads = [tuple(remap.get(x, x) for x in qq) for qq in quads]
                        quads = [qq for qq in quads if len(set(qq)) == 4]
                        tris = [tuple(remap.get(x, x) for x in tt) for tt in tris]
                        tris = [tt for tt in tris if len(set(tt)) == 3]
                        progress = True
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if not progress:
            break
    return P, np.asarray(quads, dtype=np.int64).reshape(-1, 4), np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def mesh_core_cdt(
    center,
    half: float,
    angle_deg: float,
    segs: list[tuple[np.ndarray, np.ndarray]],
    size: float = 4.0,
    min_angle: float = 30.0,
    clip: bool = True,
    eliminate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full pipeline.  Returns (points, quads, leftover_tris)."""
    edges = square_boundary_edges(center, half, angle_deg)
    if clip:
        clipped = []
        for a, b in segs:
            c = clip_segment_square_world(np.asarray(a, float), np.asarray(b, float), center, half, angle_deg)
            if c is not None:
                clipped.append(c)
        edges += clipped
    else:
        edges += [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
    P, E = planar_arrangement(edges)
    P2, S = discretize_edges(P, E, size)
    max_area = 0.433 * size * size  # equilateral triangle area for edge `size`
    P3, T = cdt_triangulate(P2, S, min_angle, max_area=max_area)
    Q, R = tri2quad(P3, T)
    if eliminate:
        fixed = fixed_mask(P3, center, half, angle_deg)
        P3, Q, R = eliminate_tris(P3, Q, R, fixed, size)
    return P3, Q, R
