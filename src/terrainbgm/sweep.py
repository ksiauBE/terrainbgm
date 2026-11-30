"""Sweepable-face 2-D core mesher.

Pipeline (pure functions, deterministic):
  1. planar arrangement of core-square boundary + street segments
     (reuses cdt.planar_arrangement)
  2. extract faces of the arrangement (half-edge face tracing)
  3. classify each interior face: exactly 4 convex corners -> sweepable
     quad face, filled by transfinite (bilinear Coons) sweep; anything
     else (triangular, >4 corners, reflex, internal nodes) -> CDT + tri2quad
  4. merge all face meshes (nodes deduped by coordinates)

Only core-square boundary nodes are fixed; street/Steiner points may move
during resampling, but resampling keeps original nodes so shared face
edges stay conformal.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .cdt import (
    planar_arrangement,
    square_boundary_edges,
    clip_segment_square_world,
    discretize_edges,
    cdt_triangulate,
    tri2quad,
    eliminate_tris,
    fixed_mask,
)

CORNER_TURN_DEG = 30.0  # turn angle above which a boundary node is a corner


def weld_nodes(P: np.ndarray, E: np.ndarray, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Merge nodes closer than tol (union-find over cKDTree pairs), remap
    edges, drop self-loops and duplicate edges.  Deterministic: new node
    order follows the sorted unique root ids, edges sorted lexicographically."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=np.int64)
    if len(P) == 0:
        return P, E.reshape(0, 2)
    parent = list(range(len(P)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = cKDTree(P).query_pairs(tol, output_type="ndarray")
    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(len(P))], dtype=np.int64)
    uniq = sorted(set(roots.tolist()))
    lut = np.zeros(len(P), dtype=np.int64)
    lut[np.asarray(uniq, dtype=np.int64)] = np.arange(len(uniq), dtype=np.int64)
    P2 = P[np.asarray(uniq, dtype=np.int64)]
    E2 = lut[roots[E]]
    E2 = E2[E2[:, 0] != E2[:, 1]]
    if len(E2) == 0:
        return P2, E2.reshape(0, 2)
    key = np.sort(E2, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    E2 = E2[order]
    key = key[order]
    keep = np.ones(len(E2), dtype=bool)
    keep[1:] = (key[1:, 0] != key[:-1, 0]) | (key[1:, 1] != key[:-1, 1])
    return P2, E2[keep]


def prune_dangling(P: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Iteratively remove edges with a degree-1 endpoint (street dead-ends
    inside the core) so face boundaries are clean cycles."""
    E = np.asarray(E, dtype=np.int64).copy()
    while len(E):
        deg = defaultdict(int)
        for u, v in E:
            deg[int(u)] += 1
            deg[int(v)] += 1
        drop = [i for i, (u, v) in enumerate(E) if deg[int(u)] == 1 or deg[int(v)] == 1]
        if not drop:
            break
        E = np.delete(E, drop, axis=0)
    return E


def extract_faces(P: np.ndarray, E: np.ndarray) -> list[list[int]]:
    """Trace all faces of the planar graph (half-edge traversal).
    Returns CCW cycles of node ids; the exterior face is CW (negative area)."""
    n = len(P)
    out_edges: dict[int, list[int]] = defaultdict(list)
    for u, v in E:
        out_edges[int(u)].append(int(v))
        out_edges[int(v)].append(int(u))
    # sort outgoing edges by angle (CCW)
    ang: dict[int, dict[int, float]] = {}
    for u, nbrs in out_edges.items():
        ang[u] = {v: math.atan2(P[v][1] - P[u][1], P[v][0] - P[u][0]) for v in nbrs}
        out_edges[u] = sorted(nbrs, key=lambda v: ang[u][v])

    def next_he(u: int, v: int) -> tuple[int, int]:
        # at v, take the outgoing edge just clockwise from (v->u)
        rev = math.atan2(P[u][1] - P[v][1], P[u][0] - P[v][0])
        best = None
        back = None
        for w in out_edges[v]:
            a = ang[v][w]
            d = (rev - a) % (2 * math.pi)
            if w == u:
                back = (d, w)  # fallback for dangling (degree-1) nodes
                continue
            if best is None or d < best[0]:
                best = (d, w)
        return v, (best or back)[1]

    seen: set[tuple[int, int]] = set()
    faces: list[list[int]] = []
    for u, v in [(u, v) for u in out_edges for v in out_edges[u]]:
        if (u, v) in seen:
            continue
        face: list[int] = []
        cu, cv = u, v
        while True:
            seen.add((cu, cv))
            face.append(cu)
            cu, cv = next_he(cu, cv)
            if (cu, cv) == (u, v) or len(face) > 4 * len(E) + 10:
                break
        if len(face) >= 3:
            faces.append(face)
    return faces


def _signed_area(P: np.ndarray, cyc: list[int]) -> float:
    q = P[cyc]
    return 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)))


def _is_convex(P: np.ndarray, cyc: list[int]) -> bool:
    """CCW cycle is convex iff every vertex turns left (cross >= -eps)."""
    n = len(cyc)
    for k in range(n):
        a, b, c = P[cyc[k]], P[cyc[(k + 1) % n]], P[cyc[(k + 2) % n]]
        v1 = b - a
        v2 = c - b
        if v1[0] * v2[1] - v1[1] * v2[0] < -1e-9:
            return False
    return True


def face_corners(P: np.ndarray, cyc: list[int], min_turn_deg: float = CORNER_TURN_DEG) -> list[int]:
    """Indices (into cyc) of convex corners: turn angle > threshold."""
    n = len(cyc)
    corners = []
    for k in range(n):
        a, b, c = P[cyc[k]], P[cyc[(k + 1) % n]], P[cyc[(k + 2) % n]]
        v1 = b - a
        v2 = c - b
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-12 or n2 < 1e-12:
            continue
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        turn = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        # signed turn: positive = left (convex for CCW face)
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if cross > 0 and turn > min_turn_deg:
            corners.append((k + 1) % n)
    return corners


def _edge_chain(cyc: list[int], E: np.ndarray, closed: bool = False) -> list[tuple[int, int, int, int]]:
    """Map a node path to the list of arrangement edges it traverses:
    returns [(u, v, ei, direction)] with direction +1 if edge ei is u->v.
    closed=True for full face cycles (last->first edge included)."""
    eset = {}
    for ei, (a, b) in enumerate(E):
        eset[(int(a), int(b))] = (ei, 1)
        eset[(int(b), int(a))] = (ei, -1)
    n = len(cyc)
    out = []
    for k in range(n if closed else n - 1):
        u, v = cyc[k], cyc[(k + 1) % n]
        ei, d = eset[(u, v)]
        out.append((u, v, ei, d))
    return out


def _global_params(P: np.ndarray, E: np.ndarray, size: float) -> dict[int, list[float]]:
    """Per-edge sorted parameter lists in [0,1], subdivided at <= size."""
    params = {}
    for ei, (u, v) in enumerate(E):
        L = float(np.linalg.norm(P[u] - P[v]))
        m = max(1, int(math.ceil(L / size)))
        params[ei] = [k / m for k in range(m + 1)]
    return params


def _chain_points(P, chain_edges, params) -> list[np.ndarray]:
    """Points along a chain (list of (u,v,ei,dir)) using global edge params."""
    pts = []
    for (u, v, ei, d) in chain_edges:
        a, b = P[u], P[v]
        ps = params[ei] if d > 0 else [1.0 - t for t in params[ei][::-1]]
        for k, t in enumerate(ps):
            if k == 0 and pts:
                continue  # shared node with previous edge
            pts.append(a + t * (b - a))
    return pts


def _chain_count(chain_edges, params) -> int:
    return 1 + sum(len(params[ei]) - 1 for (_, _, ei, _) in chain_edges)


def _project_point_to_chain(P, chain_edges, params, p: np.ndarray) -> list[tuple[int, float]]:
    """Project p onto a chain; returns [(edge_id, t)] insertion params."""
    out = []
    for (u, v, ei, d) in chain_edges:
        a, b = P[u], P[v]
        dd = b - a
        L2 = float(dd @ dd)
        t = 0.0 if L2 < 1e-18 else max(0.0, min(1.0, float((p - a) @ dd) / L2))
        dist = float(np.linalg.norm(p - (a + t * dd)))
        out.append((ei, t if d > 0 else 1.0 - t, dist))
    # keep the closest edge's projection
    ei, t, dist = min(out, key=lambda x: x[2])
    if 1e-9 < t < 1 - 1e-9:
        return [(ei, t)]
    return []


def _match_global(P, E, quad_info, params, size, max_rounds: int = 64):
    """Adjust global edge params so opposite chains of every quad face have
    equal point counts: repeatedly split the longest sub-segment of the
    shorter chain.  Global params keep shared edges conformal, so the pass
    is repeated to a fixpoint (padding for one face can unbalance a
    neighbouring face that shares an edge)."""
    for _ in range(max_rounds):
        changed = False
        for cyc, chains in quad_info:
            ces = [_edge_chain(ch, E) for ch in chains]
            for a, b in ((0, 2), (1, 3)):
                n_it = 0
                while True:
                    ca = _chain_count(ces[a], params)
                    cb = _chain_count(ces[b], params)
                    if ca == cb:
                        break
                    n_it += 1
                    if n_it > 5000:
                        break
                    short = ces[a] if ca < cb else ces[b]
                    best = None
                    for (u, v, ei, d) in short:
                        ps = sorted(params[ei])
                        Ledge = float(np.linalg.norm(P[u] - P[v]))
                        for k in range(len(ps) - 1):
                            L = (ps[k + 1] - ps[k]) * Ledge
                            # only split sub-segments that are not float-dust
                            if L >= 1e-3 and (best is None or L > best[0]):
                                best = (L, ei, (ps[k] + ps[k + 1]) / 2.0)
                    if best is None:
                        break
                    _, ei, t = best
                    if all(abs(t - x) > 1e-12 for x in params[ei]):
                        params[ei].append(t)
                        params[ei].sort()
                        changed = True
        if not changed:
            break
    return params


def sweep_quad_face(P, cyc, corners, params, E, size):
    """Fill a 4-corner face with a bilinear Coons quad grid using globally
    consistent boundary points.  Returns (points (na*nb,2), quads (Q,4))."""
    n = len(cyc)
    c = sorted(corners)
    chains = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        step = (b - a) % n
        chains.append([cyc[(a + k) % n] for k in range(step + 1)])
    ces = [_edge_chain(ch, E) for ch in chains]
    pts = [_chain_points(P, ce, params) for ce in ces]
    na = len(pts[0])
    nb = len(pts[1])
    assert na == len(pts[2]) and nb == len(pts[3]), "opposite chains must match"
    c0, c1, c2, c3 = (np.asarray(P[cyc[c[k]]]) for k in range(4))
    B = pts[0]   # c0->c1
    R = pts[1]   # c1->c2
    T = pts[2]   # c2->c3
    L = pts[3]   # c3->c0
    G = np.zeros((na, nb, 2))
    for i in range(na):
        s = i / (na - 1)
        for j in range(nb):
            t = j / (nb - 1)
            bot = B[i]
            top = T[na - 1 - i]
            lft = L[nb - 1 - j]
            rgt = R[j]
            G[i, j] = (
                (1 - t) * bot + t * top + (1 - s) * lft + s * rgt
                - ((1 - s) * (1 - t) * c0 + s * (1 - t) * c1 + s * t * c2 + (1 - s) * t * c3)
            )
    Gf = G.reshape(-1, 2)
    quads = []
    for i in range(na - 1):
        for j in range(nb - 1):
            q = [i * nb + j, (i + 1) * nb + j, (i + 1) * nb + j + 1, i * nb + j + 1]
            # orient CCW by signed area; never drop a cell (coverage first)
            if _signed_area(Gf, q) < 0:
                q = q[::-1]
            quads.append(tuple(q))
    return Gf, np.asarray(quads, dtype=np.int64).reshape(-1, 4)


def _clean_face_mesh(P3: np.ndarray, T: np.ndarray, n_boundary: int, tol: float = 1e-6):
    """Weld points closer than tol (boundary/PSLG points win over Steiner
    points so shared face edges stay conformal), then drop triangles with a
    repeated node or ~zero area.  Returns (P3, T)."""
    from scipy.spatial import cKDTree

    n = len(P3)
    if n == 0 or len(T) == 0:
        return P3, T
    bnd = np.zeros(n, dtype=bool)
    bnd[:n_boundary] = True
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in cKDTree(P3).query_pairs(tol, output_type="ndarray"):
        ra, rb = find(int(a)), find(int(b))
        if ra == rb:
            continue
        if bnd[ra] and not bnd[rb]:
            parent[rb] = ra
        elif bnd[rb] and not bnd[ra]:
            parent[ra] = rb
        elif ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    uniq = sorted(set(roots.tolist()))
    lut = np.zeros(n, dtype=np.int64)
    lut[np.asarray(uniq, dtype=np.int64)] = np.arange(len(uniq), dtype=np.int64)
    P3 = P3[np.asarray(uniq, dtype=np.int64)]
    T = lut[roots[T]]
    keep = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T = T[keep]
    if len(T):
        q = P3[T]
        cr = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])
        T = T[np.abs(cr) > 1e-12]
    return P3, T


def _min_angle_vertex(P: np.ndarray, cyc: list[int]) -> tuple[float, int]:
    """Smallest interior angle (deg) of a CCW polygon and its vertex index."""
    n = len(cyc)
    best_ang, best_k = 1e9, 0
    for k in range(n):
        a, b, c = P[cyc[k]], P[cyc[(k + 1) % n]], P[cyc[(k + 2) % n]]
        v1 = a - b
        v2 = c - b
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-12 or n2 < 1e-12:
            return 0.0, k
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if ang < best_ang:
            best_ang, best_k = ang, (k + 1) % n
    return best_ang, best_k


def _pt_in_poly(p: np.ndarray, P: np.ndarray, cyc: list[int]) -> bool:
    """Ray-casting point-in-polygon."""
    inside = False
    n = len(cyc)
    j = n - 1
    for i in range(n):
        xi, yi = P[cyc[i]]
        xj, yj = P[cyc[j]]
        if (yi > p[1]) != (yj > p[1]):
            xint = (xj - xi) * (p[1] - yi) / (yj - yi) + xi
            if p[0] < xint:
                inside = not inside
        j = i
    return inside


def _seg_proper_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def o(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)
    o1, o2, o3, o4 = o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def _best_chord(P: np.ndarray, E: np.ndarray, cyc: list[int], vidx: int) -> int | None:
    """Pick a chord partner for the sharp vertex cyc[vidx]: among visible face
    vertices, maximize the smaller of the two angles the chord makes at v."""
    n = len(cyc)
    v = cyc[vidx]
    prev_v = cyc[(vidx - 1) % n]
    next_v = cyc[(vidx + 1) % n]
    a0 = P[v]
    best = None  # (score, w)
    for w in cyc:
        if w in (v, prev_v, next_v):
            continue
        b0 = P[w]
        # visibility: no proper crossing with any arrangement edge, midpoint inside face
        ok = True
        for (u, e2) in E:
            if u in (v, w) or e2 in (v, w):
                continue
            if _seg_proper_cross(a0, b0, P[u], P[e2]):
                ok = False
                break
        if not ok or not _pt_in_poly(0.5 * (a0 + b0), P, cyc):
            continue
        # angles at v between (prev->v), chord, (v->next)
        v1 = P[prev_v] - a0
        v2 = b0 - a0
        v3 = P[next_v] - a0
        def ang(x, y):
            nx = float(np.linalg.norm(x))
            ny = float(np.linalg.norm(y))
            if nx < 1e-12 or ny < 1e-12:
                return 0.0
            return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(x, y) / (nx * ny))))))
        score = min(ang(v1, v2), ang(v2, v3))
        if best is None or score > best[0] + 1e-9 or (abs(score - best[0]) <= 1e-9 and w < best[1]):
            best = (score, w)
    if best is None:
        return None
    cur, _ = _min_angle_vertex(P, cyc)
    return best[1] if best[0] > cur + 1e-9 else None


SHARP_DEG = 8.0


def _build_arrangement(edges) -> tuple[np.ndarray, np.ndarray]:
    P, E = planar_arrangement(edges)
    E = prune_dangling(P, E)
    P, E = weld_nodes(P, E, tol=1e-4)
    E = prune_dangling(P, E)
    return P, E


def split_sharp_faces(P: np.ndarray, E: np.ndarray, sharp_deg: float = SHARP_DEG, max_iter: int = 24):
    """Split faces that have an interior angle < sharp_deg by adding a chord
    from the sharp vertex to a visible opposite vertex.  Returns new (P, E,
    added_chords).  Chords are interior to one face, so adding them to the
    arrangement keeps all faces conformal."""
    added = []
    for _ in range(max_iter):
        faces = extract_faces(P, E)
        target = None
        for cyc in faces:
            if _signed_area(P, cyc) <= 0:
                continue
            ang, vidx = _min_angle_vertex(P, cyc)
            if ang < sharp_deg:
                target = (cyc, vidx)
                break
        if target is None:
            break
        cyc, vidx = target
        w = _best_chord(P, E, cyc, vidx)
        if w is None:
            break
        v = cyc[vidx]
        added.append((P[v].copy(), P[w].copy()))
        edges = [(P[u], P[v2]) for (u, v2) in E] + added
        P, E = _build_arrangement(edges)
    return P, E, added


def _cdt_robust(P2: np.ndarray, S: np.ndarray, min_angle: float, max_area: float):
    """cdt_triangulate with a deterministic retry ladder: sharp corners of a
    face can make 'q30 + a' hit float precision, so progressively relax the
    quality/area constraints."""
    attempts = [
        (min_angle, max_area),
        (0.0, max_area),  # uniform bulk, no angle refinement near sliver corners
        (min_angle, None),
        (0.0, None),  # plain 'p' CDT
    ]
    last = None
    for ma_angle, ma_area in attempts:
        try:
            return cdt_triangulate(P2, S, ma_angle, max_area=ma_area)
        except RuntimeError as e:
            last = e
    raise last


def mesh_core_sweep(
    center,
    half: float,
    angle_deg: float,
    segs: list[tuple[np.ndarray, np.ndarray]],
    size: float = 4.0,
    min_angle: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full sweep pipeline.  Returns (points, quads, leftover_tris)."""
    edges = square_boundary_edges(center, half, angle_deg)
    for a, b in segs:
        c = clip_segment_square_world(np.asarray(a, float), np.asarray(b, float), center, half, angle_deg)
        if c is not None:
            edges.append(c)
    P, E = _build_arrangement(edges)
    P, E, _chords = split_sharp_faces(P, E)
    faces = extract_faces(P, E)

    # classify faces
    quad_info = []  # (cyc, chains)
    cdt_faces = []
    for cyc in faces:
        if _signed_area(P, cyc) <= 0:
            continue
        corners = face_corners(P, cyc)
        if len(corners) == 4 and _is_convex(P, cyc):
            n = len(cyc)
            c = sorted(corners)
            chains = []
            for i in range(4):
                a, b = c[i], c[(i + 1) % 4]
                step = (b - a) % n
                chains.append([cyc[(a + k) % n] for k in range(step + 1)])
            quad_info.append((cyc, chains))
        else:
            cdt_faces.append(cyc)

    # global conformal edge discretization
    params = _global_params(P, E, size)
    params = _match_global(P, E, quad_info, params, size)

    all_pts: list[np.ndarray] = []
    all_quads: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    node_map: dict[tuple[int, int], int] = {}

    def add_points(pts: np.ndarray) -> np.ndarray:
        ids = []
        for p in pts:
            key = (int(round(p[0] * 1e9)), int(round(p[1] * 1e9)))
            if key not in node_map:
                node_map[key] = len(all_pts)
                all_pts.append(np.asarray(p, dtype=float))
            ids.append(node_map[key])
        return np.asarray(ids, dtype=np.int64)

    for cyc, chains in quad_info:
        ces = [_edge_chain(ch, E) for ch in chains]
        counts = [_chain_count(ce, params) for ce in ces]
        if counts[0] == counts[2] and counts[1] == counts[3]:
            G, Q = sweep_quad_face(P, cyc, sorted(face_corners(P, cyc)), params, E, size)
            ids = add_points(G)
            all_quads.append(ids[Q])
        else:
            cdt_faces.append(cyc)  # defensive fallback, should not happen
    for cyc in cdt_faces:
        # boundary segments from global params (conformal with neighbors)
        segs = []
        n = len(cyc)
        ce = _edge_chain(cyc, E, closed=True)
        for (u, v, ei, d) in ce:
            a, b = P[u], P[v]
            ps = params[ei] if d > 0 else [1.0 - t for t in params[ei][::-1]]
            prev = None
            for t in ps:
                p = a + t * (b - a)
                if prev is not None:
                    segs.append((prev, p))
                prev = p
        # build local PSLG: boundary points + segments; snap the wrap-around
        # duplicate of the start point (float noise ~1e-11) so the polygon
        # ring is exactly closed -- a 1e-11 gap makes triangle's 'q' refinement
        # hit float precision and crash
        p0 = segs[0][0]
        segs = [
            (p0 if np.linalg.norm(a - p0) <= 1e-9 else a,
             p0 if np.linalg.norm(b - p0) <= 1e-9 else b)
            for (a, b) in segs
        ]
        P2 = np.asarray([p for pr in segs for p in pr])
        keep = [0]
        for k in range(1, len(P2)):
            if np.linalg.norm(P2[k] - P2[keep[-1]]) > 1e-9:
                keep.append(k)
        P2 = P2[keep]
        if len(P2) > 1 and np.linalg.norm(P2[-1] - P2[0]) <= 1e-9:
            P2 = P2[:-1]
        S = []
        # map segments to deduped ids via coordinate
        coord = {(int(round(p[0] * 1e9)), int(round(p[1] * 1e9))): i for i, p in enumerate(P2)}
        for (a, b) in segs:
            ka = (int(round(a[0] * 1e9)), int(round(a[1] * 1e9)))
            kb = (int(round(b[0] * 1e9)), int(round(b[1] * 1e9)))
            if ka in coord and kb in coord and ka != kb:
                S.append((coord[ka], coord[kb]))
        S = np.asarray(S, dtype=np.int64).reshape(-1, 2)
        if len(S):
            sl = np.linalg.norm(P2[S[:, 0]] - P2[S[:, 1]], axis=1)
            S = S[sl > 1e-9]
        # cap the area constraint relative to the face so sliver faces do not
        # force sub-precision triangles
        face_area = abs(_signed_area(P, cyc))
        ma = 0.433 * size * size
        if face_area > 0:
            ma = min(ma, 0.2 * face_area)
        # 'q' angle refinement near a sliver corner can crash triangle's C
        # code; only use it when the face has no sharp corner
        ang, _ = _min_angle_vertex(P, cyc)
        fa = min_angle if ang >= SHARP_DEG else 0.0
        P3, T = _cdt_robust(P2, S, fa, ma)
        P3, T = _clean_face_mesh(P3, T, n_boundary=len(P2))
        Q, R = tri2quad(P3, T)
        ids = add_points(P3)
        if len(Q):
            all_quads.append(ids[Q])
        if len(R):
            all_tris.append(ids[R])
    if not all_pts:
        return np.zeros((0, 2)), np.zeros((0, 4), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    Pa = np.asarray(all_pts)
    Qa = np.concatenate(all_quads) if all_quads else np.zeros((0, 4), dtype=np.int64)
    Ra = np.concatenate(all_tris) if all_tris else np.zeros((0, 3), dtype=np.int64)
    if len(Ra) and len(Qa):
        fixed = fixed_mask(Pa, center, half, angle_deg)
        Pa, Qa, Ra = eliminate_tris(Pa, Qa, Ra, fixed, size)
    # final safety: drop any degenerate cell (zero area)
    if len(Qa):
        q = Pa[Qa]
        a = 0.5 * np.abs(
            q[:, 0, 0] * (np.roll(q[:, 1, 1], -1) - np.roll(q[:, 3, 1], -1))
            + q[:, 1, 0] * (np.roll(q[:, 2, 1], -1) - np.roll(q[:, 0, 1], -1))
            + q[:, 2, 0] * (np.roll(q[:, 3, 1], -1) - np.roll(q[:, 1, 1], -1))
            + q[:, 3, 0] * (np.roll(q[:, 0, 1], -1) - np.roll(q[:, 2, 1], -1))
        )
        Qa = Qa[a > 1e-12]
    if len(Ra):
        q = Pa[Ra]
        a = 0.5 * np.abs(
            (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1])
            - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])
        )
        Ra = Ra[a > 1e-12]
    return Pa, Qa, Ra
