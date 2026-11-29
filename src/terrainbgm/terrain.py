"""Terrain acquisition from STL (SPEC 4.2) — M2.

- Primary input: STL triangulated terrain surface.  Loading via trimesh
  when importable; a bundled pure-numpy ASCII/binary STL parser is the
  fallback so the core has no hard trimesh dependency.
- Sampling: vertical ray casting onto the STL at each lattice node
  (grid-accelerated Moller-Trumbore in numpy; trimesh's own intersector is
  used when rtree is available, otherwise the bundled caster).
- Height-field assertion: the STL must be single-valued in z — each (x,y)
  must have exactly one surface intersection.  Overhangs (multiple distinct
  z hits) and uncovered nodes (zero hits) are hard input errors.
- Anti-alias low-pass: sampled heights are Gaussian low-passed with
  sigma = 0.5 x local node spacing (per node; spacing grows with radius, so
  far-field detail is decimated away — SPEC 4.2).
- Output: TerrainField with z_ground(x,y) (low-passed), z_raw, slope.

Pure functions: numpy arrays / frozen dataclasses in and out.
"""

from __future__ import annotations

import logging

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # scipy is a project dep; KDTree used for the low-pass neighborhood graph
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    cKDTree = None


logger = logging.getLogger("terrainbgm.terrain")


class TerrainError(Exception):
    """Terrain input error (CLI exit 2): unreadable/overhanging STL, coverage."""


# ---------------------------------------------------------------------------
# STL loading: trimesh if available, bundled numpy parser otherwise
# ---------------------------------------------------------------------------

_ASCII_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")
_BINARY_DTYPE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def _load_stl_numpy(path: Path) -> np.ndarray:
    """Parse ASCII or binary STL into (T, 3, 3) float64 triangles."""
    data = path.read_bytes()
    head = data[:512].lstrip()
    if head[:5].lower() == b"solid" and b"facet" in data[:4096].lower():
        verts = _ASCII_VERTEX.findall(data)
        if len(verts) % 3 != 0:
            raise TerrainError(f"{path}: malformed ASCII STL ({len(verts)} vertex lines)")
        arr = np.array(verts, dtype=np.float64).reshape(-1, 3, 3)
        return arr
    if len(data) < 84:
        raise TerrainError(f"{path}: not a recognizable STL file")
    n = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    expected = 84 + 50 * n
    if len(data) < expected:
        raise TerrainError(f"{path}: truncated binary STL ({len(data)} < {expected} bytes)")
    rec = np.frombuffer(data, dtype=_BINARY_DTYPE, count=n, offset=84)
    return np.ascontiguousarray(rec["vertices"]).astype(np.float64)


def load_stl_triangles(path: str | Path) -> np.ndarray:
    """Load an STL as (T, 3, 3) triangles — trimesh when importable, else numpy."""
    p = Path(path)
    if not p.exists():
        raise TerrainError(f"STL not found: {p}")
    try:
        import trimesh  # type: ignore

        m = trimesh.load(str(p), force="mesh", process=False)
        tri = np.asarray(m.triangles, dtype=np.float64)
        if tri.size:
            return tri
    except ImportError:
        pass
    except Exception:
        pass  # fall through to the bundled parser
    return _load_stl_numpy(p)


# ---------------------------------------------------------------------------
# vertical ray casting (grid-accelerated Moller-Trumbore)
# ---------------------------------------------------------------------------


class _TriGrid:
    """Uniform 2-D grid bucketing triangle xy-bboxes for fast ray queries."""

    def __init__(self, tri: np.ndarray, max_cells: int = 2048):
        lo = tri[:, :, :2].min(axis=1)
        hi = tri[:, :, :2].max(axis=1)
        self.dom_lo = lo.min(axis=0)
        dom_hi = hi.max(axis=0)
        extent = np.maximum(dom_hi - self.dom_lo, 1e-9)
        mean_size = float(np.mean(hi - lo)) + 1e-9
        n = np.maximum(1, np.minimum((extent / (mean_size * 0.5)).astype(int) + 1, max_cells))
        self.cell = extent / n
        self.n = n
        ilo = np.floor((lo - self.dom_lo) / self.cell).astype(np.int64)
        ihi = np.floor((hi - self.dom_lo) / self.cell).astype(np.int64)
        ilo = np.clip(ilo, 0, n - 1)
        ihi = np.clip(ihi, 0, n - 1)
        # bucket: for each triangle, all overlapped cells
        counts = (ihi[:, 0] - ilo[:, 0] + 1) * (ihi[:, 1] - ilo[:, 1] + 1)
        tri_rep = np.repeat(np.arange(len(tri)), counts)
        # build cell ids
        cell_ids = np.empty(len(tri_rep), dtype=np.int64)
        pos = 0
        for t in range(len(tri)):
            c = counts[t]
            xs = np.arange(ilo[t, 0], ihi[t, 0] + 1)
            ys = np.arange(ilo[t, 1], ihi[t, 1] + 1)
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            cell_ids[pos : pos + c] = (gx * self.n[1] + gy).ravel()
            pos += c
        order = np.argsort(cell_ids, kind="stable")
        self.cell_ids = cell_ids[order]
        self.tri_sorted = tri_rep[order]
        self.starts = np.searchsorted(self.cell_ids, np.arange(self.n[0] * self.n[1] + 1))

    def candidates(self, x: float, y: float) -> np.ndarray:
        ix = int(np.clip(np.floor((x - self.dom_lo[0]) / self.cell[0]), 0, self.n[0] - 1))
        iy = int(np.clip(np.floor((y - self.dom_lo[1]) / self.cell[1]), 0, self.n[1] - 1))
        cid = ix * self.n[1] + iy
        s, e = self.starts[cid], self.starts[cid + 1]
        return self.tri_sorted[s:e]


def _ray_z_hits(tri: np.ndarray, ox: float, oy: float, oz: float) -> np.ndarray:
    """Moller-Trumbore for the vertical ray (ox,oy,oz) + t*(0,0,-1)."""
    v0 = tri[:, 0]
    e1 = tri[:, 1] - v0
    e2 = tri[:, 2] - v0
    D = np.array([0.0, 0.0, -1.0])
    P = np.cross(D, e2)
    det = np.einsum("ij,ij->i", e1, P)
    ok = np.abs(det) > 1e-14
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    T = np.array([ox, oy, oz]) - v0
    u = np.einsum("ij,ij->i", T, P) * inv
    Q = np.cross(T, e1)
    v = np.einsum("j,ij->i", D, Q) * inv
    t = np.einsum("ij,ij->i", e2, Q) * inv
    eps = 1e-9
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps) & (t > 0.0)
    return oz - t[hit]


def ray_cast_all(tri: np.ndarray, xy: np.ndarray) -> list[np.ndarray]:
    """Cast one vertical ray per (x,y) in xy; return list of hit-z arrays."""
    grid = _TriGrid(tri)
    oz = float(tri[:, :, 2].max()) + 1.0
    hits: list[np.ndarray] = []
    for i in range(xy.shape[0]):
        cand = grid.candidates(float(xy[i, 0]), float(xy[i, 1]))
        if cand.size:
            hits.append(_ray_z_hits(tri[cand], float(xy[i, 0]), float(xy[i, 1]), oz))
        else:
            hits.append(np.empty(0))
    return hits


def ray_cast_z_trimesh(tri_mesh, xy: np.ndarray) -> list[np.ndarray]:
    """Cast via trimesh's intersector (requires rtree); used when available."""
    oz = float(tri_mesh.vertices[:, 2].max()) + 1.0
    origins = np.column_stack([xy, np.full(xy.shape[0], oz)])
    dirs = np.tile([0.0, 0.0, -1.0], (xy.shape[0], 1))
    loc, ray_idx, _ = tri_mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
    hits: list[np.ndarray] = [np.empty(0) for _ in range(xy.shape[0])]
    for z, r in zip(loc[:, 2], ray_idx):
        hits[int(r)] = np.append(hits[int(r)], z)
    return hits


# ---------------------------------------------------------------------------
# height-field assertion (SPEC 4.2)
# ---------------------------------------------------------------------------


def assert_height_field(hits: list[np.ndarray], xy: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Each (x,y) must have exactly one distinct surface z (single-valued).

    Zero hits -> node outside the STL surface; multiple distinct z ->
    overhang.  Both are hard input errors (TerrainError).
    """
    z = np.empty(xy.shape[0], dtype=np.float64)
    for i, h in enumerate(hits):
        if h.size == 0:
            raise TerrainError(
                f"terrain height field undefined at lattice node ({xy[i,0]:.6g}, {xy[i,1]:.6g}): "
                "vertical ray misses the STL (node outside the terrain surface)"
            )
        zs = np.unique(np.round(h, 9))
        if zs.size > 1 and (zs[-1] - zs[0]) > tol * max(1.0, abs(zs[0])):
            raise TerrainError(
                f"overhang / multi-valued terrain at lattice node ({xy[i,0]:.6g}, {xy[i,1]:.6g}): "
                f"ray hits {zs.size} distinct heights {zs[:5]}"
            )
        z[i] = h[0]
    return z


# ---------------------------------------------------------------------------
# anti-alias low-pass (SPEC 4.2): sigma = 0.5 x local node spacing
# ---------------------------------------------------------------------------


def local_spacing(xy: np.ndarray, plan_cells: np.ndarray | None = None) -> np.ndarray:
    """Mean neighbor distance per node (plan-cell edges if available)."""
    if plan_cells is not None:
        acc = np.zeros(xy.shape[0])
        cnt = np.zeros(xy.shape[0])
        for cell in plan_cells:
            for a in range(4):
                p, q = cell[a], cell[(a + 1) % 4]
                d = float(np.hypot(*(xy[p] - xy[q])))
                acc[p] += d
                acc[q] += d
                cnt[p] += 1
                cnt[q] += 1
        cnt = np.maximum(cnt, 1)
        return acc / cnt
    if cKDTree is None:  # pragma: no cover
        d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        return d.min(axis=1)
    tree = cKDTree(xy)
    k = min(7, xy.shape[0] - 1)
    d, _ = tree.query(xy, k=k + 1)
    return d[:, 1:].mean(axis=1)


def gaussian_lowpass(xy: np.ndarray, z: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Vectorized Gaussian low-pass with per-node sigma (physical units).

    One normalized Gaussian-kernel pass over the kNN graph (cKDTree), fully
    vectorized with ragged neighbor lists.  sigma <= 0 -> exact copy.
    """
    z = np.asarray(z, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    out = z.copy()
    pos = sigma > 0
    if not np.any(pos):
        return out
    tree = cKDTree(xy)
    lists = tree.query_ball_point(xy[pos], r=3.0 * sigma[pos])
    lens = np.array([len(l) for l in lists], dtype=np.int64)
    src_local = np.repeat(np.arange(int(pos.sum())), lens)
    nbr = np.concatenate(lists) if lens.sum() else np.empty(0, dtype=np.int64)
    src = np.where(pos)[0][src_local]
    d = np.linalg.norm(xy[nbr] - xy[src], axis=1)
    w = np.exp(-0.5 * (d / sigma[src]) ** 2)
    num = np.zeros(xy.shape[0])
    den = np.zeros(xy.shape[0])
    np.add.at(num, src, w * z[nbr])
    np.add.at(den, src, w)
    out[pos] = num[pos] / den[pos]
    return out


def lowpass_heights(
    xy: np.ndarray,
    z: np.ndarray,
    sigma_factor: float = 0.5,
    spacing: np.ndarray | None = None,
) -> np.ndarray:
    """SPEC 4.2 anti-alias low-pass: sigma = sigma_factor x local node spacing."""
    if spacing is None:
        spacing = local_spacing(xy)
    return gaussian_lowpass(xy, z, sigma_factor * np.asarray(spacing, dtype=np.float64))


def gradient(xy: np.ndarray, z: np.ndarray, plan_cells: np.ndarray) -> np.ndarray:
    """grad z per node, shape (P, 2), from a least-squares plane over the
    node's plan-cell neighborhood (same fit as slope_magnitude)."""
    nbr: list[set[int]] = [set() for _ in range(xy.shape[0])]
    for cell in plan_cells:
        for a in cell:
            nbr[a].update(int(c) for c in cell)
    grad = np.zeros((xy.shape[0], 2))
    for i in range(xy.shape[0]):
        ids = np.array(sorted(nbr[i] | {i}), dtype=np.int64)
        dx = xy[ids, 0] - xy[i, 0]
        dy = xy[ids, 1] - xy[i, 1]
        A = np.column_stack([dx, dy, np.ones_like(dx)])
        if len(ids) >= 3:
            coef, *_ = np.linalg.lstsq(A, z[ids] - z[i], rcond=None)
            grad[i, 0] = coef[0]
            grad[i, 1] = coef[1]
    return grad


def slope_magnitude(xy: np.ndarray, z: np.ndarray, plan_cells: np.ndarray) -> np.ndarray:
    """|grad z| per node from a least-squares plane over the node's plan-cell
    neighborhood."""
    nbr: list[set[int]] = [set() for _ in range(xy.shape[0])]
    for cell in plan_cells:
        for a in cell:
            nbr[a].update(int(c) for c in cell)
    slope = np.zeros(xy.shape[0])
    for i in range(xy.shape[0]):
        ids = np.array(sorted(nbr[i] | {i}), dtype=np.int64)
        dx = xy[ids, 0] - xy[i, 0]
        dy = xy[ids, 1] - xy[i, 1]
        A = np.column_stack([dx, dy, np.ones_like(dx)])
        if len(ids) >= 3:
            coef, *_ = np.linalg.lstsq(A, z[ids] - z[i], rcond=None)
            slope[i] = float(np.hypot(coef[0], coef[1]))
    return slope


# ---------------------------------------------------------------------------
# top-level sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TerrainField:
    """Sampled terrain on the plan lattice nodes."""

    z_ground: np.ndarray  # (P,) low-passed sampled heights (the mesh ground)
    z_raw: np.ndarray  # (P,) raw ray-cast heights
    slope: np.ndarray  # (P,) |grad z_ground|
    spacing: np.ndarray  # (P,) local node spacing used for the low-pass
    stl: str
    n_triangles: int

    @property
    def z_min(self) -> float:
        return float(self.z_ground.min())

    @property
    def z_max(self) -> float:
        return float(self.z_ground.max())


def sample_terrain(stl_path: str | Path, plan) -> TerrainField:
    """Ray-cast the STL at every plan lattice node, assert the height field,
    apply the 0.5 x spacing low-pass (SPEC 4.2).

    Casting uses trimesh's rtree-accelerated intersector when available
    (benchmarked ~4x faster than the bundled caster on a 527k-triangle STL,
    identical z to 4e-14); otherwise the bundled numpy grid caster runs, so
    there is no hard trimesh/rtree dependency.
    """
    logger.info("loading STL %s", stl_path)
    p = Path(stl_path)
    if not p.exists():
        raise TerrainError(f"STL not found: {p}")
    xy = plan.points2d
    tri: np.ndarray | None = None
    n_tri = 0
    hits: list[np.ndarray] | None = None
    try:
        import trimesh  # type: ignore

        m = trimesh.load(str(p), force="mesh", process=False)
        tri = np.asarray(m.triangles, dtype=np.float64)
        n_tri = int(len(m.faces))
        if n_tri == 0:
            raise TerrainError(f"{p}: STL contains no triangles")
        try:
            hits = ray_cast_z_trimesh(m, xy)  # needs rtree
        except Exception:
            hits = None  # rtree missing -> bundled caster below
    except ImportError:
        tri = None
    if hits is None:
        if tri is None or tri.shape[0] == 0:
            tri = _load_stl_numpy(p)
            n_tri = int(tri.shape[0])
            if n_tri == 0:
                raise TerrainError(f"{p}: STL contains no triangles")
        backend = "numpy grid caster"
        hits = ray_cast_all(tri, xy)
    else:
        backend = "trimesh/rtree"
    logger.info("STL loaded: %d triangles; ray-casting %d nodes (%s)", n_tri, xy.shape[0], backend)
    z_raw = assert_height_field(hits, xy)
    spacing = local_spacing(xy, plan.cells)
    z_ground = lowpass_heights(xy, z_raw, sigma_factor=0.5, spacing=spacing)
    slope = slope_magnitude(xy, z_ground, plan.cells)
    logger.info("terrain sampled: z in [%.6g, %.6g], max slope %.4f", z_raw.min(), z_raw.max(), float(slope.max()))
    return TerrainField(
        z_ground=z_ground,
        z_raw=z_raw,
        slope=slope,
        spacing=spacing,
        stl=str(p),
        n_triangles=n_tri,
    )
