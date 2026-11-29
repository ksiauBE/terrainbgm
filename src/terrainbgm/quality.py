"""Trilinear Jacobian quality gate (SPEC 5) — the heart of the project.

For every hex cell (8 corners, OpenFOAM local vertex order) the trilinear map
J(xi, eta, zeta) is evaluated at all 8 corners AND all 8 Gauss points
(2x2x2).  det > 0 everywhere is the negative-volume guarantee proven in
Python (checkMesh cannot run here).  Per-cell metrics: det_min, det_ratio
(max/min), non-orthogonality proxy (max angle between face normal and the
cell-center connector, same formula class as checkMesh), near-ground aspect
ratio.  Verdicts PASS / WARN / FAIL; FAIL must never be emitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .lattice import HEX_FACES, MeshData
from .polywriter import FaceData, build_faces, newell_normal

# 2x2x2 Gauss points in [0,1]^3
g = 0.5 - 0.5 / np.sqrt(3.0)
G = 0.5 + 0.5 / np.sqrt(3.0)
GAUSS_POINTS = np.array(
    [(xi, eta, ze) for xi in (g, G) for eta in (g, G) for ze in (g, G)], dtype=np.float64
)
CORNER_POINTS = np.array(
    [(xi, eta, ze) for xi in (0.0, 1.0) for eta in (0.0, 1.0) for ze in (0.0, 1.0)],
    dtype=np.float64,
)
SAMPLE_POINTS = np.vstack([CORNER_POINTS, GAUSS_POINTS])  # (16, 3)

# local vertex (xi, eta, zeta) table, OpenFOAM hex order
_LOCAL = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ],
    dtype=np.float64,
)


def _shape_grads(xi: float, eta: float, zeta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trilinear shape functions N (8,) and grads dN/d(xi,eta,zeta) at a point."""
    s = np.array([xi, eta, zeta], dtype=np.float64)
    t = _LOCAL
    f = np.where(t == 1.0, s, 1.0 - s)  # (8, 3): f_t(axis) per vertex
    N = f[:, 0] * f[:, 1] * f[:, 2]
    dN = np.empty((3, 8), dtype=np.float64)
    for axis in range(3):
        sign = np.where(t[:, axis] == 1.0, 1.0, -1.0)
        others = [a for a in range(3) if a != axis]
        dN[axis] = sign * f[:, others[0]] * f[:, others[1]]
    return N, dN[0], dN[1], dN[2]


def cell_dets(coords: np.ndarray) -> np.ndarray:
    """det(J) of the trilinear map for each cell.

    coords: (C, 8, 3) corner coordinates in OpenFOAM local order.
    Returns (C, 16): 8 corner + 8 Gauss-point determinants.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n_cells = coords.shape[0]
    dets = np.empty((n_cells, SAMPLE_POINTS.shape[0]), dtype=np.float64)
    for si, (xi, eta, zeta) in enumerate(SAMPLE_POINTS):
        _N, dxi, deta, dze = _shape_grads(xi, eta, zeta)
        # J columns: dX/dxi, dX/deta, dX/dzeta  (C, 3, 3)
        J = np.stack(
            [
                np.einsum("i,ci d->cd", dxi, coords),
                np.einsum("i,ci d->cd", deta, coords),
                np.einsum("i,ci d->cd", dze, coords),
            ],
            axis=2,
        )
        dets[:, si] = np.linalg.det(J)
    return dets


@dataclass(frozen=True)
class QualityReport:
    det_min: np.ndarray  # (C,)
    det_ratio: np.ndarray  # (C,)
    nonortho_deg: np.ndarray  # (C,)
    aspect: np.ndarray  # (C,) near-ground cells only (others NaN)
    verdict: np.ndarray  # (C,) uint8: 0 PASS, 1 WARN, 2 FAIL
    n_pass: int
    n_warn: int
    n_fail: int
    worst_fail_cells: tuple[int, ...]

    def summary(self) -> str:
        return (
            f"cells={self.det_min.shape[0]} PASS={self.n_pass} WARN={self.n_warn} "
            f"FAIL={self.n_fail}\n"
            f"det_min: min={self.det_min.min():.6g} max={self.det_min.max():.6g}\n"
            f"det_ratio: max={self.det_ratio.max():.6g}\n"
            f"nonortho proxy: max={self.nonortho_deg.max():.4f} deg\n"
            f"near-ground aspect: max={np.nanmax(self.aspect):.4f}"
        )


PASS, WARN, FAIL = 0, 1, 2


def quality_report(mesh: MeshData, cfg: Config, fd: FaceData | None = None) -> QualityReport:
    """Full quality gate over all cells of the mesh."""
    if fd is None:
        fd = build_faces(mesh.cells)
    q = cfg.quality
    coords = mesh.points[mesh.cells]  # (C, 8, 3)
    dets = cell_dets(coords)  # (C, 16)
    det_min = dets.min(axis=1)
    det_max = dets.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        det_ratio = np.where(det_min > 0, det_max / np.maximum(det_min, 1e-300), np.inf)

    # non-orthogonality proxy: max angle between face normal and the
    # cell-center connector (neighbour center, or face center on boundary)
    centers = coords.mean(axis=1)  # (C, 3)
    nonortho = np.zeros(mesh.n_cells, dtype=np.float64)
    for row in fd.internal:
        owner, nbr = int(row[0]), int(row[1])
        verts = row[2:6]
        n = newell_normal(mesh.points[verts])
        conn = centers[nbr] - centers[owner]
        cosang = np.dot(n, conn) / (np.linalg.norm(n) * np.linalg.norm(conn))
        ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        nonortho[owner] = max(nonortho[owner], ang)
        nonortho[nbr] = max(nonortho[nbr], ang)
    for row in fd.boundary:
        cell = int(row[0])
        verts = row[2:6]
        n = newell_normal(mesh.points[verts])
        fcenter = mesh.points[verts].mean(axis=0)
        conn = fcenter - centers[cell]
        cosang = np.dot(n, conn) / (np.linalg.norm(n) * np.linalg.norm(conn))
        ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        nonortho[cell] = max(nonortho[cell], ang)

    # aspect ratio (longest / shortest edge), near-ground cells only
    aspect = np.full(mesh.n_cells, np.nan)
    ground = mesh.cell_zblock == 0
    if np.any(ground):
        gc = coords[ground]  # (Cg, 8, 3)
        # 12 edges of the hex: pairs of local vertices differing in one index
        edges = []
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:
                    edges.append((a, b))
        el = np.stack(
            [np.linalg.norm(gc[:, a] - gc[:, b], axis=1) for a, b in edges], axis=1
        )  # (Cg, 12)
        aspect[ground] = el.max(axis=1) / el.min(axis=1)

    verdict = np.full(mesh.n_cells, PASS, dtype=np.uint8)
    fail = (
        (det_min <= q.det_min)
        | (det_ratio > q.det_ratio_max)
        | (nonortho > q.nonortho_proxy_max)
        | (np.nan_to_num(aspect, nan=0.0) > q.aspect_max)
    )
    warn = (
        (~fail)
        & (
            (det_min < 10.0 * q.det_min)
            | (det_ratio > 0.9 * q.det_ratio_max)
            | (nonortho > 0.9 * q.nonortho_proxy_max)
            | (np.nan_to_num(aspect, nan=0.0) > 0.9 * q.aspect_max)
        )
    )
    verdict[fail] = FAIL
    verdict[warn] = WARN
    n_fail = int(fail.sum())
    worst = tuple(np.argsort(det_min[fail])[: min(10, n_fail)].tolist()) if n_fail else ()
    return QualityReport(
        det_min=det_min,
        det_ratio=det_ratio,
        nonortho_deg=nonortho,
        aspect=aspect,
        verdict=verdict,
        n_pass=int((verdict == PASS).sum()),
        n_warn=int((verdict == WARN).sum()),
        n_fail=n_fail,
        worst_fail_cells=worst,
    )
