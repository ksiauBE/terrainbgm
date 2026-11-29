"""O-grid node lattice: Cartesian core + polar annulus (SPEC 4.1, 4.3, 4.4).

Geometry construction (M1: flat terrain, straight z extrusion):

- Azimuthal rays leave the center at uniform angles, offset by 45 deg so that
  sector boundaries pass exactly through the four core corners (n_sectors is
  a multiple of 12, hence of 4).  Sector angle is exactly 360/n_sectors.
- The core is the tensor grid X x Y over the square [-h, h]^2 around the
  center.  X is the sorted set of x-coordinates where the rays of the top
  quadrant hit the top edge; Y likewise from the right edge.  The square
  boundary node of each ray is taken from that grid by index (mathematically
  exact: cot/tan have period 180 deg), so every annulus ring-1 inner node IS a
  core perimeter node with an identical float key -> the core/annulus seam is
  face-matched 1:1 and vertices deduplicate exactly.
- Ring k spans radially from boundary k-1 (the square for k=1, arc r_{k-1}
  for k>=2) to arc r_k.  Ring boundaries k>=1 are exact arcs; radial nodes are
  geometric per ring with ratio (r_k/r_{k-1})^(1/n_radial_k) <= 1.25.
- Vertical: all plan nodes share the z ladder B_0..B_K (flat terrain), point
  id = level * n_plan + plan_id (level-major, deterministic).

Pure functions: numpy arrays / frozen dataclasses in and out, no global state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config


class LatticeError(Exception):
    """Raised when the lattice cannot be built conformally (CLI exit 2)."""


# OpenFOAM hex local vertex table: (xi, eta, zeta) per local vertex 0..7.
HEX_VERTICES = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
# OpenFOAM hex local face table (vertex indices, outward normal per face).
HEX_FACES = (
    (0, 4, 7, 3),  # xi = 0
    (1, 2, 6, 5),  # xi = 1
    (0, 1, 5, 4),  # eta = 0
    (3, 7, 6, 2),  # eta = 1
    (0, 3, 2, 1),  # zeta = 0 (bottom, outward -z)
    (4, 5, 6, 7),  # zeta = 1 (top, outward +z)
)


@dataclass(frozen=True)
class PlanLattice:
    """Plan-view (x, y) lattice before vertical extrusion."""

    points2d: np.ndarray  # (P, 2) float64, deduplicated by exact (x, y) key
    cells: np.ndarray  # (Cp, 4) int64 plan-cell corner ids, CCW
    cell_region: np.ndarray  # (Cp,) int8: 0 = core, 1 = annulus
    cell_sector: np.ndarray  # (Cp,) int16: sector index (core: -1)
    cell_ring: np.ndarray  # (Cp,) int16: ring 1..M (core: 0)
    ray_angles: np.ndarray  # (n_rays,) float64 radians
    x_nodes: np.ndarray  # (core_nx+1,) float64
    y_nodes: np.ndarray  # (core_ny+1,) float64
    ring_radii: np.ndarray  # (M+1,) float64: [sqrt(2)*h, r_1..r_M]
    bnd: tuple[np.ndarray, ...]  # bnd[k][l]: plan id of ring boundary k on ray l
    rad: tuple[tuple[np.ndarray, ...], ...]  # rad[k-1][m][l]: radial node m of ring k

    @property
    def n_plan_points(self) -> int:
        return int(self.points2d.shape[0])

    @property
    def n_plan_cells(self) -> int:
        return int(self.cells.shape[0])


def adjacency_matrix(plan: "PlanLattice"):
    """Symmetric 0/1 node-adjacency from shared plan-cell edges (CSR)."""
    import scipy.sparse as sp

    n = plan.n_plan_points
    rows: list[int] = []
    cols: list[int] = []
    for cell in plan.cells:
        a, b, c, d = (int(v) for v in cell)
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            rows.append(u)
            cols.append(v)
            rows.append(v)
            cols.append(u)
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n))


def outer_boundary_nodes(plan: "PlanLattice") -> np.ndarray:
    """Sorted plan ids of the nodes on the outermost ring arc (the domain
    boundary in plan view)."""
    return np.unique(np.asarray(plan.bnd[-1], dtype=np.int64))


def movable_nodes(plan: "PlanLattice") -> np.ndarray:
    """Boolean mask of internal plan nodes (everything except the outer ring
    arc)."""
    movable = np.ones(plan.n_plan_points, dtype=bool)
    movable[outer_boundary_nodes(plan)] = False
    return movable


@dataclass(frozen=True)
class MeshData:
    """Full 3-D mesh: deduplicated points + hex cells (OpenFOAM local order).

    z_interfaces has shape (K+1, P): the per-node interface heights B_k(n)
    (columns.py).  Point id = level * n_plan + plan_id, so the z of point
    (level, plan) is z_interfaces[level, plan].
    """

    points: np.ndarray  # (N, 3) float64
    cells: np.ndarray  # (C, 8) int64 hex vertex ids, local order 0..7
    cell_region: np.ndarray  # (C,) int8: 0 core, 1 annulus
    cell_sector: np.ndarray  # (C,) int16
    cell_ring: np.ndarray  # (C,) int16: ring 1..M (core 0)
    cell_zblock: np.ndarray  # (C,) int16: z block 0..K-1
    z_interfaces: np.ndarray  # (K+1, P) float64 per-node interface heights

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    @property
    def n_z(self) -> int:
        return int(self.z_interfaces.shape[0]) - 1


# ---------------------------------------------------------------------------
# geometric helpers (each has a property test in tests/)
# ---------------------------------------------------------------------------


def ray_square_hit(angle: float, center: tuple[float, float], half: float) -> tuple[float, float]:
    """Intersection of the ray center + t*(cos,sin), t>0 with the square boundary.

    The coordinate lying on the hit edge is set exactly to center +/- half so
    that nodes on a given edge share exact float values.
    """
    cx, cy = center
    u = math.cos(angle)
    v = math.sin(angle)
    if abs(u) >= abs(v):
        x = cx + math.copysign(half, u)
        t = half / abs(u)
        y = cy + t * v
    else:
        y = cy + math.copysign(half, v)
        t = half / abs(v)
        x = cx + t * u
    return (x, y)


def ray_angles(n_sectors: int, n_azim: int) -> np.ndarray:
    """Uniform ray angles offset by 45 deg (diagonals included exactly)."""
    n_rays = n_sectors * n_azim
    # angle_deg = 45 + 360*l/n_rays; for l = n_rays/4 the increment is exactly
    # 90.0 in float arithmetic, so diagonal rays land on exact multiples of 45.
    ls = np.arange(n_rays, dtype=np.float64)
    return np.radians(45.0 + 360.0 * ls / n_rays)


def radial_radius(inner: float, outer: float, n: int, m: int) -> float:
    """Geometric radial node m of n cells between radii inner and outer.

    Endpoints are returned exactly (m == 0 -> inner, m == n -> outer) so that
    neighbouring rings share identical arc-point floats.
    """
    if m == 0:
        return inner
    if m == n:
        return outer
    q = outer / inner
    return inner * (q ** (m / n))


# ---------------------------------------------------------------------------
# lattice construction
# ---------------------------------------------------------------------------


def build_plan_lattice(cfg: Config) -> PlanLattice:
    cx, cy = cfg.center
    h = cfg.core_half
    n_rays = cfg.n_rays
    q4 = n_rays // 4  # rays per quadrant (== core_nx == core_ny)
    angles = ray_angles(cfg.n_sectors, cfg.n_azim)

    # Core frame: the square is rotated by core_angle_deg (street alignment).
    # All square/ray intersections are computed in the core frame (axis-aligned
    # square centered at the origin) and mapped back to world coordinates, so
    # the exact float-key sharing at the core/annulus seam is preserved.
    th = math.radians(cfg.core_angle_deg)
    cu, su = math.cos(th), math.sin(th)

    def to_world(a: float, b: float) -> tuple[float, float]:
        return (cx + a * cu - b * su, cy + a * su + b * cu)

    # ---- 1-D core node sets from direct ray/square hits (core frame) --------
    # top rays l in [0, q4] (core-frame angles 45..135 deg) -> a coordinates
    # right rays l in [3*q4, n_rays) -> b coordinates
    xs: set[float] = set()
    ys: set[float] = {h}  # corner at core-frame 45 deg hits (h, h)
    for l in range(n_rays):
        a = float(angles[l])  # core-frame ray angle (square is axis-aligned here)
        if l % q4 == 0:
            # exact diagonal ray -> exact square corner (core frame)
            au = 1.0 if math.cos(a) >= 0.0 else -1.0
            av = 1.0 if math.sin(a) >= 0.0 else -1.0
            hx, hy = au * h, av * h
        else:
            hx, hy = ray_square_hit(a, (0.0, 0.0), h)
        if l <= q4:  # top quadrant rays hit the top edge (or a top corner)
            xs.add(hx)
        if l >= 3 * q4:  # right quadrant rays hit the right edge (or corner)
            ys.add(hy)
    x_nodes = np.array(sorted(xs), dtype=np.float64)
    y_nodes = np.array(sorted(ys), dtype=np.float64)
    if x_nodes.shape[0] != q4 + 1 or y_nodes.shape[0] != q4 + 1:
        raise LatticeError(
            f"core node set size mismatch: |X|={x_nodes.shape[0]}, |Y|={y_nodes.shape[0]} "
            f"(both must be n_rays/4 + 1 = {q4 + 1})"
        )
    if x_nodes[0] != -h or x_nodes[-1] != h or y_nodes[0] != -h or y_nodes[-1] != h:
        raise LatticeError("core node sets do not span the full square edge")
    # symmetric grading (SPEC 4.4): node sets symmetric about the center
    if not (
        np.allclose(x_nodes, -x_nodes[::-1], rtol=1e-12, atol=1e-9 * h)
        and np.allclose(y_nodes, -y_nodes[::-1], rtol=1e-12, atol=1e-9 * h)
    ):
        raise LatticeError("core node sets are not symmetric about the center")

    # ---- plan node registration (exact-key dedup, deterministic order) ------
    key_to_id: dict[tuple[float, float], int] = {}
    pts: list[tuple[float, float]] = []

    def pid(x: float, y: float) -> int:
        key = (x, y)
        i = key_to_id.get(key)
        if i is None:
            i = len(pts)
            key_to_id[key] = i
            pts.append(key)
        return i

    # core tensor grid, row-major (j = b index, i = a index); world coords
    core_id = np.empty((q4 + 1, q4 + 1), dtype=np.int64)
    for j in range(q4 + 1):
        for i in range(q4 + 1):
            core_id[j, i] = pid(*to_world(float(x_nodes[i]), float(y_nodes[j])))

    # core-perimeter node per perimeter index p (core-frame ray p hits the
    # square; index mapping guarantees identical float keys with the core grid)
    per_p = np.empty(n_rays, dtype=np.int64)
    for l in range(n_rays):
        if l <= q4:  # top edge, core-frame angle 45 -> 135 deg
            per_p[l] = core_id[q4, q4 - l]  # (X[q4-l], +h)
        elif l <= 2 * q4:  # left edge, angle 135 -> 225 deg
            per_p[l] = core_id[2 * q4 - l, 0]  # (-h, Y[2*q4-l])
        elif l <= 3 * q4:  # bottom edge, angle 225 -> 315 deg
            per_p[l] = core_id[0, l - 2 * q4]  # (X[l-2*q4], -h)
        else:  # right edge, angle 315 -> 405 deg
            per_p[l] = core_id[l - 3 * q4, q4]  # (+h, Y[l-3*q4])
    # square-boundary node per world ray l: cyclic shift by the rotation
    # (in units of the ray increment) so each world ray keeps its nearest
    # perimeter node; a constant shift keeps the seam bijective and the
    # wedges non-crossing
    inc = 2.0 * math.pi / n_rays
    shift = int(round(th / inc)) % n_rays
    bnd0 = np.empty(n_rays, dtype=np.int64)
    for l in range(n_rays):
        bnd0[l] = per_p[(l - shift) % n_rays]

    # ---- ring boundaries and radial nodes ------------------------------------
    n_rings = cfg.n_rings
    us = np.cos(angles)
    vs = np.sin(angles)

    # bnd[k][l] = plan id of ring boundary k on ray l (k=0 square, k>=1 arc r_k)
    bnd: list[np.ndarray] = [bnd0]
    for k in range(1, n_rings + 1):
        r = float(cfg.rings[k - 1])
        arr = np.empty(n_rays, dtype=np.int64)
        for l in range(n_rays):
            arr[l] = pid(cx + r * float(us[l]), cy + r * float(vs[l]))
        bnd.append(arr)

    # per-ray distance from center to the square boundary (ring-1 inner radius)
    p0 = np.array([pts[i] for i in bnd0], dtype=np.float64)
    d0 = np.hypot(p0[:, 0] - cx, p0[:, 1] - cy)

    # rad[k-1][m][l] = plan id of radial node m (0..n_radial_k) in ring k
    rad: list[list[np.ndarray]] = []
    for k in range(1, n_rings + 1):
        n = cfg.n_radial_k[k - 1]
        rows: list[np.ndarray] = [bnd[k - 1]]
        for m in range(1, n):
            arr = np.empty(n_rays, dtype=np.int64)
            for l in range(n_rays):
                if k == 1:
                    rho = radial_radius(float(d0[l]), float(cfg.rings[0]), n, m)
                else:
                    rho = radial_radius(float(cfg.rings[k - 2]), float(cfg.rings[k - 1]), n, m)
                arr[l] = pid(cx + rho * float(us[l]), cy + rho * float(vs[l]))
            rows.append(arr)
        rows.append(bnd[k])
        rad.append(rows)

    # ---- plan cells (deterministic order: core row-major, then ring, sector,
    # azimuthal, radial) -------------------------------------------------------
    cells: list[tuple[int, int, int, int]] = []
    region: list[int] = []
    sector: list[int] = []
    ring: list[int] = []

    # core cells, CCW: (i,j), (i+1,j), (i+1,j+1), (i,j+1)
    for j in range(cfg.core_ny):
        for i in range(cfg.core_nx):
            cells.append(
                (
                    int(core_id[j, i]),
                    int(core_id[j, i + 1]),
                    int(core_id[j + 1, i + 1]),
                    int(core_id[j + 1, i]),
                )
            )
            region.append(0)
            sector.append(-1)
            ring.append(0)

    # annulus cells: local (xi=radial, eta=azimuthal) CCW wedge quads
    for k in range(1, n_rings + 1):
        n = cfg.n_radial_k[k - 1]
        for s in range(cfg.n_sectors):
            l0 = s * cfg.n_azim
            for m in range(cfg.n_azim):
                la = l0 + m
                lb = (l0 + m + 1) % n_rays
                for q in range(n):
                    cells.append(
                        (
                            int(rad[k - 1][q][la]),
                            int(rad[k - 1][q + 1][la]),
                            int(rad[k - 1][q + 1][lb]),
                            int(rad[k - 1][q][lb]),
                        )
                    )
                    region.append(1)
                    sector.append(s)
                    ring.append(k)

    points2d = np.array(pts, dtype=np.float64)
    ring_radii = np.array([math.sqrt(2.0) * h] + list(cfg.rings), dtype=np.float64)
    return PlanLattice(
        points2d=points2d,
        cells=np.array(cells, dtype=np.int64).reshape(-1, 4),
        cell_region=np.array(region, dtype=np.int8),
        cell_sector=np.array(sector, dtype=np.int16),
        cell_ring=np.array(ring, dtype=np.int16),
        ray_angles=angles,
        x_nodes=x_nodes,
        y_nodes=y_nodes,
        ring_radii=ring_radii,
        bnd=tuple(bnd),
        rad=tuple(tuple(rows) for rows in rad),
    )
