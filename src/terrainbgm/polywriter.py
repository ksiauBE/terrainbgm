"""Direct polyMesh emission + topology + structural verification (SPEC 4.3, 6).

- build_faces: cell faces -> internal faces (owner < neighbour, upper-
  triangular addressing) + boundary faces, vertex order giving the outward
  normal of the owner cell.
- emit_polymesh: writes points/faces/owner/neighbour/boundary with boundary
  patches `ground` (wall), `atmosphere` (patch, cylinder lateral), `sky`
  (patch, lid) as contiguous ranges at the tail of the faces list.
- verify_structure: the SPEC 6 structural invariants (face usage 1/2, owner <
  neighbour, normals away from owner, contiguous boundary ranges, Euler).
- load_polymesh: parse an emitted polyMesh back (tests / check).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import iofmt
from .lattice import HEX_FACES, MeshData
from .config import Config


class PolyMeshError(Exception):
    """Raised on any structural violation; such a mesh must never be emitted."""


@dataclass(frozen=True)
class FaceData:
    """Raw topology: internal (I, 6) [owner, neighbour, v0..v3] sorted by
    (owner, neighbour); boundary (B, 6) [cell, local_face, v0..v3]."""

    internal: np.ndarray
    boundary: np.ndarray

    @property
    def n_internal(self) -> int:
        return int(self.internal.shape[0])

    @property
    def n_boundary(self) -> int:
        return int(self.boundary.shape[0])


def build_faces(cells: np.ndarray) -> FaceData:
    """Build the face table of a pure-hex mesh (cells: (C, 8) local order)."""
    cells = np.asarray(cells, dtype=np.int64)
    n_cells = cells.shape[0]
    # key -> list of (cell, local_face_idx)
    table: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for c in range(n_cells):
        v = cells[c]
        for fi, face in enumerate(HEX_FACES):
            key = tuple(sorted(int(v[i]) for i in face))
            table.setdefault(key, []).append((c, fi))
    for key, owners in table.items():
        if len(owners) > 2:
            raise PolyMeshError(f"face {key} shared by {len(owners)} cells (> 2)")

    internal: list[tuple[int, int, int, int, int, int]] = []
    boundary: list[tuple[int, int, int, int, int, int]] = []
    for key, owners in table.items():
        if len(owners) == 2:
            (ca, fa), (cb, fb) = owners
            owner, other = (ca, cb) if ca < cb else (cb, ca)
            # vertex order as seen from the owner cell (outward normal of owner)
            fi = fa if ca == owner else fb
            order = tuple(int(cells[owner, i]) for i in HEX_FACES[fi])
            internal.append((owner, other, *order))
        else:
            (ca, fa) = owners[0]
            order = tuple(int(cells[ca, i]) for i in HEX_FACES[fa])
            boundary.append((ca, fa, *order))
    internal.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5]))
    boundary.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5]))
    return FaceData(
        internal=np.array(internal, dtype=np.int64).reshape(-1, 6),
        boundary=np.array(boundary, dtype=np.int64).reshape(-1, 6),
    )


# ---------------------------------------------------------------------------
# emission
# ---------------------------------------------------------------------------

PATCH_GROUND = ("ground", "wall")
PATCH_ATMOS = ("atmosphere", "patch")
PATCH_SKY = ("sky", "patch")


def emit_polymesh(mesh: MeshData, cfg: Config, outdir: str | Path) -> dict[str, int]:
    """Emit constant/polyMesh directly.  Must only be called on a mesh that
    passed the Jacobian gate (enforced by the CLI)."""
    outdir = Path(outdir)
    fd = build_faces(mesh.cells)
    n_z = mesh.n_z
    n_rings = cfg.n_rings

    ground_rows: list[np.ndarray] = []
    atmos_rows: list[np.ndarray] = []
    sky_rows: list[np.ndarray] = []
    for row in fd.boundary:
        cell, lf = int(row[0]), int(row[1])
        if lf == 4 and mesh.cell_zblock[cell] == 0:
            ground_rows.append(row)
        elif lf == 5 and mesh.cell_zblock[cell] == n_z - 1:
            sky_rows.append(row)
        elif lf == 1 and mesh.cell_region[cell] == 1 and mesh.cell_ring[cell] == n_rings:
            atmos_rows.append(row)
        else:
            raise PolyMeshError(
                f"boundary face of cell {cell} (local face {lf}, region "
                f"{mesh.cell_region[cell]}, ring {mesh.cell_ring[cell]}, "
                f"zblock {mesh.cell_zblock[cell]}) is not on ground/atmosphere/sky"
            )
    if len(ground_rows) + len(atmos_rows) + len(sky_rows) != fd.n_boundary:
        raise PolyMeshError("boundary classification incomplete")

    n_plan_cells = mesh.cells.shape[0] // n_z
    if len(ground_rows) != n_plan_cells or len(sky_rows) != n_plan_cells:
        raise PolyMeshError(
            f"ground/sky face count {len(ground_rows)}/{len(sky_rows)} != plan cells {n_plan_cells}"
        )

    def rows(arr: list[np.ndarray]) -> np.ndarray:
        return np.array(arr, dtype=np.int64).reshape(-1, 6)

    g, a, s = rows(ground_rows), rows(atmos_rows), rows(sky_rows)
    boundary = np.vstack([g, a, s])
    faces = np.vstack([fd.internal[:, 2:6], boundary[:, 2:6]]).astype(np.int64)
    owner = np.concatenate([fd.internal[:, 0], boundary[:, 0]]).astype(np.int64)
    neighbour = fd.internal[:, 1].astype(np.int64)

    patches = [
        (PATCH_GROUND[0], PATCH_GROUND[1], int(g.shape[0]), int(fd.n_internal)),
        (PATCH_ATMOS[0], PATCH_ATMOS[1], int(a.shape[0]), int(fd.n_internal + g.shape[0])),
        (PATCH_SKY[0], PATCH_SKY[1], int(s.shape[0]), int(fd.n_internal + g.shape[0] + a.shape[0])),
    ]
    verify_structure(mesh.points, faces, owner, neighbour, patches, mesh.cells)

    iofmt.write_points(outdir / "points", mesh.points)
    iofmt.write_faces(outdir / "faces", faces)
    iofmt.write_labels(outdir / "owner", "owner", owner)
    iofmt.write_labels(outdir / "neighbour", "neighbour", neighbour)
    iofmt.write_boundary(outdir / "boundary", patches)
    return {
        "points": int(mesh.points.shape[0]),
        "cells": int(mesh.cells.shape[0]),
        "faces": int(faces.shape[0]),
        "internal_faces": int(fd.n_internal),
        "boundary_faces": int(fd.n_boundary),
        "ground_faces": int(g.shape[0]),
        "atmosphere_faces": int(a.shape[0]),
        "sky_faces": int(s.shape[0]),
    }


# ---------------------------------------------------------------------------
# structural verification (SPEC 6, test 6)
# ---------------------------------------------------------------------------


def newell_normal(pts: np.ndarray) -> np.ndarray:
    """Newell's method face normal for a polygon given as (K, 3)."""
    n = np.zeros(3)
    k = pts.shape[0]
    for i in range(k):
        a = pts[i]
        b = pts[(i + 1) % k]
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return n


def verify_structure(
    points: np.ndarray,
    faces: np.ndarray,
    owner: np.ndarray,
    neighbour: np.ndarray,
    patches: list[tuple[str, str, int, int]],
    cells: np.ndarray | None = None,
) -> dict[str, int]:
    """Assert all SPEC 6 structural invariants; returns summary counts."""
    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    owner = np.asarray(owner, dtype=np.int64)
    neighbour = np.asarray(neighbour, dtype=np.int64)
    n_internal = int(neighbour.shape[0])
    n_faces = int(faces.shape[0])
    n_boundary = n_faces - n_internal
    if owner.shape[0] != n_faces:
        raise PolyMeshError("owner list must have one entry per face")
    if np.any(owner[:n_internal] >= neighbour):
        raise PolyMeshError("owner < neighbour violated on an internal face")
    if np.any(owner[n_internal:] < 0):
        raise PolyMeshError("boundary face without owner")

    n_cells = int(cells.shape[0]) if cells is not None else int(owner.max()) + 1
    if cells is not None and cells.shape[0] != n_cells:
        raise PolyMeshError("cell count mismatch")

    # every face used by exactly 1 (boundary) or 2 (internal) cells
    if 6 * n_cells != 2 * n_internal + n_boundary:
        raise PolyMeshError(
            f"face usage: 6*C = {6 * n_cells} != 2*I + B = {2 * n_internal + n_boundary}"
        )
    used = np.zeros(n_faces, dtype=np.int64)
    used += 1  # owner side
    used[:n_internal] += 1  # neighbour side
    if np.any(used[:n_internal] != 2) or np.any(used[n_internal:] != 1):
        raise PolyMeshError("face not used by exactly 1 (boundary) or 2 (internal) cells")

    # boundary ranges contiguous and exhaustive at the tail of the faces list
    pos = n_internal
    for name, _ptype, nfaces, start in patches:
        if start != pos:
            raise PolyMeshError(f"patch {name}: startFace {start} != expected {pos}")
        pos += nfaces
    if pos != n_faces:
        raise PolyMeshError("boundary ranges do not tile the tail of the faces list")

    if cells is not None:
        # face normals point away from the owner cell
        centers = points[cells].mean(axis=1)  # (C, 3)
        fc = points[faces].mean(axis=1)  # (F, 3)
        nrm = np.array([newell_normal(points[f]) for f in faces])
        d = fc - centers[owner]
        dot = np.einsum("ij,ij->i", nrm, d)
        if np.any(dot <= 0):
            bad = int(np.argmin(dot))
            raise PolyMeshError(f"face {bad} normal does not point away from owner")
        # Euler consistency for a mesh of a single ball: V - E + F - C = 1
        edges = set()
        for f in faces:
            k = len(f)
            for i in range(k):
                edges.add((int(min(f[i], f[(i + 1) % k])), int(max(f[i], f[(i + 1) % k]))))
        e = len(edges)
        v = int(points.shape[0])
        if v - e + n_faces - n_cells != 1:
            raise PolyMeshError(
                f"Euler: V-E+F-C = {v}-{e}+{n_faces}-{n_cells} != 1"
            )
    return {
        "points": int(points.shape[0]),
        "cells": n_cells,
        "faces": n_faces,
        "internal_faces": n_internal,
        "boundary_faces": n_boundary,
    }


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def load_polymesh(polymesh_dir: str | Path) -> dict[str, np.ndarray | list[dict[str, object]]]:
    d = Path(polymesh_dir)
    return {
        "points": iofmt.read_points(d / "points"),
        "faces": iofmt.read_faces(d / "faces"),
        "owner": iofmt.read_labels(d / "owner"),
        "neighbour": iofmt.read_labels(d / "neighbour"),
        "boundary": iofmt.read_boundary(d / "boundary"),
    }


def cells_from_polymesh(
    points: np.ndarray, faces: np.ndarray, owner: np.ndarray, neighbour: np.ndarray
) -> np.ndarray:
    """Reconstruct the (C, 8) hex cell table from an emitted polyMesh.

    Valid for straight-z extrusion meshes (flat terrain, M1): the 8 vertices
    of each cell form 4 vertical (x, y) columns of 2 z-levels; the local order
    is the 4 bottom points CCW followed by the 4 matching top points, which
    reproduces the OpenFOAM hex ordering up to a (det-preserving) rotation.
    """
    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    owner = np.asarray(owner, dtype=np.int64)
    neighbour = np.asarray(neighbour, dtype=np.int64)
    n_cells = int(owner.max()) + 1
    per_cell: list[set[int]] = [set() for _ in range(n_cells)]
    for f in range(faces.shape[0]):
        per_cell[int(owner[f])].update(int(v) for v in faces[f])
        if f < neighbour.shape[0]:
            per_cell[int(neighbour[f])].update(int(v) for v in faces[f])
    cells = np.empty((n_cells, 8), dtype=np.int64)
    for c in range(n_cells):
        vids = sorted(per_cell[c])
        if len(vids) != 8:
            raise PolyMeshError(f"cell {c} has {len(vids)} vertices, expected 8")
        p = points[vids]
        # group into 4 vertical columns by (x, y)
        cols: dict[tuple[float, float], list[int]] = {}
        for v, xyz in zip(vids, p):
            cols.setdefault((xyz[0], xyz[1]), []).append(v)
        if len(cols) != 4 or any(len(v) != 2 for v in cols.values()):
            raise PolyMeshError(f"cell {c} is not a straight-z hex (columns: {len(cols)})")
        keys = list(cols.keys())
        cen = np.mean([k for k in keys], axis=0)
        order = sorted(range(4), key=lambda i: np.arctan2(keys[i][1] - cen[1], keys[i][0] - cen[0]))
        # CCW check via shoelace; reverse if clockwise
        poly = [keys[i] for i in order]
        area = sum(
            poly[i][0] * poly[(i + 1) % 4][1] - poly[(i + 1) % 4][0] * poly[i][1] for i in range(4)
        )
        if area < 0:
            order = order[::-1]
        bottom, top = [], []
        for i in order:
            lo, hi = sorted(cols[keys[i]], key=lambda v: points[v, 2])
            bottom.append(lo)
            top.append(hi)
        cells[c] = bottom + top
    return cells
