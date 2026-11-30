"""Street-network input for aligning the core grid (option B of the
street-alignment discussion).

Loads crude street polylines (GeoJSON FeatureCollection of LineString /
MultiLineString features, or a plain JSON list of polylines
`[[[x1,y1],[x2,y2],...], ...]`, coordinates in the same CRS as `center`)
and derives the dominant street direction as an angle in [0, 90) degrees
(length-weighted, circular statistics on the mod-90 segment angles).

The core square is then built rotated by that angle (config `core_angle_deg`),
so street-aligned building footprints snap cleanly in snappyHexMesh.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class StreetsError(Exception):
    """Raised for unreadable/invalid street data (CLI exit code 2)."""


def load_street_segments(path: str | Path) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Load street segments from a GeoJSON FeatureCollection or a plain JSON
    list of polylines.  Returns a flat list of ((x1,y1),(x2,y2)) segments."""
    p = Path(path)
    if not p.exists():
        raise StreetsError(f"streets file not found: {p}")
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise StreetsError(f"streets file {p} is not valid JSON: {e}") from e

    def segs_from_coords(coords) -> list:
        out = []
        pts = [(float(c[0]), float(c[1])) for c in coords]
        for a, b in zip(pts[:-1], pts[1:]):
            if a != b:
                out.append((a, b))
        return out

    segs: list = []
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        for feat in data.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates")
            if gtype == "LineString":
                segs += segs_from_coords(coords)
            elif gtype == "MultiLineString":
                for line in coords:
                    segs += segs_from_coords(line)
            elif gtype in ("Polygon", "MultiPolygon"):
                polys = [coords] if gtype == "Polygon" else coords
                for poly in polys:
                    for ring in poly:
                        segs += segs_from_coords(ring + [ring[0]])
    elif isinstance(data, list):
        for line in data:  # plain list of polylines
            segs += segs_from_coords(line)
    else:
        raise StreetsError(
            f"streets file {p}: expected a GeoJSON FeatureCollection or a JSON list of polylines"
        )
    if not segs:
        raise StreetsError(f"streets file {p} contains no segments")
    return segs


def dominant_street_angle(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    bin_deg: float = 1.0,
) -> float:
    """Dominant street direction in [0, 90) degrees, length-weighted.

    Segment angles are taken mod 90 (a street has no orientation sign), and
    the mean is circular with period 90 deg via the 4x-angle trick.
    """
    angs = []
    wts = []
    for (x1, y1), (x2, y2) in segments:
        dx, dy = x2 - x1, y2 - y1
        w = math.hypot(dx, dy)
        if w <= 0.0:
            continue
        a = math.degrees(math.atan2(dy, dx)) % 90.0
        angs.append(a)
        wts.append(w)
    if not angs:
        raise StreetsError("no nonzero street segments")
    a = np.array(angs)
    w = np.array(wts)
    # peak bin of the length-weighted histogram
    bins = np.arange(0.0, 90.0 + bin_deg, bin_deg)
    hist, _ = np.histogram(a, bins=bins, weights=w)
    peak = float(bins[int(np.argmax(hist))] + bin_deg / 2.0)
    # circular mean of the segments near the peak (within 5 deg, wrap-around)
    d = (a - peak + 45.0) % 90.0 - 45.0
    sel = np.abs(d) <= 5.0
    if not np.any(sel):
        sel = np.ones_like(a, dtype=bool)
    z = np.sum(w[sel] * np.exp(4j * np.radians(a[sel])))
    ang = math.degrees(math.atan2(z.imag, z.real) / 4.0) % 90.0
    return float(ang)


def streets_angle_from_file(path: str | Path) -> float:
    """Load a streets file and return its dominant angle in [0, 90) deg."""
    return dominant_street_angle(load_street_segments(path))


def street_segments_array(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """All street segments as (N,2) endpoint arrays (in the file's CRS)."""
    segs = load_street_segments(path)
    p1 = np.array([a for a, _ in segs], dtype=np.float64)
    p2 = np.array([b for _, b in segs], dtype=np.float64)
    return p1, p2


def project_onto_streets(
    xy: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    capture: float,
    k: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Project plan nodes onto the nearest street segment when within
    `capture` meters.  Returns (snapped_xy, constrained_mask): constrained
    nodes slide exactly onto their nearest street point (seed strips), all
    other nodes are returned unchanged."""
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=np.float64)
    ends = np.vstack([p1, p2])
    tree = cKDTree(ends)
    # map endpoint index -> segment ids touching it
    seg_at: dict[int, list[int]] = {}
    for i in range(p1.shape[0]):
        seg_at.setdefault(i, []).append(i)
        seg_at.setdefault(p1.shape[0] + i, []).append(i)
    dist, idx = tree.query(xy, k=min(k, ends.shape[0]))
    dist = np.atleast_1d(dist)
    idx = np.atleast_2d(idx)
    snapped = xy.copy()
    fixed = np.zeros(xy.shape[0], dtype=bool)
    for n in range(xy.shape[0]):
        best_d = capture
        best_pt = None
        cand_segs = []
        for e in np.atleast_1d(idx[n]):
            cand_segs.extend(seg_at.get(int(e), ()))
        for si in set(cand_segs):
            a = p1[si]
            b = p2[si]
            ab = b - a
            L2 = float(ab @ ab)
            if L2 <= 0.0:
                continue
            t = float(np.clip(((xy[n] - a) @ ab) / L2, 0.0, 1.0))
            proj = a + t * ab
            d = float(np.linalg.norm(xy[n] - proj))
            if d < best_d:
                best_d = d
                best_pt = proj
        if best_pt is not None:
            snapped[n] = best_pt
            fixed[n] = True
    return snapped, fixed


def simplify_extreme_points(segments: list) -> list:
    """Reduce each street polyline to the straight segment between its
    extreme points (first and last vertex).  Input: list of polylines (lists
    of [x, y]); output: list of ((x1,y1),(x2,y2)) segments."""
    import json as _json  # noqa: F401  (kept for symmetry; not needed)

    out = []
    for line in segments:
        pts = [(float(c[0]), float(c[1])) for c in line]
        if len(pts) >= 2 and pts[0] != pts[-1]:
            out.append((pts[0], pts[-1]))
    return out


def clip_segments_disc(segs, center, radius: float):
    """Keep segments whose midpoint lies within radius of center (test helper)."""
    import numpy as np

    c = np.asarray(center, dtype=float)
    return [s for s in segs if np.linalg.norm((s[0] + s[1]) / 2.0 - c) <= radius]


def load_street_polylines(path: str | Path) -> list:
    """Load a streets GeoJSON as a list of polylines (lists of [x, y])."""
    import json

    d = json.loads(Path(path).read_text())
    polys = []
    for f in d.get("features", []):
        g = f.get("geometry") or {}
        if g.get("type") == "LineString":
            polys.append(g["coordinates"])
        elif g.get("type") == "MultiLineString":
            polys.extend(g["coordinates"])
    return polys
