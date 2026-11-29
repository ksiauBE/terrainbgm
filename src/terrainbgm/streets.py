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
