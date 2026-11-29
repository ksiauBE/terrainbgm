#!/usr/bin/env python3
"""Simplify a converted street GeoJSON (STL frame) for core-grid alignment:

1. crop to the mesh region (disc around --center, radius --radius + margin),
2. remove dead-end streets (iterative degree-1 pruning; crop-boundary stubs
   are protected by only pruning dead ends strictly inside --radius),
3. remove one of two streets that are close and nearly parallel (polyline
   level: if >= 60% of the shorter polyline's length has a parallel partner
   within --parallel-dist and --parallel-angle, drop the shorter one).

Writes the simplified GeoJSON and a legacy VTK line set for ParaView.

    .venv/bin/python examples/simplify_streets.py \
        --input examples/streets_charleroi.geojson \
        --center -28.14535 119.6424 --radius 1000 \
        --out examples/streets_charleroi_simple.geojson \
        --vtk examples/streets_charleroi_simple.vtk
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fetch_osm_streets import write_vtk_lines

HIGHWAY_CLASS = {  # lower = less important (for choosing which parallel to drop)
    "motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4,
    "unclassified": 5, "residential": 6, "living_street": 7, "service": 8,
    "motorway_link": 2, "trunk_link": 3, "primary_link": 4, "secondary_link": 5,
    "tertiary_link": 6,
}


def load_polylines(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    out = []
    for f in d["features"]:
        g = f["geometry"]
        if g["type"] == "LineString":
            parts = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            parts = g["coordinates"]
        else:
            continue
        for part in parts:
            if len(part) >= 2:
                out.append({"coords": part, "highway": (f.get("properties") or {}).get("highway", "")})
    return out


def crop(polys: list[dict], cx: float, cy: float, radius: float) -> list[dict]:
    kept = []
    for p in polys:
        if any(math.hypot(x - cx, y - cy) <= radius for x, y in p["coords"]):
            kept.append(p)
    return kept


def segments_of(polys: list[dict]):
    segs = []  # (i, (x1,y1), (x2,y2))
    for i, p in enumerate(polys):
        c = p["coords"]
        for a, b in zip(c[:-1], c[1:]):
            if a != b:
                segs.append((i, a, b))
    return segs


def prune_deadends(polys: list[dict], cx: float, cy: float, radius: float) -> list[dict]:
    """Iteratively remove degree-1 street ends strictly inside the mesh disc
    (crop-boundary stubs at >= radius are kept so streets continue outward)."""
    while True:
        segs = segments_of(polys)
        if not segs:
            return []
        deg: dict = {}
        for _, a, b in segs:
            ka, kb = tuple(a), tuple(b)
            deg[ka] = deg.get(ka, 0) + 1
            deg[kb] = deg.get(kb, 0) + 1
        dead = set()
        for idx, (_, a, b) in enumerate(segs):
            ka, kb = tuple(a), tuple(b)
            for k, other in ((ka, kb), (kb, ka)):
                if deg[k] == 1 and math.hypot(k[0] - cx, k[1] - cy) < radius:
                    dead.add(idx)
        if not dead:
            return polys
        # rebuild polylines from surviving segments, splitting at removed gaps
        by_poly: dict[int, list] = {}
        for j, (pi, a, b) in enumerate(segs):
            if j in dead:
                continue
            by_poly.setdefault(pi, []).append((a, b))
        new_polys = []
        for pi, p in enumerate(polys):
            if pi not in by_poly:
                continue
            # chain surviving segments of this polyline in order
            chain = [s for s in by_poly[pi]]
            cur = [chain[0][0], chain[0][1]]
            for a, b in chain[1:]:
                if tuple(a) == tuple(cur[-1]):
                    cur.append(b)
                else:  # gap (removed segment): start a new run
                    if len(cur) >= 2:
                        new_polys.append({"coords": cur, "highway": p["highway"]})
                    cur = [a, b]
            if len(cur) >= 2:
                new_polys.append({"coords": cur, "highway": p["highway"]})
        polys = new_polys


def dedupe_parallel(polys: list[dict], dist: float, angle_deg: float,
                    min_len: float = 30.0, frac: float = 0.6) -> list[dict]:
    """Drop one of two close, nearly parallel streets (polyline level)."""
    segs = segments_of(polys)
    if not segs:
        return polys
    mid = np.array([[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] for _, a, b in segs])
    vec = np.array([[b[0] - a[0], b[1] - a[1]] for _, a, b in segs])
    vlen = np.linalg.norm(vec, axis=1)
    vdir = vec / np.maximum(vlen, 1e-12)[:, None]
    tree = cKDTree(mid)
    pairs = tree.query_pairs(dist, output_type="ndarray")
    match_len: dict[tuple[int, int], float] = {}
    for i, j in pairs:
        pi, pj = segs[i][0], segs[j][0]
        if pi == pj:
            continue
        cosang = abs(float(np.dot(vdir[i], vdir[j])))
        ang = math.degrees(math.acos(min(1.0, cosang)))
        if ang > angle_deg and ang < 90.0 - angle_deg:
            continue
        key = (min(pi, pj), max(pi, pj))
        match_len[key] = match_len.get(key, 0.0) + min(vlen[i], vlen[j])
    plen = [sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p["coords"][:-1], p["coords"][1:])) for p in polys]
    drop: set[int] = set()
    for (pi, pj), ml in match_len.items():
        shorter = min(plen[pi], plen[pj])
        if shorter < min_len:
            continue
        if ml >= frac * shorter:
            # drop the shorter; tie -> drop the lower-class highway
            if plen[pi] != plen[pj]:
                victim = pi if plen[pi] < plen[pj] else pj
            else:
                victim = pi if HIGHWAY_CLASS.get(polys[pi]["highway"], 9) > HIGHWAY_CLASS.get(polys[pj]["highway"], 9) else pj
            drop.add(victim)
    return [p for i, p in enumerate(polys) if i not in drop]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--center", type=float, nargs=2, required=True, help="mesh center x y (STL frame)")
    ap.add_argument("--radius", type=float, default=1000.0)
    ap.add_argument("--margin", type=float, default=100.0, help="crop keeps streets reaching this far beyond radius")
    ap.add_argument("--parallel-dist", type=float, default=25.0)
    ap.add_argument("--parallel-angle", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vtk", type=Path)
    args = ap.parse_args()
    cx, cy = args.center

    polys = load_polylines(args.input)
    n0 = len(polys)
    polys = crop(polys, cx, cy, args.radius + args.margin)
    n1 = len(polys)
    polys = dedupe_parallel(polys, args.parallel_dist, args.parallel_angle)
    n2 = len(polys)
    polys = prune_deadends(polys, cx, cy, args.radius)
    n3 = len(polys)
    polys = dedupe_parallel(polys, args.parallel_dist, args.parallel_angle)
    n4 = len(polys)
    polys = prune_deadends(polys, cx, cy, args.radius)
    n5 = len(polys)

    geo = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"highway": p["highway"]},
             "geometry": {"type": "LineString", "coordinates": p["coords"]}}
            for p in polys
        ],
    }
    args.out.write_text(json.dumps(geo))
    if args.vtk:
        write_vtk_lines(geo, args.vtk)
    total_km = sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for p in polys for a, b in zip(p["coords"][:-1], p["coords"][1:])
    ) / 1000.0
    print(f"streets: {n0} -> crop {n1} -> dedupe {n2} -> deadend {n3} -> dedupe {n4} -> deadend {n5}")
    print(f"wrote {args.out}: {n5} ways, total length {total_km:.1f} km")
    if args.vtk:
        print(f"wrote {args.vtk}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
