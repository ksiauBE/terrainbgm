#!/usr/bin/env python3
"""Fetch street centerlines from OpenStreetMap (Overpass API) around a
reference point and write them as a GeoJSON in the *terrain STL frame*.

The terrain STL (terrain_final.stl) is in Belgian Lambert 72 (EPSG:31370)
recentered so the area of interest sits around (0, 0), north = +Y.  This
script converts OSM lat/lon -> Lambert 72 (EPSG:31370, International 1924
ellipsoid, stdlib only) and subtracts the Lambert-72 coordinates of the
reference point, so the reference point lands at (0, 0) in the STL frame.

Usage:
    .venv/bin/python examples/fetch_osm_streets.py \
        --lat 50.405062 --lon 4.440837 --radius 1600 \
        --out examples/streets_charleroi.geojson
    # or from a saved Overpass JSON (no network):
    .venv/bin/python examples/fetch_osm_streets.py --input osm.json --out ...

Output: GeoJSON FeatureCollection of LineStrings in STL coordinates, ready
for `streets_file:` in a terrainbgm config.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

# EPSG:31370 (Belgian Lambert 72), International 1924 ellipsoid
_A = 6378388.0
_F = 1.0 / 297.0
_E2 = 2.0 * _F - _F * _F
_E = math.sqrt(_E2)
_PHI1 = math.radians(49.0 + 50.0 / 60.0)  # 49 deg 50 min N
_PHI2 = math.radians(51.0 + 10.0 / 60.0)  # 51 deg 10 min N
_LAM0 = math.radians(4.0 + 21.0 / 60.0 + 24.71176 / 3600.0)  # 4 deg 21'24.71176" E
_XS = 150000.013
_YS = 5400088.438


def _m(phi: float) -> float:
    return math.cos(phi) / math.sqrt(1.0 - _E2 * math.sin(phi) ** 2)


def _t(phi: float) -> float:
    return math.tan(math.pi / 4.0 - phi / 2.0) / (
        (1.0 - _E * math.sin(phi)) / (1.0 + _E * math.sin(phi))
    ) ** (_E / 2.0)


_N = (math.log(_m(_PHI1)) - math.log(_m(_PHI2))) / (math.log(_t(_PHI1)) - math.log(_t(_PHI2)))
_FC = _m(_PHI1) / (_N * _t(_PHI1) ** _N)


def lambert72(lon_deg: float, lat_deg: float) -> tuple[float, float]:
    """WGS84 lon/lat (deg) -> Lambert 72 (EPSG:31370) X (E), Y (N) in meters."""
    lam = math.radians(lon_deg)
    phi = math.radians(lat_deg)
    rho = _A * _FC * _t(phi) ** _N
    theta = _N * (lam - _LAM0)
    x = _XS + rho * math.sin(theta)
    y = _YS - rho * math.cos(theta)  # rho0 = 0 for phi0 = 90 deg
    return x, y


def fetch_overpass(lat: float, lon: float, radius_m: float, out_json: Path) -> None:
    """Query Overpass for all highway ways around (lat, lon), save raw JSON."""
    q = f'[out:json][timeout:120];way["highway"](around:{radius_m},{lat},{lon});out geom;'
    url = "https://overpass.kumi.systems/api/interpreter?data=" + urllib.parse.quote(q)
    with urllib.request.urlopen(url, timeout=180) as resp:
        out_json.write_bytes(resp.read())


def streets_geojson_stl_frame(
    osm: dict,
    ref_lat: float,
    ref_lon: float,
    highway_exclude: tuple[str, ...] = ("proposed", "construction", "razed", "abandoned"),
) -> dict:
    """Convert Overpass JSON to a GeoJSON FeatureCollection in the STL frame
    (Lambert 72 minus the reference point's Lambert-72 coordinates)."""
    rx, ry = lambert72(ref_lon, ref_lat)

    def conv(coords):  # GeoJSON [lon, lat] -> STL frame [x, y]
        out = []
        for c in coords:
            x, y = lambert72(c[0], c[1])
            out.append([round(x - rx, 3), round(y - ry, 3)])
        return out

    feats = []
    if osm.get("type") == "FeatureCollection":  # bare OSM GeoJSON input
        for f in osm.get("features", []):
            g = f.get("geometry") or {}
            gt, gc = g.get("type"), g.get("coordinates")
            if not gt or not gc:
                continue
            props = dict(f.get("properties") or {})
            if gt == "LineString":
                new_g = {"type": "LineString", "coordinates": conv(gc)}
            elif gt == "MultiLineString":
                new_g = {"type": "MultiLineString", "coordinates": [conv(p) for p in gc]}
            elif gt == "Polygon":
                new_g = {"type": "Polygon", "coordinates": [conv(r) for r in gc]}
            else:
                continue
            feats.append({"type": "Feature", "properties": props, "geometry": new_g})
        return {"type": "FeatureCollection", "features": feats}

    # Overpass JSON input
    for el in osm.get("elements", []):
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        hw = tags.get("highway")
        if not hw or hw in highway_exclude:
            continue
        geom = el.get("geometry") or []
        coords = []
        for nd in geom:
            x, y = lambert72(nd["lon"], nd["lat"])
            coords.append([round(x - rx, 3), round(y - ry, 3)])
        if len(coords) >= 2:
            feats.append(
                {
                    "type": "Feature",
                    "properties": {
                        "osm_id": el.get("id"),
                        "highway": hw,
                        "name": tags.get("name", ""),
                    },
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )
    return {"type": "FeatureCollection", "features": feats}


VEHICULAR = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
    "residential", "living_street", "service",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}


def write_vtk_lines(geo: dict, path: Path, z: float = 0.0) -> None:
    """Legacy ASCII VTK PolyData with the LineString features as line cells
    (for quick visual checks in ParaView)."""
    pts: list[list[float]] = []
    lines: list[list[int]] = []
    for f in geo["features"]:
        g = f["geometry"]
        if g["type"] == "LineString":
            coords = g["coordinates"]
        elif g["type"] == "MultiLineString":
            coords = None  # handled below per part
        else:
            continue
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for part in parts:
            ids = []
            for x, y in part:
                ids.append(len(pts))
                pts.append([x, y, z])
            lines.append(ids)
    out = ["# vtk DataFile Version 3.0", "terrainbgm OSM streets (STL frame, z=const)",
           "ASCII", "DATASET POLYDATA", f"POINTS {len(pts)} float"]
    out += [f"{x:.3f} {y:.3f} {z:.3f}" for x, y, z in pts]
    nconn = sum(len(l) for l in lines)
    out.append(f"LINES {len(lines)} {nconn + len(lines)}")
    out += [" ".join([str(len(l))] + [str(i) for i in l]) for l in lines]
    path.write_text("\n".join(out) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lat", type=float, default=50.405062, help="reference latitude (A6K, Charleroi)")
    ap.add_argument("--lon", type=float, default=4.440837, help="reference longitude")
    ap.add_argument("--radius", type=float, default=1600.0, help="Overpass radius in meters")
    ap.add_argument("--input", type=Path, help="saved Overpass JSON (skip fetching)")
    ap.add_argument("--out", type=Path, required=True, help="output GeoJSON (all features) in STL frame")
    ap.add_argument("--streets-out", type=Path, help="vehicular-street-only GeoJSON for streets_file:")
    ap.add_argument("--vtk", type=Path, help="legacy VTK PolyData of the street lines (ParaView check)")
    args = ap.parse_args()

    if args.input:
        osm = json.loads(args.input.read_text())
    else:
        tmp = args.out.with_suffix(".osm.json")
        fetch_overpass(args.lat, args.lon, args.radius, tmp)
        osm = json.loads(tmp.read_text())
    geo = streets_geojson_stl_frame(osm, args.lat, args.lon)
    args.out.write_text(json.dumps(geo))
    n = len(geo["features"])

    def all_coords(g):
        if g["type"] == "LineString":
            return g["coordinates"]
        if g["type"] == "MultiLineString":
            return [c for part in g["coordinates"] for c in part]
        if g["type"] == "Polygon":
            return [c for ring in g["coordinates"] for c in ring]
        return []

    xs = [c[0] for f in geo["features"] for c in all_coords(f["geometry"])]
    ys = [c[1] for f in geo["features"] for c in all_coords(f["geometry"])]
    print(f"wrote {args.out}: {n} features, x in [{min(xs):.0f}, {max(xs):.0f}], y in [{min(ys):.0f}, {max(ys):.0f}] (STL frame, ref at 0,0)")

    if args.streets_out or args.vtk:
        streets = {
            "type": "FeatureCollection",
            "features": [
                f for f in geo["features"]
                if f["geometry"]["type"] in ("LineString", "MultiLineString")
                and (f.get("properties") or {}).get("highway") in VEHICULAR
            ],
        }
        if args.streets_out:
            args.streets_out.write_text(json.dumps(streets))
            print(f"wrote {args.streets_out}: {len(streets['features'])} vehicular street ways")
        if args.vtk:
            write_vtk_lines(streets, args.vtk)
            print(f"wrote {args.vtk} (legacy VTK PolyData lines, z=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
