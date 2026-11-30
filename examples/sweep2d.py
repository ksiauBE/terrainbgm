#!/usr/bin/env python3
"""2-D street-aligned core mesh via sweepable-face decomposition -> VTK.

    .venv/bin/python examples/sweep2d.py examples/terrain_1km_streets.yaml \
        --out output/sweep2d_core.vtk [--size 4.0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from terrainbgm.config import load_config  # noqa: E402
from terrainbgm.sweep import mesh_core_sweep  # noqa: E402
from terrainbgm.streets import load_street_polylines, simplify_extreme_points  # noqa: E402


def write_vtk(path: Path, pts: np.ndarray, quads: np.ndarray, tris: np.ndarray) -> None:
    n = len(pts)
    ncells = len(quads) + len(tris)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("terrainbgm 2D sweepable-face core mesh (quads+tris)\n")
        f.write("ASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n")
        for x, y in pts:
            f.write(f"{x:.6f} {y:.6f} 0.000\n")
        f.write(f"POLYGONS {ncells} {5 * len(quads) + 4 * len(tris)}\n")
        for q in quads:
            f.write(f"4 {q[0]} {q[1]} {q[2]} {q[3]}\n")
        for t in tris:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=float, default=4.0, help="edge discretization size (m)")
    ap.add_argument("--streets", type=Path)
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = args.streets or Path(cfg.streets_file)
    polys = load_street_polylines(sf)
    segs = [(np.array(a), np.array(b)) for a, b in simplify_extreme_points(polys)]
    pts, quads, tris = mesh_core_sweep(
        cfg.center, cfg.core_half, cfg.core_angle_deg, segs, size=args.size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_vtk(args.out, pts, quads, tris)
    print(f"wrote {args.out}: {len(quads)} quads + {len(tris)} tris, {len(pts)} points "
          f"(core {2*cfg.core_half:.0f} m square, rotated {cfg.core_angle_deg:.2f} deg, size {args.size} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
